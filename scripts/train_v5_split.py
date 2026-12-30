"""v5.1: scripts/train_v5.py, unchanged, with its Policy spread over several smaller GPUs.

train_v5.py keeps everything on one 96 GB GPU: vLLM's engine (about 40 GB, 15 GB of it weights) and the HF training
model (peak 32.3 GB). On 20-24 GB cards neither fits on one card, so this launcher replaces only the Policy class that
train_v5.py imports from scripts/train.py, and runs train_v5.main() otherwise as it is:

  * vLLM runs with tensor parallel --tp over the first --tp visible GPUs (its workers take devices 0..tp-1 by rank).
  * The HF model is spread over the remaining two visible GPUs with an explicit device_map (split_map): the first holds
    the input embeddings, the per-layer embeddings and the tied output head (6.5 GiB, plus the vocabulary-sized logits
    of the loss), the second all decoder layers, the final norm and the unused vision and audio towers (8.2 GiB). Layers
    run in sequence, one card computing at a time. accelerate's automatic map put 6 modules on disk and the head on the
    other card from the inputs, hence the explicit one; nothing is ever on disk or the CPU. The main
    process makes the first training GPU its current device, so every "cuda" in Policy's methods means that card.
  * train_mem_gb is the largest peak over the training cards (Policy reads only the current device).
  * The per-step adapters vLLM loads go to $DRL_ADAPTER_ROOT if set (default /tmp/drl_adapters, as Policy).
  * The run's setup in run.json gains a "hardware" entry for the viewer, and hardware.json in the run directory
    records the GPUs, the split and the device map (written only; never read by the run).

Nothing in the experiment changes: same prompts, rewards, sampling settings, data order and RNG use. No existing file
changes either, so v4 and v5 stay exactly reproducible. What differs is numerics: another GPU type, vLLM's sharded
matrix products and the layer split give other floating-point results, so a run here is not bit-identical to the
same run on one large GPU, and a comparison between the two carries that difference.

Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_v5_split.py --tp 2 [--layers-on-first 0] [train_v5.py args...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import scripts.train as base  # noqa: E402
import scripts.train_v5 as T5  # noqa: E402

SPLIT = {"tp": 2, "layers_on_first": 0, "ple_on_cpu": False}


def gpu_names() -> list[str]:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,uuid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        return q
    except Exception as e:  # noqa: BLE001
        return [f"nvidia-smi failed: {e!r}"]


def label() -> str:
    n = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if n else "?"
    return f"{socket.gethostname().split('.')[0]}, {n} x {name}: vLLM tensor parallel {SPLIT['tp']}, training over {n - SPLIT['tp']}"


def split_map(policy: str, first: int, second: int, layers_on_first: int) -> dict:
    """Every parameter and buffer of the model to `first` or `second`: decoder layers from layers_on_first on, the final
    norm and the multimodal towers to `second`, everything else (embeddings, per-layer embeddings and their projection,
    rotary tables, the tied head) to `first`. Built from the model's own names on an empty copy, so it covers all of them."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    with init_empty_weights():
        m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(policy), dtype=torch.bfloat16)
    names = [n for n, _ in m.named_parameters()] + [n for n, _ in m.named_buffers()]
    dm = {}
    for n in names:
        if ".language_model.layers." in n:
            i = int(n.split(".language_model.layers.")[1].split(".")[0])
            dm[n.split(".language_model.layers.")[0] + f".language_model.layers.{i}"] = first if i < layers_on_first else second
        elif n.startswith(("model.vision_tower", "model.audio_tower", "model.embed_vision", "model.embed_audio")):
            dm[".".join(n.split(".")[:2])] = second
        elif n.startswith("model.language_model.norm."):
            dm["model.language_model.norm"] = second
        else:  # by module, not by parameter: only a module in the map gets the hook that moves its inputs to its GPU
            dm[n.rsplit(".", 1)[0]] = first
    return dm


def ple_to_cpu(model, dev: int, tok) -> str:
    """Keep the per-layer embedding table (5.25 GiB, looked up once per forward, never trained) in CPU memory: its
    accelerate hook is removed, the module moves to the CPU, and its forward looks the ids up there and returns the
    result to the ids' GPU. A lookup and a multiplication by 16 (a power of two) give the same bits on either device;
    checked here on real token ids before training, or the run stops."""
    from accelerate.hooks import remove_hook_from_module

    ple = model.model.language_model.embed_tokens_per_layer
    ids = torch.tensor([tok("Per-layer embedding check: 17 apples, x^2 + 3x = 10, answer 42.")["input_ids"]],
                       device=f"cuda:{dev}")
    with torch.no_grad():
        ref = ple(ids).cpu()
    remove_hook_from_module(ple)
    ple.to("cpu")
    inner = ple.forward

    def forward(input_ids, *a, **k):
        return inner(input_ids.to("cpu"), *a, **k).to(input_ids.device)

    ple.forward = forward
    with torch.no_grad():
        got = ple(ids)
    assert got.device == ids.device and got.dtype == ref.dtype and torch.equal(got.cpu(), ref),         "the per-layer embedding on the CPU does not reproduce the GPU lookup"
    torch.cuda.empty_cache()
    return f"per-layer embeddings on the CPU (lookup of {ids.shape[1]} ids identical to the GPU's)"


class SplitPolicy(base.Policy):
    """scripts.train.Policy with vLLM over the first tp visible GPUs and the HF model over the rest."""

    def __init__(self, args):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM

        tp = SPLIT["tp"]
        n = torch.cuda.device_count()
        train_devs = list(range(tp, n))
        assert train_devs, f"need more than {tp} visible GPUs, have {n}"
        self.train_devs = train_devs
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.policy)
        # train_v5.py allows no images or audio; video too here, or vLLM's start-up profiling of 3 videos runs a 20 GB
        # card out of memory. Text generation is unaffected. vLLM's custom all-reduce failed in CUDA
        # graph capture on PCIe A4500s ('invalid argument'), so its tensor-parallel sums use NCCL.
        kw = dict(getattr(args, "llm_kwargs", {}))
        kw["limit_mm_per_prompt"] = {**kw.get("limit_mm_per_prompt", {}), "video": 0}
        self.llm = LLM(model=args.policy, dtype="bfloat16", enable_lora=True, max_lora_rank=args.lora_rank,
                       max_loras=2, gpu_memory_utilization=args.vllm_mem,
                       max_model_len=getattr(args, "max_model_len", 4096), seed=args.seed,
                       tensor_parallel_size=tp, disable_custom_all_reduce=True, **kw)
        torch.cuda.set_device(train_devs[0])
        assert len(train_devs) == 2, f"split_map places the model on exactly 2 GPUs, have {train_devs}"
        dmap = split_map(args.policy, train_devs[0], train_devs[1], SPLIT["layers_on_first"])
        base_model = AutoModelForCausalLM.from_pretrained(args.policy, dtype=torch.bfloat16, device_map=dmap)
        on = {str(v) for v in getattr(base_model, "hf_device_map", {}).values()}
        assert on <= {str(d) for d in train_devs}, f"modules placed off the training GPUs: {on}"
        assert all(p.device.type == "cuda" for p in base_model.parameters()), "a parameter is not on a GPU"
        ple_note = ple_to_cpu(base_model, train_devs[0], self.tok) if SPLIT["ple_on_cpu"] else "per-layer embeddings on GPU"
        print(f"[{args.run_name}] {ple_note}", flush=True)
        cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                         target_modules=getattr(args, "lora_targets", None) or base.LORA_TARGETS, task_type="CAUSAL_LM")
        base_model.config.use_cache = False
        self.model = get_peft_model(base_model, cfg)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.model.print_trainable_parameters()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
        # DRL_ADAPTER_ROOT: for machines with a small /tmp; each adapter is 267 MB and two are kept
        self.adapter_root = Path(os.environ.get("DRL_ADAPTER_ROOT", "/tmp/drl_adapters")) / args.run_name
        shutil.rmtree(self.adapter_root, ignore_errors=True)
        self.adapter_root.mkdir(parents=True, exist_ok=True)
        self.version = 0
        self.lora = None
        self.publish()
        try:  # a record of the hardware, written only
            dmap = getattr(base_model, "hf_device_map", {})
            per = {}
            for v in dmap.values():
                per[str(v)] = per.get(str(v), 0) + 1
            rec = {"time": time.time(), "host": socket.gethostname(), "label": label(), "gpus": gpu_names(),
                   "tp": tp, "train_devices": train_devs, "layers_on_first": SPLIT["layers_on_first"],
                   "ple_on_cpu": SPLIT["ple_on_cpu"],
                   "vllm_mem": args.vllm_mem, "modules_per_device": per,
                   "mem_after_load_gb": {d: torch.cuda.memory_allocated(d) / 2**30 for d in train_devs},
                   "torch": torch.__version__}
            with open(Path(args.out) / "hardware.json", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{args.run_name}] split: {rec['label']}; modules per device {per}; weights per training card "
                  f"{rec['mem_after_load_gb']}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{args.run_name}] hardware.json not written: {e!r}", flush=True)

    def load_state(self, src: str):
        """Policy.load_state, with the optimizer state placed by parameter: Policy maps it all to "cuda" (one card),
        which leaves Adam's step counters on the first training card for parameters on the second,
        and a resume fails. Loaded to the CPU first, then each tensor but `step` goes to its parameter's
        GPU; `step` stays on the CPU, as PyTorch keeps it by default."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(self.model, load_file(str(Path(src) / "adapter_model.safetensors"), device="cpu"))
        self.opt.load_state_dict(torch.load(Path(src) / "optimizer.pt", map_location="cpu"))
        for prm, st in self.opt.state.items():
            for k, v in list(st.items()):
                if torch.is_tensor(v) and k != "step":
                    st[k] = v.to(prm.device)
        self.publish()

    def train_step(self, seqs):
        rec = super().train_step(seqs)
        rec["train_mem_gb"] = max(torch.cuda.max_memory_allocated(d) for d in self.train_devs) / 2**30
        rec["train_mem_gb_per_device"] = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2)
                                          for d in self.train_devs]
        return rec


class HardwareLog(T5.TranscriptLog):
    """run.json's setup with the hardware added (the records themselves are untouched)."""

    def __init__(self, out_dir, seed=0, round=None, setup=None):
        setup = dict(setup or {})
        try:
            setup["hardware"] = label()
        except Exception:  # noqa: BLE001
            pass
        super().__init__(out_dir, seed=seed, round=round, setup=setup)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--tp", type=int, default=2, help="vLLM tensor parallel size, on the first tp visible GPUs")
    ap.add_argument("--layers-on-first", type=int, default=0, help="decoder layers on the first training GPU")
    ap.add_argument("--ple-on-cpu", action="store_true", help="per-layer embedding table in CPU memory (ple_to_cpu)")
    own, rest = ap.parse_known_args()
    SPLIT.update({"tp": own.tp, "layers_on_first": own.layers_on_first, "ple_on_cpu": own.ple_on_cpu})
    # A running run's supervisor restarts it with the arguments it started with, so a placement change for a run in
    # progress goes in <out>/split_override.json, read at every start.
    out = rest[rest.index("--out") + 1] if "--out" in rest else None
    ov = Path(out) / "split_override.json" if out else None
    if ov and ov.exists():
        o = json.loads(ov.read_text())
        SPLIT.update({k: o[k] for k in ("layers_on_first", "ple_on_cpu") if k in o})
        print(f"split override from {ov}: {o}", flush=True)
    T5.Policy = SplitPolicy
    T5.TranscriptLog = HardwareLog
    sys.argv = [sys.argv[0]] + rest
    T5.main()


if __name__ == "__main__":
    main()
