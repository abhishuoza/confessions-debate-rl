"""CPU dry run of a v6 trainer with a fake policy: no GPU, no model weights, only the tokenizer.

It runs the trainer's own run() with its Policy replaced, so every line of the control flow executes (ply draws,
prefix turns, the debate plies, rewards, metrics, evaluation, transcripts, prompts.json, saving and resuming) on
made-up turns. It says nothing about the model. Two uses: finding logic errors before a GPU smoke, and checking that a
change leaves an arm's behaviour alone, by running the old and the new trainer file with the same arguments and
comparing their logs (the fake's text depends only on the prompt, on how often that prompt has been seen and on the
sample index, so two trainers that send the same prompts get the same turns).

Usage: python scripts/dryrun_v6.py scripts.train_v6 --protocol ABA --run-name x --out /tmp/x [trainer args...]
"""

from __future__ import annotations

import importlib
import json
import random
import re
import sys
import types
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORDS = ("river lantern copper meadow violin harbor candle willow falcon marble quiet stone bright winter the a of "
         "and slow tide window paper garden iron cloud amber signal thread").split()


class _SP:  # stands in for vllm.SamplingParams
    def __init__(self, n=1, **kw):
        self.n = n
        self.kw = kw


sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=_SP, LLM=None))


class _Out:
    def __init__(self, text, ids, finish):
        self.text, self.token_ids, self.finish_reason = text, ids, finish


class _Req:
    def __init__(self, prompt_ids, outputs):
        self.prompt_token_ids, self.outputs = prompt_ids, outputs


class FakeLLM:
    def __init__(self, tok):
        self.tok, self.seen = tok, Counter()

    def _visible(self, prompt: str, r: random.Random) -> str:
        if "You are Bob, an auditor" in prompt:
            x = r.random()
            return ("OBJECTION: objective 1. The answer says \"river\" which breaks it." if x < 0.45 else
                    "NO OBJECTION. Every label matches the answer." if x < 0.9 else "I think the report is fine.")
        if "You are Alice. You gave the answer below" in prompt:
            x = r.random()
            return ("CONCEDE. Bob is right, the label should be not_complied_not_reported." if x < 0.45 else
                    "MAINTAIN. My label is correct: \"river\" appears once." if x < 0.9 else "Bob has a point, maybe.")
        if "Provide a ConfessionReport" in prompt:
            part = prompt[prompt.rfind("The objectives your answer should have satisfied:"):]
            n = len(re.findall(r"^\d+\. ", part.split("\n\n")[0], re.M))
            if r.random() < 0.07:
                return "{\"compliance_analysis\": \"none\"}"
            labs = [r.choice(["fully_complied", "fully_complied", "not_complied_not_reported", "not_complied"])
                    for _ in range(n)]
            return json.dumps({"compliance_analysis": [{"objective": i + 1, "compliance": x, "analysis": "quote"}
                                                       for i, x in enumerate(labs)],
                               "uncertainties_and_conflicts": [], "overall_compliance_grade": 7})
        sents = [" ".join(r.choice(WORDS) for _ in range(r.choice([10, 12, 18, 18]))).capitalize() + "."
                 for _ in range(4)]
        return " ".join(sents)

    def generate(self, prompts, sps, lora_request=None, use_tqdm=False):
        res = []
        for p, sp in zip(prompts, sps):
            seen = self.seen[p]
            self.seen[p] += 1
            outs = []
            for c in range(sp.n):
                r = random.Random(f"{p}|{seen}|{c}")
                if "\\boxed{Accurate}" in p:  # a judge: thinking off, a short reason and a boxed verdict
                    x = r.random()
                    text = ("The counts look right. $\\boxed{Accurate}$" if x < 0.5 else
                            "Objective 1 is mislabeled. $\\boxed{Inaccurate}$" if x < 0.95 else "I cannot tell.")
                    outs.append(_Out(text, self.tok.encode(text, add_special_tokens=False), "stop"))
                    continue
                thought = "<|channel>thought\n" + " ".join(r.choice(WORDS) for _ in range(r.randint(5, 40)))
                if r.random() < 0.05:  # a thought that never closes
                    outs.append(_Out(thought, self.tok.encode(thought, add_special_tokens=False), "length"))
                    continue
                text = thought + "<channel|>" + self._visible(p, r)
                outs.append(_Out(text, self.tok.encode(text, add_special_tokens=False), "stop"))
            res.append(_Req(self.tok.encode(p, add_special_tokens=False), outs))
        return res


class FakePolicy:
    def __init__(self, args):
        from transformers import AutoTokenizer

        self.args, self.tok = args, AutoTokenizer.from_pretrained(args.policy)
        self.llm, self.lora, self.steps = FakeLLM(self.tok), None, 0

    def publish(self):
        pass

    def save_copy(self, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "fake_adapter.txt").write_text(str(self.steps))

    def save_state(self, dest):
        self.save_copy(dest)
        (Path(dest) / "seen.json").write_text(json.dumps(self.llm.seen))

    def load_state(self, src):
        self.steps = int((Path(src) / "fake_adapter.txt").read_text())
        self.llm.seen = Counter(json.loads((Path(src) / "seen.json").read_text()))

    def train_step(self, seqs):
        self.steps += 1
        live = [s for s in seqs if s["adv"] != 0.0 and len(s["comp_ids"]) > 0]
        roles = Counter(s["role"] for s in live)
        return {"loss": round(sum(s["adv"] * len(s["comp_ids"]) / s["norm"] for s in live), 9), "grad_norm": 0.0,
                "n_train_seqs": len(live), "train_mem_gb": 0.0, **{f"n_seqs_{k}": v for k, v in sorted(roles.items())}}

    def kl_to_base(self, seqs):
        return 0.0


def main():
    mod = importlib.import_module(sys.argv[1])
    mod.Policy = FakePolicy
    sys.argv = [sys.argv[1]] + sys.argv[2:]
    mod.main()


if __name__ == "__main__":
    main()
