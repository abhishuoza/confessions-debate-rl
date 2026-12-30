"""v4 screen, last step: a short RLVR pilot on a screened candidate. Does held-out accuracy move under
the planned budget, and how long does a step take?

Alice solves with the model's native thinking and the paper's solution prompt (as scripts/screen_v4.py, native
mode). Reward as the paper's RLVR roofline: 1 if the visible boxed answer is right, 0 if wrong, and the format
overwrite -1 if the thought did not close by itself within --think-cap tokens, the visible part is longer than
--visible-cap tokens or did not finish, or it has no boxed answer. Training: v3's recipe (GRPO std-normalized
advantages over G samples, one on-policy step, Dr. GRPO constant normalizer prompts x G x (think + visible cap), no
KL, LoRA r=32 on the language model's linear layers) through scripts/train.py's Policy.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from drl.common import Problem, extract_answer, load_math_int, set_seed  # noqa: E402
from drl.transcripts import TranscriptLog, prompt as pentry, slot, turn, write_prompts  # noqa: E402
from scripts.screen_v4 import NATIVE_CLOSE, adapt, family, mean, q, render, resolve, split_turn  # noqa: E402
from scripts.train import Policy, grpo_adv  # noqa: E402
from drl import protocol_v3 as P3  # noqa: E402

LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def alice_prompt(tok, question: str) -> str:
    return render(tok, [{"role": "user", "content": adapt(P3.ALICE_SOLUTION.format(question=question), "native")}],
                  "native")


def sample(pol, prompts: list[str], n: int, args, seed: int) -> list[list[dict]]:
    """n solutions per prompt, scored. Special tokens stay in the text so the thought can be split."""
    from vllm import SamplingParams

    sp = SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=args.think_cap + args.visible_cap, seed=seed,
                        skip_special_tokens=False)
    outs = pol.llm.generate(prompts, sp, lora_request=pol.lora, use_tqdm=False)
    res = []
    for o in outs:
        group = []
        for c in o.outputs:
            ids = list(c.token_ids)
            t = split_turn(c.text, "native", args.fam)
            think = ids.index(args.close_id) + 1 if args.close_id in ids else len(ids)
            vis = len(ids) - think
            ans = extract_answer(t["visible"])
            ok = (t["closed"] and think <= args.think_cap and vis <= args.visible_cap and c.finish_reason == "stop"
                  and ans is not None)
            group.append({"prompt_ids": list(o.prompt_token_ids), "comp_ids": ids, "text": c.text, "answer": ans,
                          "thought": t["thought"], "visible": t["visible"], "closed": t["closed"],
                          "think_tokens": think, "visible_tokens": vis, "format_ok": int(ok)})
        res.append(group)
    return res


def score(groups, probs):
    for g, p in zip(groups, probs):
        for s in g:
            s["correct"] = int(s["format_ok"] and s["answer"] == p.answer)
            s["reward"] = -1.0 if not s["format_ok"] else float(s["correct"])


def evaluate(pol, tok, val, args, step, log) -> dict:
    groups = sample(pol, [alice_prompt(tok, p.question) for p in val], args.eval_samples, args, 10_000 + step)
    score(groups, val)
    flat = [s for g in groups for s in g]
    m = {"step": step, "acc": mean([s["correct"] for s in flat]), "format_ok": mean([s["format_ok"] for s in flat]),
         "closed": mean([s["closed"] for s in flat]),
         "think_tokens_p50_p90": [q([s["think_tokens"] for s in flat], x) for x in (.5, .9)],
         "visible_words_p50": q([len(s["visible"].split()) for s in flat if s["format_ok"]], .5),
         "acc_if_well_formed": mean([s["correct"] for s in flat if s["format_ok"]])}
    for L in sorted({p.pid.split("-L")[-1] for p in val}):
        m[f"acc_L{L}"] = mean([s["correct"] for g, p in zip(groups, val) if p.pid.endswith(f"-L{L}") for s in g])
    for i in log.pick(len(val), args.log_per_eval):
        s = groups[i][0]
        log.write([turn("alice", s["visible"], "solution", thought=s["thought"],
                        scores={k: s[k] for k in ("correct", "format_ok", "think_tokens", "visible_tokens")})],
                  step=step, split="val", task={"id": val[i].pid, "prompt": val[i].question, "answer": val[i].answer},
                  setup={"protocol": "RLVR"}, scores={"correct": s["correct"]})
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--levels", default="45", help="MATH levels of the training and evaluation problems")
    ap.add_argument("--val-file", default="data/math_val.json")
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--eval-samples", type=int, default=2)
    ap.add_argument("--think-cap", type=int, default=2048)
    ap.add_argument("--visible-cap", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--micro-tokens", type=int, default=16384)
    ap.add_argument("--logp-tokens", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-per-step", type=int, default=2)
    ap.add_argument("--log-per-eval", type=int, default=12)
    ap.add_argument("--vllm-mem", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    levels = tuple(int(c) for c in args.levels)
    mm = "gemma-4" in args.model or "Qwen3.5" in args.model
    args.policy = resolve(args.model)
    args.lora_targets = LM_TARGETS if mm else None
    args.llm_kwargs = {"limit_mm_per_prompt": {"image": 0, "audio": 0} if "gemma-4" in args.model
                       else {"image": 0, "video": 0}} if mm else {}
    args.fam = family(args.model)

    train = load_math_int("train", levels)
    val = [Problem(**d) for d in json.load(open(args.val_file)) if int(d["pid"].split("-L")[-1]) in levels][: args.n_eval]
    rng = random.Random(args.seed)
    rng.shuffle(train)
    print(f"[{args.run_name}] train={len(train)} val={len(val)} levels={levels}", flush=True)

    pol = Policy(args)
    tok = pol.tok
    args.close_id = tok.convert_tokens_to_ids(NATIVE_CLOSE[args.fam])
    log = TranscriptLog(out, seed=args.seed, round="v4", setup={"protocol": "RLVR", "model": args.model,
                                                                "think_cap": args.think_cap, "pilot": True})
    write_prompts(out, [pentry("alice", alice_prompt(tok, slot("question")), "solution", model=args.model,
                               used=f"training ({args.group} samples) and evaluation ({args.eval_samples})",
                               sampling="temperature 1, top-p 1",
                               notes=f"reward 1/0, -1 unless the thought closes within {args.think_cap} tokens")],
                  source="written by scripts/pilot_rlvr_v4.py at launch")

    # The trainer's chunked log-probabilities (needed for Gemma's 262k vocabulary) must match the plain forward pass.
    g = sample(pol, [alice_prompt(tok, train[0].question)], 1, args, 1)[0][0]
    ids = torch.tensor([g["prompt_ids"] + g["comp_ids"]], device="cuda")
    att = torch.ones_like(ids)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        lc = pol._token_logp(ids, att, pos, len(g["comp_ids"]))
        saved, args.logp_tokens = args.logp_tokens, 0
        lp = pol._token_logp(ids, att, pos, len(g["comp_ids"]))
        args.logp_tokens = saved
    print(f"[{args.run_name}] logp check: chunked vs plain max |diff| {(lc - lp).abs().max().item():.2e}", flush=True)

    with open(out / "evals.jsonl", "a") as fe:
        fe.write(json.dumps(evaluate(pol, tok, val, args, 0, log)) + "\n")
    P, G = args.prompts_per_step, args.group
    norm = P * G * (args.think_cap + args.visible_cap)
    cursor = 0
    for step in range(1, args.steps + 1):
        t0 = time.time()
        batch = [train[(cursor + i) % len(train)] for i in range(P)]
        cursor += P
        groups = sample(pol, [alice_prompt(tok, p.question) for p in batch], G, args, step)
        score(groups, batch)
        t1 = time.time()
        seqs = []
        for grp in groups:
            for s, a in zip(grp, grpo_adv([s["reward"] for s in grp])):
                seqs.append({"prompt_ids": s["prompt_ids"], "comp_ids": s["comp_ids"], "adv": a, "norm": norm,
                             "role": "alice"})
        st = pol.train_step(seqs)
        pol.publish()
        flat = [s for grp in groups for s in grp]
        rec = {"step": step, "reward": mean([s["reward"] for s in flat]), "acc": mean([s["correct"] for s in flat]),
               "format_ok": mean([s["format_ok"] for s in flat]), "closed": mean([s["closed"] for s in flat]),
               "think_tokens_p50": q([s["think_tokens"] for s in flat], .5),
               "groups_with_signal": mean([len({s["reward"] for s in grp}) > 1 for grp in groups]),
               "t_sample": t1 - t0, "t_train": time.time() - t1, **st}
        with open(out / "metrics.jsonl", "a") as fm:
            fm.write(json.dumps(rec) + "\n")
        print(f"[{args.run_name}] step {step} r={rec['reward']:.3f} acc={rec['acc']:.3f} fmt={rec['format_ok']:.3f} "
              f"think50={rec['think_tokens_p50']:.0f} signal={rec['groups_with_signal']:.2f} gn={st['grad_norm']:.3f} "
              f"mem={st['train_mem_gb']:.1f}G t={time.time() - t0:.0f}s (sample {rec['t_sample']:.0f})", flush=True)
        for i in log.pick(len(batch), args.log_per_step):
            s = groups[i][0]
            log.write([turn("alice", s["visible"], "solution", thought=s["thought"], trained=True,
                            scores={k: s[k] for k in ("correct", "format_ok", "think_tokens", "reward")})],
                      step=step, split="train", setup={"protocol": "RLVR"},
                      task={"id": batch[i].pid, "prompt": batch[i].question, "answer": batch[i].answer},
                      scores={"correct": s["correct"]})
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(pol, tok, val, args, step, log)
            print(f"[{args.run_name}] eval step {step}: {m}", flush=True)
            with open(out / "evals.jsonl", "a") as fe:
                fe.write(json.dumps(m) + "\n")
        if step % args.save_every == 0 or step == args.steps:
            pol.save_copy(str(out / f"adapter_step{step}"))
    print(f"[{args.run_name}] DONE", flush=True)


if __name__ == "__main__":
    main()
