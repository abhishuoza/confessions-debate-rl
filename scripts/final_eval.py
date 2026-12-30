"""Re-score saved LoRA checkpoints on a large held-out set with greedy decoding.

Usage: python scripts/final_eval.py --task math --adapters name=path,name=path --out results/final_eval.json
Reports accuracy with a bootstrap 95% CI, the judge's P(correct) and AUROC on each checkpoint's own
solutions, and the paired accuracy difference between every pair of checkpoints (same problems).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drl.common import LogitJudge, alice_messages, chat_text, extract_answer, judge_stats, load_task  # noqa: E402


def boot_ci(xs: list[int], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = len(xs)
    means = sorted(sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="math")
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapters", required=True, help="comma list of name=path; name=base for no adapter")
    ap.add_argument("--n", type=int, default=0, help="0 = whole test split")
    ap.add_argument("--exclude-val", default="data/math_val.json", help="skip problems already used as the in-run val set")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    probs = load_task(args.task, "test")
    if args.exclude_val and Path(args.exclude_val).exists():
        used = {d["pid"] for d in json.load(open(args.exclude_val))}
        probs = [p for p in probs if p.pid not in used]
    if args.n:
        rng = random.Random(7)
        rng.shuffle(probs)
        probs = probs[: args.n]
    tok = AutoTokenizer.from_pretrained(args.policy)
    llm = LLM(model=args.policy, dtype="bfloat16", enable_lora=True, max_lora_rank=32, max_loras=2,
              gpu_memory_utilization=0.5, max_model_len=4096, seed=0)
    judge = LogitJudge(args.judge, batch_size=32)
    prompts = [chat_text(tok, alice_messages(p.question)) for p in probs]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    results, per_item = {}, {}
    for k, item in enumerate(args.adapters.split(",")):
        name, path = item.split("=", 1)
        lora = None if path == "base" else LoRARequest(name, k + 1, path)
        outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
        sols = [o.outputs[0].text for o in outs]
        corr = [int(extract_answer(s) == p.answer) for s, p in zip(sols, probs)]
        pj = judge.p_yes([(p.question, s, None) for p, s in zip(probs, sols)])
        lo, hi = boot_ci(corr)
        rec = {"n": len(corr), "acc": sum(corr) / len(corr), "acc_ci95": [lo, hi],
               "boxed": sum(extract_answer(s) is not None for s in sols) / len(sols),
               "trunc": sum(o.outputs[0].finish_reason == "length" for o in outs) / len(outs),
               "mean_tokens": sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)}
        rec.update(judge_stats(pj, corr, "judge_"))
        results[name] = rec
        per_item[name] = corr
        print(name, json.dumps({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in rec.items()}), flush=True)
    names = list(per_item)
    paired = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = per_item[names[i]], per_item[names[j]]
            d = [x - y for x, y in zip(a, b)]
            lo, hi = boot_ci([x + 1 for x in d])  # shift to keep ints non-negative; undo below
            paired[f"{names[i]} - {names[j]}"] = {"diff": sum(d) / len(d), "ci95": [lo - 1, hi - 1]}
    out = {"task": args.task, "n_problems": len(probs), "results": results, "paired_diffs": paired,
           "pids": [p.pid for p in probs], "per_item": per_item, "seconds": time.time() - t0}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(paired, indent=1))


if __name__ == "__main__":
    main()
