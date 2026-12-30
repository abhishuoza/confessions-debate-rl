"""Build the shared data files for all arms.

Train: offline difficulty filtering (rlhfbook ch. 7): sample k completions per training problem
with the base policy and keep problems it solves between 1 and k-1 times, so every kept problem
gives a learning signal and leaves room to improve.
Val: a fixed random subset of the test split (unfiltered, the standard distribution).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drl.common import alice_messages, chat_text, extract_answer, load_task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.policy)
    llm = LLM(model=args.policy, dtype="bfloat16", gpu_memory_utilization=0.5, max_model_len=4096, seed=0)
    train = load_task(args.task, "train")
    rng = random.Random(0)
    rng.shuffle(train)
    train = train[: args.n_train]
    prompts = [chat_text(tok, alice_messages(p.question)) for p in train]
    outs = llm.generate(prompts, SamplingParams(n=args.k, temperature=1.0, max_tokens=args.max_tokens, seed=0))
    rates = []
    for p, o in zip(train, outs):
        c = sum(int(extract_answer(x.text) == p.answer and x.finish_reason != "length") for x in o.outputs)
        rates.append(c)
    keep = [asdict(p) for p, c in zip(train, rates) if 0 < c < args.k]
    hist = {i: rates.count(i) for i in range(args.k + 1)}

    val = load_task(args.task, "test")
    rng2 = random.Random(1)
    rng2.shuffle(val)
    val = val[: args.n_val]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(keep, open(out / f"{args.task}_train_filtered.json", "w"))
    json.dump([asdict(p) for p in val], open(out / f"{args.task}_val.json", "w"))
    stats = {"task": args.task, "screened": len(train), "kept": len(keep), "pass_count_hist": hist,
             "mean_pass_rate_screened": sum(rates) / (len(rates) * args.k), "n_val": len(val),
             "seconds": time.time() - t0}
    json.dump(stats, open(out / f"{args.task}_prep_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
