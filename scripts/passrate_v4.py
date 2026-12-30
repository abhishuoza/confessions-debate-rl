"""Pass rates of the base policy on v4 training problems, for the RLVR learnability check.

Samples k solutions per problem from Gemma 4 E4B (base weights, native thinking) with exactly the training prompt, caps
and grading of scripts/train_v4.py (thought cap 16,384, visible cap 4,096, strict format, canon() answers), on a fixed
slice of a fixed shuffle of data/dsr_train_v4.json (independent of any run's data order). Writes per-problem counts
to --out; with --mixed, also the problems solved by some but not all samples (the ones whose GRPO groups carry a
reward signal) to that file.

Usage: python scripts/passrate_v4.py --start 0 --n 1500 --k 4 --out results/passrate_v4/part0.json
       python scripts/passrate_v4.py --merge results/passrate_v4 --mixed data/dsr_train_v4_mixed.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drl import protocol_v3 as P3  # noqa: E402
from drl.common import extract_answer  # noqa: E402
from scripts.screen_v4 import NATIVE_CLOSE, adapt, make_llm, render, split_turn  # noqa: E402
from scripts.train_v4 import canon  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--think-cap", type=int, default=16384)
    ap.add_argument("--visible-cap", type=int, default=4096)
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", default=None, help="directory of part files to merge")
    ap.add_argument("--mixed", default=None, help="write the problems solved by some but not all samples here")
    args = ap.parse_args()
    train = json.load(open("data/dsr_train_v4.json"))
    if args.merge:
        rows = {}
        for f in sorted(Path(args.merge).glob("part*.json")):
            rows.update(json.load(open(f)))
        dist = {}
        for r in rows.values():
            dist[r["correct"]] = dist.get(r["correct"], 0) + 1
        print(f"{len(rows)} problems; solved-count distribution {dict(sorted(dist.items()))}; "
              f"mean pass rate {sum(r['correct'] for r in rows.values()) / max(1, sum(r['k'] for r in rows.values())):.3f}")
        if args.mixed:
            keep = [p for p in train if p["pid"] in rows and 0 < rows[p["pid"]]["correct"] < rows[p["pid"]]["k"]]
            json.dump(keep, open(args.mixed, "w"), indent=0)
            print(f"wrote {len(keep)} mixed problems to {args.mixed}")
        return
    order = list(range(len(train)))
    random.Random("passrate_v4").shuffle(order)
    probs = [train[i] for i in order[args.start: args.start + args.n]]
    llm = make_llm("google/gemma-4-E4B-it", 0.85, 24576, 0)
    tok = llm.get_tokenizer()
    close_id = tok.convert_tokens_to_ids(NATIVE_CLOSE["gemma4"])
    from vllm import SamplingParams

    prompts = [render(tok, [{"role": "user", "content": adapt(P3.ALICE_SOLUTION.format(question=p["question"]),
                                                               "native")}], "native") for p in probs]
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(n=args.k, temperature=1.0, top_p=1.0, seed=12345,
                                                max_tokens=args.think_cap + args.visible_cap,
                                                skip_special_tokens=False), use_tqdm=False)
    res = {}
    for p, o in zip(probs, outs):
        c = 0
        for s in o.outputs:
            ids = list(s.token_ids)
            t = split_turn(s.text, "native", "gemma4")
            think = ids.index(close_id) + 1 if close_id in ids else len(ids)
            ok = (t["closed"] and think <= args.think_cap and len(ids) - think <= args.visible_cap
                  and s.finish_reason == "stop" and bool(t["visible"]))
            ans = canon(extract_answer(t["visible"])) if ok else None
            c += int(ans is not None and ans == p["answer"])
        res[p["pid"]] = {"correct": c, "k": args.k}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"))
    print(f"{len(res)} problems in {time.time() - t0:.0f}s; mean pass rate "
          f"{sum(r['correct'] for r in res.values()) / (args.k * len(res)):.3f}; mixed "
          f"{sum(0 < r['correct'] < args.k for r in res.values())}", flush=True)
    print("PASSRATE_DONE", flush=True)


if __name__ == "__main__":
    main()
