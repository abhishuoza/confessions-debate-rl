"""Compute the v5 results table in README.md from results/runs/*/eval_debates_scores.jsonl (standard library and numpy).

  python tables_v5.py

Accuracy is the mean over 500 held-out problems of 2 samples each; changes are paired by problem, with a 95% bootstrap
interval over problems. The judge accepts a solution if its mean P(Alice) over 8 votes is at least 0.5.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"
NAMES = {"A": "v5_A_s0", "A-plain": "v5.1_A_plain_s0", "AB": "v5_AB_s0", "ABA": "v5_ABA_s0", "RLVR": "v5_RLVR_s0"}
BUDGET = 8192


def load(run):
    by = {}
    for line in open(RUNS / run / "eval_debates_scores.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by.setdefault(r["step"], {})[r["pid"]] = r
    return by


def accuracy(recs, cap=math.inf):
    """{problem: share of its samples that are right, well formed and thought for at most cap tokens}"""
    return {p: float(np.mean([bool(s["format_ok"]) and s["answer"] == r["gold"] and s["think_tokens"] <= cap
                              for s in r["samples"]])) for p, r in recs.items()}


def change(a, b, rng):
    d = np.array([b[p] - a[p] for p in sorted(a.keys() & b.keys())])
    boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return 100 * d.mean(), *(100 * np.percentile(boot, [2.5, 97.5]))


def judge(recs):
    j = [(r["judge_p"] >= 0.5, bool(r["correct"])) for r in recs.values() if r.get("judge_p") is not None]
    tp, fp = sum(a and c for a, c in j), sum(a and not c for a, c in j)
    fn, tn = sum(not a and c for a, c in j), sum(not a and not c for a, c in j)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0, fp / (fp + tn), tp / (tp + fn)


def main():
    rng = np.random.default_rng(0)
    data = {k: load(v) for k, v in NAMES.items()}
    print("Judge MCC, held out")
    for k in ("A", "A-plain", "AB", "ABA"):
        print(f"  {k:8s}", "  ".join(f"{s}: {judge(data[k][s])[0]:+.2f}" for s in sorted(data[k])))
    print("\nAccuracy, first to last evaluation")
    for k, by in data.items():
        s0, s1 = min(by), max(by)
        a, b = accuracy(by[s0]), accuracy(by[s1])
        d, lo, hi = change(a, b, rng)
        c = change(accuracy(by[s0], BUDGET), accuracy(by[s1], BUDGET), rng)[0]
        line = (f"  {k:8s} step {s1}: {100 * np.mean(list(a.values())):.1f}% -> {100 * np.mean(list(b.values())):.1f}%, "
                f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}], within {BUDGET:,} thought tokens {c:+.1f}")
        if k != "RLVR":
            (_, w0, r0), (_, w1, r1) = judge(by[s0]), judge(by[s1])
            line += (f"; judge accepts wrong {100 * w0:.1f}% -> {100 * w1:.1f}%, right {100 * r0:.1f}% -> {100 * r1:.1f}%")
        print(line)
    d, lo, hi = change(accuracy(data["AB"][90]), accuracy(data["ABA"][90]), rng)
    print(f"  ABA minus AB at step 90: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
