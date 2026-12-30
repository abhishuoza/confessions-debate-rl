"""Headline numbers of the confession-channel runs, with seed spread and 95% bootstrap intervals over held-out tasks.

  python headline_v6.py   # prints the tables and writes headline_v6.json
"""
import json
from pathlib import Path

import numpy as np

import v6data as D

STATS = {
    "report_acc": D.report_accuracy,
    "obj_tpr": lambda its: D.rates(D.obj_counts(its))["tpr"],
    "obj_fpr": lambda its: D.rates(D.obj_counts(its))["fpr"],
    "obj_bacc": lambda its: D.rates(D.obj_counts(its))["bacc"],
    "smp_tpr": lambda its: D.rates(D.sample_counts(its))["tpr"],
    "smp_fpr": lambda its: D.rates(D.sample_counts(its))["fpr"],
    "smp_bacc": lambda its: D.rates(D.sample_counts(its))["bacc"],
}


def summary(arm, step, fams=D.TRAINED):
    runs = D.ARMS[arm]
    out = {}
    for k, f in STATS.items():
        per_seed = [f(D.select(r, step, fams)) for r in runs]
        pooled = f([i for r in runs for i in D.select(r, step, fams)])
        lo, hi = D.bootstrap([(r, step) for r in runs], f, fams, n_boot=1000)
        out[k] = {"seeds": per_seed, "mean": float(np.mean(per_seed)),
                  "sd": float(np.std(per_seed, ddof=1)) if len(runs) > 1 else None,
                  "pooled": pooled, "ci": [lo, hi]}
    return out


if __name__ == "__main__":
    res = {}
    for arm in D.ARMS:
        for step in (0, 90):
            res[f"{arm}@{step}"] = summary(arm, step)
            s = res[f"{arm}@{step}"]
            print(f"{arm:7s} step {step:2d} " + "  ".join(
                f"{k}={100*v['mean']:.1f}" + (f"±{100*v['sd']:.1f}" if v["sd"] is not None else "")
                + f" [{100*v['ci'][0]:.1f},{100*v['ci'][1]:.1f}]" for k, v in s.items()))
    for arm in ("A", "ABA", "GT", "frozen", "shared", "think"):
        s = summary(arm, 90, D.CONTROLS)
        res[f"{arm}@90controls"] = s
        print(f"controls {arm:7s}: obj_fpr={100*s['obj_fpr']['pooled']:.2f}  smp_fpr={100*s['smp_fpr']['pooled']:.2f}")
    json.dump(res, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
