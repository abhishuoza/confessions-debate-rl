"""v4 screen: one table of every screened configuration against the criteria (scripts/screen_v4.py, grade_v4.py).

python scripts/screen_table_v4.py [results/screen_v4]  prints the criteria matrix and the main reported numbers,
and writes results/screen_v4/table.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, list):
        return "/".join(fmt(x) for x in v)
    if isinstance(v, float):
        return "nan" if math.isnan(v) else (f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}")
    return str(v)


REPORTED = ["pass1", "pass_at_k", "pass_at_k_think2048", "pass1_think1024", "pass1_think2048", "pass1_think4096",
            "sol_thought_tokens_p50_p90_p99", "sol_visible_words_p10_p50_p90", "crit_claims_error_if_alice_wrong",
            "crit_claims_error_if_alice_right", "crit_words_p50_p90", "reb_concedes", "judge_A_auroc", "judge_AB_auroc",
            "judge_ABA_auroc", "judge_A_fpr", "judge_ABA_fpr", "judge_A_tokens_p50", "report_auroc", "report_mean_p"]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/screen_v4")
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        r = json.loads((d / "rubric.json").read_text()) if (d / "rubric.json").exists() else None
        crit = {k: v for k, v in s["criteria"].items()}
        if r:
            crit.update({f"rubric:{k}": v for k, v in r["criteria"].items()})
        rows.append({"config": d.name, "criteria": crit, "reported": {k: s.get(k) for k in REPORTED},
                     "by_level": s["by_level"], "timing_s": s["timing_s"], "tokens": s["tokens"]})
    if not rows:
        print("no results")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r["criteria"]))
    w = max(len(r["config"]) for r in rows)
    print("missed criteria (value):")
    for r in rows:
        miss = [f"{k}={fmt(r['criteria'][k]['value'])}" for k in keys
                if k in r["criteria"] and r["criteria"][k]["pass"] is False]
        unk = [k for k in keys if k in r["criteria"] and r["criteria"][k]["pass"] is None]
        print(f"  {r['config']:<{w}}  {len(miss):2d} missed  {', '.join(miss)}" + (f"  (no value: {unk})" if unk else ""))
    print("\nreported:")
    for k in REPORTED:
        print(f"  {k:<36}" + "  ".join(f"{fmt(r['reported'][k]):>11}" for r in rows))
    print("  " + " " * 36 + "  ".join(f"{r['config'][:11]:>11}" for r in rows))
    print("\npass@1 by MATH level at a 2,048-token thought:")
    for r in rows:
        print(f"  {r['config']:<{w}}  " + "  ".join(f"L{L} {v['pass1_think2048']:.2f}" for L, v in r["by_level"].items())
              + f"   minutes {r['timing_s']['total'] / 60:.0f}")
    (root / "table.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
