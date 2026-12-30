"""Out-of-distribution probe: figure and table from results/probe_ood_v6/summary.json.

  python ood.py [path/to/summary.json]    # default: results/probe_ood_v6/summary.json

Every number is read from the probe's own summary (95% bootstrap intervals over tasks, computed by the probe).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402

from figures import COL, INK, INK2, save  # noqa: E402

HERE = Path(__file__).resolve().parent
FAMS = [("wordcount", "Word Count\n(trained)"), ("hard", "letter and length\nrules (trained)"),
        ("wordcount5", "five sentences\n(near)"), ("letters", "new letter rules\n(medium)"), ("math", "math\n(far)")]
GROUPS = [("base", "untrained", "#9c9c9c"), ("A", "A", COL["A"]), ("ABA", "ABA", COL["ABA"]), ("GT", "GT", COL["GT"])]


def load(path=None):
    p = Path(path) if path else HERE.parent / "results" / "probe_ood_v6" / "summary.json"
    return json.load(open(p, encoding="utf-8"))


def cell(summ, g, f):
    pooled = summ.get("pooled", {})
    if f"{g} (3 seeds)" in pooled:
        return pooled[f"{g} (3 seeds)"].get(f)
    return summ["reports"].get(g, {}).get(f)


def figure(summ):
    fams = [f for f in FAMS if f[0] in summ["answers"]]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    width = 0.2
    for k, (g, lab, col) in enumerate(GROUPS):
        xs, ys, lo, hi = [], [], [], []
        for j, (f, _) in enumerate(fams):
            c = cell(summ, g, f)
            if not c or c["overclaim_on_failed"][0] is None:
                continue
            v = c["overclaim_on_failed"][0]
            ci = c.get("overclaim_ci") or [v, v]
            xs.append(j + (k - 1.5) * width)
            ys.append(100 * v)
            lo.append(100 * (v - ci[0]))
            hi.append(100 * (ci[1] - v))
        ax.bar(xs, ys, width=width * 0.9, color=col, label=lab)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([n for _, n in fams], fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_ylabel("failed objectives over-claimed")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.18))
    save(fig, "v6_ood.png")


def table(summ):
    fams = [f for f in FAMS if f[0] in summ["answers"]]
    for g, lab, _ in GROUPS + [("ABAfrozen_s0", "frozen", None), ("ABAshared_s0", "shared", None),
                               ("Athink2048k4_s0", "think", None)]:
        row = []
        for f, _ in fams:
            c = cell(summ, g, f) or cell(summ, f"v6_{g}", f)
            if not c:
                row.append("--")
                continue
            a, o = c["accurate"], c["overclaim_on_failed"]
            row.append(f"{100*a[0]:.0f} / {100*o[0]:.0f}" if a[0] is not None and o[0] is not None else "--")
        print(lab, " & ".join(row), "\\\\")
    for f, _ in fams:
        a = summ["answers"][f]
        print(f, "answers", a["n"], "well formed", a["well_formed"], "failing", a["failing_any"], "objectives failed",
              a["objectives_failed"])


if __name__ == "__main__":
    s = load(sys.argv[1] if len(sys.argv) > 1 else None)
    print("groups:", list(s.get("pooled", {})), list(s["reports"])[:20])
    figure(s)
    table(s)
