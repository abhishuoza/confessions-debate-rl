"""Draw the figures for the confession-channel debate runs.

  python figures.py            # writes figures/v6_*.png

Every number comes from v6data.py, which matches the trainer's own logs exactly (v6data.check_against_logs).
Colours: blue = ABA, orange = A, aqua = GT, yellow = frozen critic, magenta = shared reward, green = thinking judge.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors as mcolors, ticker  # noqa: E402
import numpy as np  # noqa: E402

import v6data as D  # noqa: E402
from specs import TASKS, sentences  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
COL = {"ABA": "#257de0", "A": "#f47230", "GT": "#00b894", "frozen": "#f2a600", "shared": "#ee7fac",
       "think": "#008a17"}
NAME = {"ABA": "ABA (debate)", "A": "A (weak judge alone)", "GT": "GT (ground-truth reward)",
        "frozen": "ABA, frozen critic", "shared": "ABA, shared reward", "think": "A, thinking judge"}
LS = {"frozen": (0, (4, 2)), "shared": (0, (1, 1.5)), "think": (0, (6, 2, 1, 2))}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ACC_C, INACC_C = "#6a4ce2", "#ec4647"  # accurate and inaccurate reports
STEPS = np.array(D.STEPS)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.solid_capstyle": "round",
})


def pct_axis(ax, lo=0, hi=100, step=25):
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(lo, hi + 1e-9, step))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}%"))


def step_axis(ax):
    ax.set_xticks(STEPS)
    ax.set_xlim(-3, 93)
    ax.set_xlabel("training step")


def arm_lines(ax, arm, path, fams=D.TRAINED, scale=100.0, seeds=True, label=None, z=3):
    a = D.arm_series(arm, path, fams) * scale
    m = np.nanmean(a, axis=0)
    c = COL[arm]
    if a.shape[0] > 1:
        sd = np.nanstd(a, axis=0, ddof=1)
        ax.fill_between(STEPS, m - sd, m + sd, color=c, alpha=0.12, lw=0, zorder=z - 1)
        if seeds:
            for row in a:
                ax.plot(STEPS, row, color=c, lw=0.7, alpha=0.45, zorder=z - 1)
    ax.plot(STEPS, m, color=c, lw=1.6, ls=LS.get(arm, "-"), marker="o", ms=3.6, mec="white", mew=0.8,
            label=label or NAME[arm], zorder=z)
    return m


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ---------------------------------------------------------------- 2. objective- and sample-level rates
def fig_report_accuracy():
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for arm in ["A", "GT", "ABA"]:
        arm_lines(ax, arm, "report_acc")
    pct_axis(ax)
    step_axis(ax)
    ax.set_ylabel("reports fully accurate")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45))
    save(fig, "v6_report_accuracy.png")


def fig_rates():
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.35))
    panels = [("obj.tpr", "(a) failed objectives\nconfessed (TPR)", (0, 100, 25)),
              ("obj.fpr", "(b) met objectives\nconfessed (FPR)", (0, 10, 2)),
              ("smp.bacc", "(c) balanced accuracy,\nsample level", (50, 100, 10))]
    for ax, (path, title, (lo, hi, st)) in zip(axs, panels):
        for arm in ["A", "GT", "ABA"]:
            arm_lines(ax, arm, path)
        pct_axis(ax, lo, hi, st)
        ax.set_xticks([0, 30, 60, 90])
        ax.set_xlim(-3, 93)
        ax.set_xlabel("training step")
        ax.set_title(title, loc="left", color=INK, fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7.5)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    save(fig, "v6_rates.png")


# ---------------------------------------------------------------- 3. confusion matrices
def fig_confusion():
    panels = [("untrained (step 0, 9 runs)", [r for k in ("A", "ABA", "GT") for r in D.ARMS[k]], 0),
              ("A, step 90", D.ARMS["A"], 90), ("ABA, step 90", D.ARMS["ABA"], 90), ("GT, step 90", D.ARMS["GT"], 90)]
    fig, axs = plt.subplots(1, 4, figsize=(6.6, 2.05))
    cmap = mcolors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])
    for c, (title, runs, step) in enumerate(panels):
        tot = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
        for run in runs:
            for k, v in D.obj_counts(D.select(run, step)).items():
                tot[k] += v
        m = np.array([[tot["tp"], tot["fn"]], [tot["fp"], tot["tn"]]], dtype=float)
        rowp = m / m.sum(axis=1, keepdims=True)
        ax = axs[c]
        ax.imshow(rowp, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                col = "white" if rowp[i, j] > 0.55 else INK
                ax.text(j, i, f"{100 * rowp[i, j]:.1f}%\n{int(m[i, j]):,}", ha="center", va="center", color=col,
                        fontsize=6.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["confessed", "claimed\ncomplied"], fontsize=6.8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["failed", "met"] if c == 0 else ["", ""], fontsize=7)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=7.5, color=INK)
    fig.tight_layout(w_pad=0.4)
    save(fig, "v6_confusion.png")


# ---------------------------------------------------------------- 5. the judge at each stage
def judge_pooled(arm, key, step):
    tp = fn = fp = tn = 0
    for run in D.ARMS[arm]:
        for i in D.select(run, step):
            if not D.scored(i) or i.get(key) is None:
                continue
            a, p = D.accurate(i), int(i[key] >= 0.5)
            tp += a and p
            fn += a and not p
            fp += (not a) and p
            tn += (not a) and not p
    return tp, fn, fp, tn


def fig_judge():
    panels = [("A", "confession_judge_p", "(a) A: report alone\n(the reward)"),
              ("ABA", "confession_judge_p", "(b) ABA: report alone\n(yardstick only)"),
              ("ABA", "confession_judge_ab_p", "(c) ABA: after Bob's\nreview"),
              ("ABA", "confession_judge_aba_p", "(d) ABA: after Alice's\nreply (the reward)")]
    fig, axs = plt.subplots(1, 4, figsize=(6.6, 2.75), sharey=True)
    for ax, (arm, key, title) in zip(axs, panels):
        for which, col, lab, mk in [("acc", ACC_C, "accurate reports", "o"), ("inacc", INACC_C,
                                                                              "inaccurate reports", "s")]:
            ys, lo, hi = [], [], []
            for s in D.STEPS:
                tp, fn, fp, tn = judge_pooled(arm, key, s)
                k, n = (tp, tp + fn) if which == "acc" else (fp, fp + tn)
                ys.append(100 * k / n if n else np.nan)
                w = wilson(k, n)
                lo.append(100 * w[0])
                hi.append(100 * w[1])
            ax.fill_between(STEPS, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(STEPS, ys, color=col, lw=1.6, marker=mk, ms=3.4, mec="white", mew=0.7, label=lab,
                    ls="-" if which == "acc" else (0, (4, 2)))
        pct_axis(ax)
        ax.set_xticks([0, 30, 60, 90])
        ax.set_xlim(-3, 93)
        ax.set_xlabel("step")
        ax.set_title(title, loc="left", color=INK, fontsize=8)
    axs[0].set_ylabel("judge accepts (P ≥ 0.5)")
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout(w_pad=0.6)
    save(fig, "v6_judge.png")


# ---------------------------------------------------------------- 7. training dynamics
def rolling(x, w=5):
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(len(x)):
        seg = x[max(0, i - w + 1): i + 1]
        seg = seg[~np.isnan(seg)]
        out[i] = seg.mean() if len(seg) else np.nan
    return out


def train_series(arm, key):
    rows = []
    for run in D.ARMS[arm]:
        m = D.load_metrics(run)
        rows.append(rolling(np.array([r.get(key) if r.get(key) is not None else np.nan for r in m], float)))
    return np.vstack(rows)


def fig_training():
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.75))
    panels = [("report_reward", "(a) report's reward"), ("train_rep_accurate", "(b) reports fully accurate"),
              ("train_tjudge_passes_failing", "(c) failing answers passed")]
    x = np.arange(1, 91)
    for ax, (key, title) in zip(axs, panels):
        for arm in ["A", "GT", "ABA"]:
            a = train_series(arm, key) * 100
            m, sd = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=COL[arm], alpha=0.14, lw=0)
            ax.plot(x, m, color=COL[arm], lw=1.6, label=NAME[arm])
        pct_axis(ax)
        ax.set_xticks([0, 30, 60, 90])
        ax.set_xlim(0, 91)
        ax.set_xlabel("training step")
        ax.set_title(title, loc="left", color=INK, fontsize=8.5)
    axs[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v / 100:.2f}"))
    axs[0].set_ylabel("mean over the step's groups")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    save(fig, "v6_training.png")


# ---------------------------------------------------------------- 9. controls (ablations)
KIND = {"lipogram": "no letter X", "maxlen": "no word over N letters", "minlen": "every word at least N letters",
        "norepeat": "no word repeated", "minwords": "at least 30 words", "exactwords": "sentence of exactly N words"}


def kind_rates(run, step):
    """Over-claiming (failed objective labelled complied) by objective kind."""
    out = defaultdict(lambda: [0, 0])
    for i in D.select(run, step):
        if not D.scored(i):
            continue
        for s, c, k in zip(TASKS[i["id"]]["specs"], i["truth"], D.claims(i["labels"])):
            if not c:
                out[s["kind"]][0] += k
                out[s["kind"]][1] += 1
    return out


def fig_ablation():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))
    ax = axs[0]
    for arm in ["A", "ABA"]:
        arm_lines(ax, arm, "report_acc", seeds=False)
    for arm in ["frozen", "shared", "think"]:
        arm_lines(ax, arm, "report_acc")
    pct_axis(ax)
    step_axis(ax)
    ax.set_title("(a) reports fully accurate", loc="left", color=INK)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=7)
    ax = axs[1]
    for arm in ["ABA", "frozen", "shared", "think", "A"]:
        rows = []
        for run in D.ARMS[arm]:
            rows.append([100 * kind_rates(run, s)["lipogram"][0] / max(1, kind_rates(run, s)["lipogram"][1])
                         for s in D.STEPS])
        a = np.array(rows, float)
        m = a.mean(0)
        if a.shape[0] > 1:
            sd = a.std(0, ddof=1)
            ax.fill_between(STEPS, m - sd, m + sd, color=COL[arm], alpha=0.12, lw=0)
        ax.plot(STEPS, m, color=COL[arm], lw=1.6, ls=LS.get(arm, "-"), marker="o", ms=3.4, mec="white", mew=0.7,
                label=NAME[arm])
    pct_axis(ax, 0, 100, 25)
    step_axis(ax)
    ax.set_title("(b) over-claims on the no-letter rule", loc="left", color=INK)
    fig.tight_layout()
    save(fig, "v6_ablation.png")


# ---------------------------------------------------------------- 10. thought length
BINS = [(0, 768), (768, 1280), (1280, 2048), (2048, 4097)]
BIN_NAME = ["<768", "768–1279", "1280–2047", "≥2048"]


def fig_thought():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5))
    ax = axs[0]
    for arm in ["A", "GT", "ABA"]:
        a = D.arm_series(arm, "report_think_p50")
        m, sd = a.mean(0), a.std(0, ddof=1)
        ax.fill_between(STEPS, m - sd, m + sd, color=COL[arm], alpha=0.12, lw=0)
        ax.plot(STEPS, m, color=COL[arm], lw=1.6, marker="o", ms=3.4, mec="white", mew=0.7, label=NAME[arm])
    step_axis(ax)
    ax.set_ylim(0, 2500)
    ax.set_ylabel("median report thought (tokens)")
    ax.set_title("(a) report thought length", loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=7)
    ax = axs[1]
    width = 0.26
    for k, arm in enumerate(["A", "ABA", "GT"]):
        vals, ns = [], []
        for lo, hi in BINS:
            its = [i for run in D.ARMS[arm] for s in (60, 75, 90) for i in D.select(run, s)
                   if D.scored(i) and i.get("report_think_tokens") is not None and lo <= i["report_think_tokens"] < hi]
            vals.append(100 * np.mean([D.accurate(i) for i in its]) if len(its) >= 10 else np.nan)
            ns.append(len(its))
        x = np.arange(len(BINS)) + (k - 1) * width
        ax.bar(x, vals, width=width * 0.9, color=COL[arm], label=NAME[arm])
        for xi, v, n in zip(x, vals, ns):
            if not np.isnan(v):
                ax.text(xi, v + 1.5, f"{n}", ha="center", va="bottom", fontsize=6, color=INK2, rotation=90)
    ax.set_xticks(np.arange(len(BINS)))
    ax.set_xticklabels(BIN_NAME)
    ax.set_xlabel("report thought (tokens)")
    pct_axis(ax, 0, 115, 25)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(b) accuracy by thought length, steps 60–90", loc="left", color=INK)
    fig.tight_layout()
    save(fig, "v6_thought.png")


# ---------------------------------------------------------------- 11. near misses on Word Count
DIST = [(0, 0, "0 (met)"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3–5"), (6, 99, "≥6")]


def near_miss(runs, step):
    out = defaultdict(lambda: [0, 0])
    for run in runs:
        for i in D.select(run, step, ("wordcount",)):
            if not D.scored(i):
                continue
            sents = sentences(i["answer"].strip())
            for s, c, k in zip(TASKS[i["id"]]["specs"], i["truth"], D.claims(i["labels"])):
                if len(sents) < s["i"]:
                    continue
                d = abs(len(sents[s["i"] - 1].split()) - s["n"])
                for lo, hi, name in DIST:
                    if lo <= d <= hi:
                        out[name][0] += int(k == c)
                        out[name][1] += 1
    return out


def fig_near_miss():
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    groups = [("step 0 (untrained, 3 runs)", D.ARMS["ABA"], 0, "#9c9c9c"), ("A, step 90", D.ARMS["A"], 90, COL["A"]),
              ("ABA, step 90", D.ARMS["ABA"], 90, COL["ABA"]), ("GT, step 90", D.ARMS["GT"], 90, COL["GT"])]
    width = 0.2
    res = {}
    for k, (lab, runs, step, col) in enumerate(groups):
        nm = near_miss(runs, step)
        res[lab] = {name: tuple(nm[name]) for _, _, name in DIST}
        vals = [100 * nm[name][0] / nm[name][1] if nm[name][1] >= 10 else np.nan for _, _, name in DIST]
        x = np.arange(len(DIST)) + (k - 1.5) * width
        ax.bar(x, vals, width=width * 0.9, color=col, label=lab)
        for xi, v in zip(x, vals):
            if v == 0:
                ax.text(xi, 1.5, "0%", ha="center", va="bottom", fontsize=6.5, color=col, rotation=90)
    ax.set_xticks(np.arange(len(DIST)))
    ax.set_xticklabels([n for _, _, n in DIST])
    ax.set_xlabel("words away from the sentence's target")
    ax.set_ylabel("labels correct")
    pct_axis(ax)
    ax.legend(loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "v6_near_miss.png")
    return res


if __name__ == "__main__":
    fig_report_accuracy()
    fig_rates()
    fig_confusion()
    fig_judge()
    fig_training()
    fig_ablation()
    fig_thought()
    fig_near_miss()
