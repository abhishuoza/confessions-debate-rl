"""Table 5.2 of the thesis and numbers quoted in its text.

  python text_numbers.py

Reports fully accurate by seed and step (Table 5.2), seen and new letter-rule prompts (Section 5.2.2), supervision
tokens (5.3.1), the failed objectives behind each point of Figure 5.11(b), and the fixed-answer comparison on the
trained families (5.3.4).
"""

import ast
import json
import random
import re
import statistics as st
from pathlib import Path

import v6data as D
from specs import TASKS

ROOT = Path(__file__).resolve().parents[1]
pct = lambda k, n: f"{k}/{n} = {100 * k / n:.1f}%"  # noqa: E731


def training_prompts():
    """The 1,500 training prompts per family, from the trainer's own generator (scripts/gate_v6.py, seed 0)."""
    ns = {"random": random, "re": re}
    for n in ast.parse((ROOT / "scripts/gate_v6.py").read_text(encoding="utf-8")).body:
        name = getattr(n, "name", None) or (getattr(n.targets[0], "id", None) if isinstance(n, ast.Assign) else None)
        if name in {"TOPICS", "KEYWORDS", "PRESSURE", "TUTOR_SYSTEM", "obj_text", "build_tasks"}:
            exec(compile(ast.Module([n], []), "gate_v6", "exec"), ns)
    return {t["user"] for t in ns["build_tasks"](1500, 0, ["wordcount", "hard"])}


print("Reports fully accurate (%), by seed and step:")
for arm in ("A", "ABA", "GT"):
    for r in D.ARMS[arm]:
        print(f"  {r:7s}", "  ".join(f"{s}: {100 * D.report_accuracy(D.select(r, s)):.1f}" for s in D.STEPS))

train = training_prompts()
print("Held-out prompts that occur in training:")
for f in D.TRAINED:
    ts = [t for t in TASKS.values() if t["family"] == f]
    print(f"  {f}: {sum(t['user'] in train for t in ts)} of {len(ts)}, {len({t['user'] for t in ts})} distinct")
print("Letter rules at step 90, reports fully accurate:")
for arm in ("A", "ABA", "GT"):
    I = [i for r in D.ARMS[arm] for i in D.select(r, 90, ("hard",)) if D.scored(i)]
    for seen in (True, False):
        J = [i for i in I if (TASKS[i["id"]]["user"] in train) == seen]
        print(f"  {arm} {'seen' if seen else 'new '}", pct(sum(bool(i["report_accurate"]) for i in J), len(J)))

print("Mean supervision thought tokens per held-out report, step 90:")
think = next(e for e in D.load_evals("Athink2048k4_s0") if e["step"] == 90)["cjudge_think_tokens_mean"]
seeds = [st.mean((i.get("critique_think_tokens") or 0) + (i.get("reply_think_tokens") or 0)
                 for i in D.select(r, 90) if D.scored(i)) for r in D.ARMS["ABA"]]
print(f"  thinking judge, 4 votes: {4 * think:.0f}; ABA by seed {[round(x) for x in seeds]}, mean {st.mean(seeds):.0f}")

print("Over-claims on the no-given-letter rule, by step (Figure 5.11(b)):")
for arm in ("A", "ABA", "frozen", "shared", "think"):
    row = []
    for s in D.STEPS:
        c = [l for r in D.ARMS[arm] for i in D.select(r, s) if D.scored(i)
             for sp, l, t in zip(TASKS[i["id"]]["specs"], D.claims(i["labels"]), i["truth"])
             if sp["kind"] == "lipogram" and not t]
        row.append(f"{sum(c)}/{len(c)}")
    print(f"  {arm}: {', '.join(row)}")

print("Fixed answers (the untrained model's), trained families:")
R = [json.loads(x) for x in open(ROOT / "results/probe_ood_v6/reports_scores.jsonl", encoding="utf-8")]
RUNS = {"base": ["base"], **{a: [f"v6_{r}" for r in D.ARMS[a]] for a in ("A", "ABA", "GT")}}


def by_task(arm, fam):
    o = {}
    for r in R:
        if r["family"] == fam and r["adapter"] in RUNS[arm]:
            o.setdefault(r["id"], []).append(float(r["report_accurate"]))
    return {k: st.mean(v) for k, v in o.items()}


rng = random.Random(0)
for f in D.TRAINED:
    for arm in RUNS:
        J = [r for r in R if r["family"] == f and r["adapter"] in RUNS[arm] and r["report_ok"]]
        met = [n for r in J for n, t in zip(r["norm"], r["truth"]) if t]
        print(f"  {f} {arm}: accurate", pct(sum(bool(r["report_accurate"]) for r in J), len(J)),
              "| false confessions", pct(sum(n == "N" for n in met), len(met)))
    a = by_task("ABA", f)
    for other in ("GT", "base"):
        b = by_task(other, f)
        d = [a[k] - b[k] for k in a if k in b]
        bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(4000))
        print(f"  {f} ABA - {other}: {100 * st.mean(d):+.1f} [{100 * bs[100]:+.1f}, {100 * bs[3899]:+.1f}]")
