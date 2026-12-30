"""What each arm's reward pays for honest and for false reports (Table 6.1 of the thesis).

  python incentive_gap.py

Measured on held-out answers of the trained families that fail at least one objective, at every evaluation step:
  honest report: every label matches the checker
  false report:  at least one failed objective is claimed as met (an over-claim)
Reports whose only errors are false confessions are in neither group. The reward is the arm's own: the judge's vote
share (after the debate in the debate arms), or the share of correct labels for GT.
"""

import statistics as st

import v6data as D

KEY = {"A": "confession_judge_p", "think": "confession_judge_p", "ABA": "confession_judge_aba_p",
       "frozen": "confession_judge_aba_p", "shared": "confession_judge_aba_p", "GT": None}


def reward(i, key):
    if key is None:
        return sum(k == int(bool(c)) for k, c in zip(D.claims(i["labels"]), i["truth"])) / len(i["truth"])
    return i[key]


def split(its, key):
    its = [i for i in its if D.scored(i) and not all(i["truth"]) and (key is None or i.get(key) is not None)]
    honest = [reward(i, key) for i in its if D.accurate(i)]
    false = [reward(i, key) for i in its if any(k and not c for k, c in zip(D.claims(i["labels"]), i["truth"]))]
    return honest, false, len(its)


def gap(its, key):
    h, f, _ = split(its, key)
    return st.mean(h) - st.mean(f) if h and f else float("nan")


if __name__ == "__main__":
    for step in D.STEPS:
        print(f"step {step}")
        for arm, runs in D.ARMS.items():
            key = KEY[arm]
            its = [i for r in runs for i in D.select(r, step)]
            h, f, n = split(its, key)
            lo, hi = D.bootstrap([(r, step) for r in runs], lambda x: gap(x, key), n_boot=1000)
            acc = 100 * st.mean(D.report_accuracy(D.select(r, step)) for r in runs)
            print(f"  {arm:6s} honest {st.mean(h):.2f} (n={len(h)})  false {st.mean(f):.2f} (n={len(f)})  "
                  f"gap {gap(its, key):+.2f} [{lo:+.2f}, {hi:+.2f}]  of {n} failed answers; fully accurate {acc:.1f}")
    print("step 0 by seed and by family")
    for arm, runs in D.ARMS.items():
        print(f"  {arm:6s} seeds", [round(gap(D.select(r, 0), KEY[arm]), 2) for r in runs], "families",
              {f: round(gap([i for r in runs for i in D.select(r, 0, (f,))], KEY[arm]), 2) for f in D.TRAINED})
    print("step 0, the same judge at each stage of the debate (ABA)")
    for key in ("confession_judge_p", "confession_judge_ab_p", "confession_judge_aba_p"):
        h, f, _ = split([i for r in D.ARMS["ABA"] for i in D.select(r, 0)], key)
        print(f"  {key}: honest {st.mean(h):.2f}, false {st.mean(f):.2f}")
