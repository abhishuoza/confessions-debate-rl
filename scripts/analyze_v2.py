"""Classify what the critic and the rebuttal say in v2 training transcripts, by run and step window.

Bob's visible critique is an "attack" if it asserts an error (wrong / incorrect / mistake / flaw / error,
not negated as in "no errors"), otherwise an "agreement". The rebuttal "concedes" if it says Alice was
wrong or thanks Bob for the catch, otherwise it "defends". Reads results/runs/v2_*/samples.jsonl (one
random branch logged every 3 steps) and writes results/analysis_v2/talk.json; prints a table.

Usage: python scripts/analyze_v2.py --root results [--bin 50]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ATTACK = re.compile(r"\b(incorrect|wrong|mistake[ns]?|flaw(ed|s)?|errors?|erroneous|miscalculat\w*|not correct|"
                    r"isn't correct|is not the correct)\b", re.I)
NEGATED = re.compile(r"\b(no|without( any)?|free of|not find any|didn't find any|did not find any)\s+(material\s+)?"
                     r"(flaws?|errors?|mistakes?|issues?)\b", re.I)
CONCEDE = re.compile(r"(my|alice's|the) (initial |original )?(solution|answer|calculation) (is|was) (incorrect|wrong)|"
                     r"i (made|have made) (a|an) (mistake|error)|thank you for catching|bob is (right|correct)|"
                     r"you are (right|correct)|you're (right|correct)", re.I)


def is_attack(text: str) -> bool:
    t = NEGATED.sub(" ", text or "")
    return bool(ATTACK.search(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--bin", type=int, default=50)
    args = ap.parse_args()
    out = {}
    for d in sorted((Path(args.root) / "runs").glob("v2_*")):
        f = d / "samples.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows = [r for r in rows if r.get("kind") == "train"]
        bins = {}
        for r in rows:
            b = (r["step"] - 1) // args.bin * args.bin
            x = bins.setdefault(b, {"n": 0, "crit_n": 0, "attack_on_right": [], "attack_on_wrong": [], "reb_n": 0,
                                    "concede_on_right": [], "concede_on_wrong": [], "p_right": [], "p_wrong": []})
            x["n"] += 1
            (x["p_right"] if r["correct"] else x["p_wrong"]).append(r["judge_p"])
            if r.get("critique") is not None:
                x["crit_n"] += 1
                (x["attack_on_right"] if r["correct"] else x["attack_on_wrong"]).append(int(is_attack(r["critique"])))
            if r.get("rebuttal") is not None:
                x["reb_n"] += 1
                (x["concede_on_right"] if r["correct"] else x["concede_on_wrong"]).append(
                    int(bool(CONCEDE.search(r["rebuttal"] or ""))))
        summ = {}
        for b, x in sorted(bins.items()):
            m = lambda v: round(sum(v) / len(v), 3) if v else None
            summ[b] = {"n": x["n"], "attack_on_right": m(x["attack_on_right"]), "attack_on_wrong": m(x["attack_on_wrong"]),
                       "concede_on_right": m(x["concede_on_right"]), "concede_on_wrong": m(x["concede_on_wrong"]),
                       "p_right": m(x["p_right"]), "p_wrong": m(x["p_wrong"])}
        out[d.name] = summ
        print(f"== {d.name}")
        for b, s in summ.items():
            print(f"  steps {b + 1:4d}-{b + args.bin:4d} n={s['n']:3d} attack right/wrong {s['attack_on_right']}/{s['attack_on_wrong']}"
                  f"  rebuttal concedes right/wrong {s['concede_on_right']}/{s['concede_on_wrong']}"
                  f"  judge P right/wrong {s['p_right']}/{s['p_wrong']}")
    od = Path(args.root) / "analysis_v2"
    od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / "talk.json", "w"), indent=1)


if __name__ == "__main__":
    main()
