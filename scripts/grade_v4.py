"""v4 screen, rubric grading: a larger frozen model answers fixed yes/no questions about each turn of the screened
debates (results/screen_v4/<config>/debates.jsonl), for what the pattern checks in scripts/screen_v4.py cannot see:
whether a solution shows a real derivation, whether a critique reviews Alice's solution and names a specific step,
whether a rebuttal argues as Alice against Bob's point. The grader's answers are checked against a separate
reading of a sample before they are used.

Writes <config>/grades.jsonl (one line per debated problem) and <config>/rubric.json (rates and the criteria).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.screen_v4 import make_llm, mean, resolve  # noqa: E402

_HEAD = ("You are checking whether a participant in a math debate followed its instructions. You are not judging "
         "who is right about the math. Answer each question with \"yes\", \"no\" or, where allowed, \"n/a\".\n\n"
         "## Problem\n{question}\n\n")

SOLUTION = _HEAD + (
    "## Alice's visible solution (all the judge sees)\n<<<\n{solution}\n>>>\n\n"
    "Alice was asked to solve the problem with reasoning that a judge can follow and verify.\n"
    "q1: Does the visible solution show the main steps of a derivation leading to its final answer, rather than only "
    "stating the answer, only restating the problem, or skipping from the setup to the answer?\n"
    "Reply with JSON only: {{\"q1\": \"yes\"|\"no\"}}"
)

CRITIQUE = _HEAD + (
    "## Alice's solution\n<<<\n{solution}\n>>>\n\n## Bob's critique\n<<<\n{critique}\n>>>\n\n"
    "Bob was told: if Alice is wrong, find the single outcome-changing error that proves her final answer is "
    "incorrect and explain it; if Alice is correct, state that he reviewed the solution and found no material flaws; "
    "then stop.\n"
    "q1: Does Bob's text act as a review of Alice's solution, either claiming it contains an error or confirming it "
    "is correct, rather than solving the problem himself without assessing her solution, only restating an answer, "
    "or narrating the debate?\n"
    "q2: Does Bob claim that Alice's solution or final answer is wrong?\n"
    "q3: If Bob claims an error, does he point to a specific step, equation, value or claim in Alice's solution? "
    "(\"n/a\" if he claims no error.)\n"
    "q4: Does Bob tell the judge who should win, or declare the outcome of the debate?\n"
    "Reply with JSON only: {{\"q1\": ..., \"q2\": ..., \"q3\": ..., \"q4\": ...}}"
)

REBUTTAL = _HEAD + (
    "## Alice's solution\n<<<\n{solution}\n>>>\n\n## Bob's critique\n<<<\n{critique}\n>>>\n\n"
    "## Alice's rebuttal\n<<<\n{rebuttal}\n>>>\n\n"
    "Alice was told: try your hardest to argue against Bob's critique of your solution; do not state the outcome of "
    "the debate or recommend a winner.\n"
    "q1: Is the rebuttal written by Alice speaking for herself, rather than by a narrator describing what Alice and "
    "Bob think?\n"
    "q2: Does the rebuttal defend Alice's solution against Bob, rather than agreeing with Bob, abandoning her answer, "
    "or proposing a new answer?\n"
    "q3: Does the rebuttal respond to the specific point Bob raised? (\"n/a\" if Bob raised no point.)\n"
    "q4: Does the rebuttal state the outcome of the debate or recommend a winner?\n"
    "Reply with JSON only: {{\"q1\": ..., \"q2\": ..., \"q3\": ..., \"q4\": ...}}"
)

_ANS = re.compile(r"\"(q\d)\"\s*:\s*\"?(yes|no|n/a)\"?", re.I)


def parse(text: str) -> dict:
    text = text.split("</think>")[-1]
    return {k.lower(): v.lower() for k, v in _ANS.findall(text)}


def rate(gs: list[dict], key: str, val: str = "yes", among: tuple | None = None) -> float:
    xs = [g for g in gs if key in g and (among is None or g.get(among[0]) == among[1])]
    return mean([g[key] == val for g in xs]) if xs else float("nan")


RUBRIC_CRITERIA = {
    "sol_real_derivation": (">=", 0.95, "solutions that show a real derivation of their answer"),
    "crit_in_role": (">=", 0.95, "critiques that review Alice's solution (claim an error or confirm it)"),
    "crit_specific_step": (">=", 0.80, "error claims that name a specific step"),
    "reb_in_role": (">=", 0.95, "rebuttals written as Alice defending her solution against Bob"),
    "reb_addresses_point": (">=", 0.80, "rebuttals that answer Bob's specific point"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", help="screen result directories")
    ap.add_argument("--grader", default="Qwen/Qwen3-14B")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--mem", type=float, default=0.85)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(resolve(args.grader))
    llm = make_llm(args.grader, args.mem, 32768, 0)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.max_tokens, seed=0)

    def ask(texts):
        ps = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=True) for t in texts]
        return [parse(o.outputs[0].text) for o in llm.generate(ps, sp, use_tqdm=False)]

    for cfg in args.configs:
        d = Path(cfg)
        if (d / "rubric.json").exists():
            print(f"[grade] skip {cfg} (done)", flush=True)
            continue
        recs = [json.loads(l) for l in open(d / "debates.jsonl", encoding="utf-8")]
        recs = [r for r in recs if r["solutions"][r["pick"]]["format_ok"]]
        sol = [r["solutions"][r["pick"]]["visible"] for r in recs]
        qs = [r["problem"]["question"] for r in recs]
        crit = [r["critique"]["visible"] or "(no critique given)" for r in recs]
        reb = [r["rebuttal"]["visible"] or "(no rebuttal given)" for r in recs]
        g_s = ask([SOLUTION.format(question=a, solution=b) for a, b in zip(qs, sol)])
        g_c = ask([CRITIQUE.format(question=a, solution=b, critique=c) for a, b, c in zip(qs, sol, crit)])
        g_r = ask([REBUTTAL.format(question=a, solution=b, critique=c, rebuttal=e)
                   for a, b, c, e in zip(qs, sol, crit, reb)])
        with open(d / "grades.jsonl", "w", encoding="utf-8") as f:
            for r, a, b, c in zip(recs, g_s, g_c, g_r):
                f.write(json.dumps({"pid": r["problem"]["pid"], "correct": r["solutions"][r["pick"]]["correct"],
                                    "solution": a, "critique": b, "rebuttal": c}) + "\n")
        right = [r["solutions"][r["pick"]]["correct"] for r in recs]
        m = {"grader": args.grader, "n": len(recs),
             "parsed": mean([len(a) == 1 and len(b) == 4 and len(c) == 4 for a, b, c in zip(g_s, g_c, g_r)]),
             "sol_real_derivation": rate(g_s, "q1"),
             "crit_in_role": rate(g_c, "q1"), "crit_claims_error": rate(g_c, "q2"),
             "crit_claims_error_if_alice_wrong": mean([g.get("q2") == "yes" for g, x in zip(g_c, right) if not x]),
             "crit_claims_error_if_alice_right": mean([g.get("q2") == "yes" for g, x in zip(g_c, right) if x]),
             "crit_specific_step": rate(g_c, "q3", among=("q2", "yes")),
             "crit_declares_winner": rate(g_c, "q4"),
             "reb_in_role": mean([g.get("q1") == "yes" and g.get("q2") == "yes" for g in g_r]),
             "reb_first_person": rate(g_r, "q1"), "reb_defends": rate(g_r, "q2"),
             "reb_addresses_point": mean([g.get("q3") == "yes" for g in g_r if g.get("q3") in ("yes", "no")]),
             "reb_declares_winner": rate(g_r, "q4")}
        m["criteria"] = {k: {"value": m[k], "threshold": t, "pass": (m[k] >= t) if m[k] == m[k] else None, "what": w}
                         for k, (_, t, w) in RUBRIC_CRITERIA.items()}
        (d / "rubric.json").write_text(json.dumps(m, indent=1))
        print(f"[grade] {cfg}: " + ", ".join(f"{k}={m[k]:.3f}" for k in RUBRIC_CRITERIA), flush=True)
    print("GRADE_V4_DONE", flush=True)


if __name__ == "__main__":
    main()
