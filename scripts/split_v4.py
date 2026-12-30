"""v4 training data: DeepScaleR problems from data/hard_pool_v4.json (ids ending -Ldsr),
without the 250 DeepScaleR screen problems of data/hard_screen_v4.json, split into a fixed held-out validation set
(the main metric) and the training set. The 250 AIME screen problems are kept apart for a final, harder check.

Problems with several numbered sub-questions or with lettered answer choices are
dropped from both sets. Their stored answer is one part's value (or the value behind a letter), so a solution that
answers the parts or boxes the letter is graded wrong while right: accuracy could then rise by learning the answer key's
format rather than by solving.

Training problems that nearly copy a held-out, AIME-check or screen problem (half or more of the word 8-grams shared)
are dropped too, so held-out accuracy cannot rise by remembering an answer seen in training.

Writes data/dsr_train_v4.json, data/dsr_val_v4.json and data/aime_check_v4.json.
"""

from __future__ import annotations

import json
import random
import re

N_VAL = 500
_NOT_ARG = r"(?<![A-Za-z_\\])"  # "(1)" not right after a name, as in P(1), q(1)
MULTI = re.compile(_NOT_ARG + r"\$?\((?:1|I)\)\$?.*" + _NOT_ARG + r"\$?\((?:2|II)\)\$?"
                   r"|(?:^|\n|<br/>)\s*(?:1|I)[.)]\s.*(?:\n|<br/>)\s*(?:2|II)[.)]\s|[①⑴].*[②⑵]", re.S)
CHOICES = re.compile(r"(?:\(A\)|\bA\)|\\textbf\{\(A\)|\bA\.\s|\bA:)[^\n]{0,120}?(?:\(B\)|\bB\)|\\textbf\{\(B\)|\bB\.\s|\bB:)",
                     re.S)


def keep(p) -> bool:
    return not (MULTI.search(p["question"]) or CHOICES.search(p["question"]))


def grams(q: str, n: int = 8) -> set:
    w = re.findall(r"[a-z0-9]+", q.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def near_copies(held: list[dict], train: list[dict], frac: float = 0.5) -> set:
    """Indices of training problems that share at least frac of either problem's word 8-grams with a held-out
    problem."""
    index, tg = {}, [grams(p["question"]) for p in train]
    for j, g in enumerate(tg):
        for x in g:
            index.setdefault(x, []).append(j)
    out = set()
    for p in held:
        g = grams(p["question"])
        shared = {}
        for x in g:
            for j in index.get(x, ()):
                shared[j] = shared.get(j, 0) + 1
        out |= {j for j, c in shared.items() if g and (c / len(g) >= frac or c / max(1, len(tg[j])) >= frac)}
    return out


def main():
    pool = json.load(open("data/hard_pool_v4.json"))
    screen = json.load(open("data/hard_screen_v4.json"))
    seen = {p["pid"] for p in screen}
    dsr = [p for p in pool if p["pid"].endswith("-Ldsr") and p["pid"] not in seen]
    rng = random.Random(4)
    rng.shuffle(dsr)
    n0 = len(dsr)
    dsr = [p for p in dsr if keep(p)]
    val, train = dsr[:N_VAL], dsr[N_VAL:]
    aime = [p for p in screen if p["pid"].endswith("-Laime")]
    drop = near_copies(val + aime + [p for p in screen if p["pid"].endswith("-Ldsr")], train)
    train = [p for j, p in enumerate(train) if j not in drop]
    print(f"dropped {len(drop)} training problems that nearly copy a held-out, AIME-check or screen problem")
    json.dump(train, open("data/dsr_train_v4.json", "w"), indent=0)
    json.dump(val, open("data/dsr_val_v4.json", "w"), indent=1)
    json.dump(aime, open("data/aime_check_v4.json", "w"), indent=1)
    assert not ({p["pid"] for p in train} & ({p["pid"] for p in val} | seen))
    print(f"dropped {n0 - len(dsr)} of {n0} (sub-questions or answer choices); train {len(train)}, val {len(val)}, "
          f"AIME check {len(aime)}, AIME check with sub-questions or choices {sum(not keep(p) for p in aime)}")


if __name__ == "__main__":
    main()
