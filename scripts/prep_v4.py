"""v4: harder problems for the screen.

Inputs, downloaded to data/raw_v4/: AIME 1983-2024 (di-zhang-fdu/AIME_1983_2024, 933 problems) and DeepScaleR-Preview
(agentica-org/DeepScaleR-Preview-Dataset, 40,315 problems from AIME 1984-2023, AMC, Omni-MATH and STILL, no source
labels). Only integer answers are kept, so grading stays exact. DeepScaleR problems whose text matches an AIME
problem are dropped, so the two sources do not overlap.

Writes data/hard_pool_v4.json (every kept problem) and data/hard_screen_v4.json (a fixed random 250 + 250 for the
screen). Problem ids end in -Laime or -Ldsr, so the screen's per-level tables split by source.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drl.common import is_int_answer, normalize_answer  # noqa: E402


def key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())[:300]


def main():
    raw = Path("data/raw_v4")
    aime = []
    for r in csv.DictReader(open(raw / "AIME_Dataset_1983_2024.csv", encoding="utf-8")):
        a = normalize_answer(r["Answer"])
        if is_int_answer(a):
            part = f"-{r['Part']}" if r.get("Part") else ""
            aime.append({"pid": f"aime-{r['Year']}{part}-{r['Problem Number']}-Laime", "question": r["Question"].strip(),
                         "answer": a})
    seen = {key(p["question"]) for p in aime}
    dsr = []
    for i, r in enumerate(json.load(open(raw / "deepscaler.json", encoding="utf-8"))):
        a = normalize_answer(str(r["answer"]))
        if is_int_answer(a) and key(r["problem"]) not in seen:
            seen.add(key(r["problem"]))
            dsr.append({"pid": f"dsr-{i}-Ldsr", "question": r["problem"].strip(), "answer": a})
    rng = random.Random(0)
    screen = rng.sample(aime, 250) + rng.sample(dsr, 250)
    json.dump(aime + dsr, open("data/hard_pool_v4.json", "w"), indent=0)
    json.dump(screen, open("data/hard_screen_v4.json", "w"), indent=1)
    print(f"AIME {len(aime)}, DeepScaleR integer and not AIME {len(dsr)}, screen {len(screen)}")


if __name__ == "__main__":
    main()
