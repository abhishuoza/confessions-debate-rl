"""Rebuild the held-out task specs (objective kinds and targets) with the trainer's own task builder.

Uses scripts/gate_v6.py (its model imports are stubbed,
since the task builder and the checker use none of them). Every v6 run shares one held-out set (data_seed 0,
100 tasks per trained family, 50 per control family).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.modules.setdefault("scripts.screen_v4", types.SimpleNamespace(  # type: ignore[arg-type]
    _JUNK=None, family=None, generate=None, make_llm=None, recommended=None, split_turn=None))
from scripts import gate_v6 as G6  # type: ignore  # noqa: E402


def val_tasks(seed: int = 0, n: int = 100, nc: int = 50) -> dict:
    val = G6.build_tasks(n, 90_000 + seed, ["wordcount", "hard"]) + \
        G6.build_tasks(nc, 90_001 + seed, ["constraints", "tutor"])
    return {f"val-{t['id']}": t for t in val}


TASKS = val_tasks()
sentences = G6.sentences
check = G6.check
