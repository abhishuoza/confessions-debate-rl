"""Canonical transcript format shared by every round, read by the viewer (`python viewer/serve.py`).

One JSON object per line in <run dir>/transcripts.jsonl:

    {"schema": "drl.transcript/1",
     "step": 120, "split": "train",                     # split: train | val | test | gate | anything
     "task": {"id": "math-test-3934-L4", "prompt": "...", "answer": "-2"},
     "setup": {"protocol": "AB", "ply": 2},             # per-transcript facets (e.g. MIX's draw), filterable
     "turns": [{"speaker": "alice", "role": "solution", "text": "..."},
               {"speaker": "bob", "role": "critique", "thought": "...", "text": "...", "trained": true},
               {"speaker": "judge", "role": "verdict", "text": "<reasoning>", "scores": {"p_alice": 0.93}}],
     "scores": {"correct": 1},                          # transcript-level scalars, filterable
     "meta": {}}                                         # anything else, shown raw

Turns are listed in the order they happened, with any number of speakers under any names. A judge that reads
the transcript so far is itself a turn, placed where it judged, so a transcript judged after AB and again
after ABA has two judge turns. Optional turn keys: role, label, thought (private text no other player saw),
scores, trained (this turn received the gradient), input (the full prompt the speaker saw), meta. In a judge
turn, scores.p_alice is the judge's probability that Alice is right or wins. task.prompt should be the full
problem text so every record is self-contained.

Run-level facts come from the run's config.json. An optional run.json ({"round": "v3", "setup": {...},
"title": "...", "notes": "..."}) overrides how the viewer files the run; without it the round is the `v<N>`
prefix of the run directory and the setup is whatever config values differ between the round's runs.

Every prompt any participant sees goes in <run dir>/prompts.json, written once at launch by `write_prompts`:

    {"schema": "drl.prompts/1", "source": "written by the trainer at launch",
     "prompts": [{"speaker": "bob", "role": "critique", "label": "...", "model": "...", "used": "...",
                  "sampling": "...", "text": "<|im_start|>user\\n... «question» ...", "after": "...", "notes": "..."}]}

`text` is the exact model input up to where the model starts writing (chat template and any prefill
included), rendered by calling the trainer's own prompt functions with `slot(...)` placeholders where
per-episode text goes, so it cannot drift from what the run used. `after` is text the code inserts later in
the same turn (a forced closing tag, a forced verdict). One entry per distinct use: a reward judge and an
evaluation yardstick are separate entries even when their text is the same.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SCHEMA = "drl.transcript/1"


def turn(speaker: str, text: str | None, role: str | None = None, *, thought=None, label=None, scores=None,
         trained=None, input=None, **meta) -> dict:
    t = {"speaker": speaker, "text": text}
    for k, v in (("role", role), ("thought", thought), ("label", label), ("scores", scores),
                 ("trained", trained), ("input", input)):
        if v is not None:
            t[k] = v
    if meta:
        t["meta"] = meta
    return t


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def slot(name: str) -> str:
    """Placeholder for per-episode text in a rendered prompt, e.g. slot("question")."""
    return f"«{name}»"


def prompt(speaker: str, text: str, role: str | None = None, *, label=None, model=None, used=None, sampling=None,
           after=None, notes=None) -> dict:
    p = {"speaker": speaker, "role": role, "text": text}
    for k, v in (("label", label), ("model", model), ("used", used), ("sampling", sampling), ("after", after),
                 ("notes", notes)):
        if v is not None:
            p[k] = v
    return p


def write_prompts(out_dir, prompts: list, source: str = "written by the trainer at launch"):
    """Write <out_dir>/prompts.json. Like TranscriptLog it never raises, so it cannot stop a run."""
    try:
        rec = {"schema": "drl.prompts/1", "source": source, "prompts": prompts}
        (Path(out_dir) / "prompts.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=_plain),
                                                     encoding="utf-8")
    except Exception as e:
        print(f"[transcripts] prompts not written: {e!r}", flush=True)


class TranscriptLog:
    """Append-only writer for <out_dir>/transcripts.jsonl.

    It is a pure side channel: it serializes only what the trainer already produced, makes its random choices
    with its own RNG (never the trainer's, which also drives data order and protocol draws), and swallows its
    own errors, so logging more, less or nothing cannot change a run."""

    def __init__(self, out_dir, seed: int = 0, round: str | None = None, setup: dict | None = None):
        out = Path(out_dir)
        self.rng = random.Random(f"transcripts:{seed}")
        self.f = open(out / "transcripts.jsonl", "a", encoding="utf-8")
        if round or setup:
            meta = {k: v for k, v in (("round", round), ("setup", setup)) if v}
            (out / "run.json").write_text(json.dumps(meta, indent=1, default=_plain), encoding="utf-8")

    def pick(self, n: int, k: int = 1) -> list[int]:
        """k distinct indices out of n to log, drawn from the log's own RNG."""
        return self.rng.sample(range(n), min(k, n))

    def write(self, turns: list, *, step=None, split: str = "train", task: dict | None = None,
              setup: dict | None = None, scores: dict | None = None, meta: dict | None = None):
        try:
            rec = {"schema": SCHEMA, "step": step, "split": split, "task": task or {}, "setup": setup or {},
                   "turns": [t for t in turns if t is not None], "scores": scores or {}, "meta": meta or {}}
            self.f.write(json.dumps(rec, default=_plain, ensure_ascii=False) + "\n")
            self.f.flush()
        except Exception as e:  # logging must never stop or alter a run
            print(f"[transcripts] record not logged: {e!r}", flush=True)
