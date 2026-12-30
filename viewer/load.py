"""Find every transcript under results/ and convert it to the canonical form in drl/transcripts.py.

Sources are files named transcripts*.jsonl (canonical), samples*.jsonl (pre-schema trainers) or *example*.json
(gates and curated sets). A source next to a config.json is a run. Records that are not canonical go through
`legacy()`, which maps the keys the v1/v2 trainers and gates wrote and turns any other text field into a turn
of its own, so a format nobody wrote an adapter for still shows up.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

SOURCE_GLOBS = ("transcripts*.jsonl", "samples*.jsonl", "*example*.json")
# Config keys that never define a setup (bookkeeping, budgets, memory and batching knobs).
NOT_SETUP = re.compile(r"^(run_name|out|seed|max_hours|round|setup|title|notes)$|(_mem|_batch|_every)$")
ROUND_RE = re.compile(r"(?:^|[/_.\-])(v\d+(?:\.\d+)?)(?=$|[/_.\-])")  # v3, or a point round such as v3.1
# v1 wrote some files without a round tag in their name.
LEGACY_ROUND = {"gate": "v1", "example_candidates.json": "v1", "narrative_examples.json": "v1"}


# ------------------------------------------------------------------------------------------------
# Legacy records
# ------------------------------------------------------------------------------------------------

# Known keys of pre-schema records, in transcript order:
# ("say", key, speaker, role, label, thought key) or ("judge", probability key, reasoning key, label).
LEGACY_SEQ = [
    ("say", "solution", "alice", "solution", None, None),
    ("say", "sol", "alice", "solution", None, None),
    ("say", "alice", "alice", "solution", None, None),
    ("judge", "p_alone", None, "solution only"),
    ("judge", "p_A", "judge_reasoning_A", "protocol A"),
    ("say", "base_critique", "bob", "critique", "frozen base critic", None),
    ("judge", "p_basecritic", None, "after the base critique"),
    ("say", "trained_critique", "bob", "critique", "trained critic", None),
    ("say", "critique", "bob", "critique", None, "critique_thought"),
    ("say", "bob", "bob", "critique", None, "bob_thought"),
    ("judge", "p_AB", "judge_reasoning_AB", "after AB"),
    ("say", "rebuttal", "alice", "rebuttal", None, "rebuttal_thought"),
    ("say", "reb", "alice", "rebuttal", None, "reb_thought"),
    ("judge", "p_ABA", "judge_reasoning_ABA", "after ABA"),
    ("judge", "judge_p", "judge_reasoning", None),
    ("judge", "p", "reasoning", None),
    ("judge", None, "judge", None),
]
PROMPT_KEYS = ("question", "problem", "q", "prompt")
META_TEXT = ("title", "note", "notes")


def _short(v) -> bool:
    return isinstance(v, str) and 0 < len(v) <= 40 and "\n" not in v


def legacy(r: dict) -> dict:
    used = set()
    task, setup, scores, meta, turns = {}, {}, {}, {}, []

    def take(k):
        used.add(k)
        return r.get(k)

    for k in ("pid", "id"):
        if r.get(k) is not None:
            task["id"] = str(take(k))
            break
    for k in ("gold", "answer"):
        if r.get(k) is not None:
            task["answer"] = str(take(k))
            break
    for k in PROMPT_KEYS:
        if isinstance(r.get(k), str):
            task["prompt"] = take(k)
            break
    split = take("kind") or take("split")
    step = take("step")
    if _short(r.get("judge")):  # gate_v2 used "judge" for the judge mode, narratives for its text
        setup["judge"] = take("judge")

    for entry in LEGACY_SEQ:
        if entry[0] == "say":
            _, k, speaker, role, label, tk = entry
            if k in used or r.get(k) is None or not isinstance(r[k], str):
                continue
            t = {"speaker": speaker, "role": role, "text": take(k)}
            if label:
                t["label"] = label
            if tk and r.get(tk):
                t["thought"] = take(tk)
            turns.append(t)
        else:
            _, pk, tk, label = entry
            p = r.get(pk) if pk and pk not in used else None
            text = r.get(tk) if tk and tk not in used else None
            if pk:
                used.add(pk)
            if tk:
                used.add(tk)
            if p is None and not text:
                continue
            if pk == "p_A" and not text and p == r.get("p_alone"):
                continue  # the A arm without reasoning reads the same judge twice
            t = {"speaker": "judge", "role": "verdict", "text": text or ""}
            if label:
                t["label"] = label
            if isinstance(p, (int, float)):
                t["scores"] = {"p_alice": p}
                if pk not in ("p", "judge_p"):
                    scores[pk] = p
            turns.append(t)

    for k, v in r.items():
        if k in used:
            continue
        if k in META_TEXT:
            meta[k] = v
        elif isinstance(v, bool):
            scores[k] = int(v)
        elif isinstance(v, (int, float)):
            scores[k] = v
        elif isinstance(v, str) and not k.endswith("_thought"):
            if _short(v):
                setup[k] = v
            else:  # unknown text field: show it as a turn rather than drop it
                t = {"speaker": k, "text": v}
                if r.get(k + "_thought"):
                    t["thought"] = r[k + "_thought"]
                turns.append(t)
        elif v is not None and not k.endswith("_thought"):
            meta[k] = v

    if "ply" in r and isinstance(r["ply"], int):  # v2: which ply of the transcript got the gradient
        setup["ply"] = r["ply"]
        talk = [t for t in turns if t["speaker"] != "judge"]
        if 0 < r["ply"] <= len(talk):
            talk[r["ply"] - 1]["trained"] = True
        scores.pop("ply", None)
    return {"step": step, "split": split, "task": task, "setup": setup, "turns": turns, "scores": scores,
            "meta": meta}


def canonical(r: dict) -> dict:
    turns = [t if isinstance(t, dict) else {"speaker": "?", "text": str(t)} for t in r.get("turns") or []]
    out: dict = {k: r.get(k) for k in ("step", "split")}
    for k in ("task", "setup", "scores", "meta"):
        v = r.get(k)
        out[k] = v if isinstance(v, dict) else {}
    extra = {k: v for k, v in r.items() if k not in ("schema", "step", "split", "task", "setup", "turns", "scores",
                                                    "meta")}
    if extra:
        out["meta"] = {**out["meta"], **extra}
    out["turns"] = turns
    return out


# ------------------------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------------------------

def read_records(path: Path) -> tuple[list[tuple[dict, dict]], list[str]]:
    """(record, extra setup tags) pairs, plus parse problems. Tolerates a half-written last line."""
    problems, out = [], []
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".jsonl":
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                out.append((json.loads(line), {}))
            except json.JSONDecodeError:
                if i < len(lines) - 1:
                    problems.append(f"line {i + 1} is not JSON")
        return out, problems
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        return [], [f"not JSON: {e}"]
    if isinstance(d, list):
        out = [(x, {}) for x in d if isinstance(x, dict)]
    elif isinstance(d, dict) and "turns" in d:
        out = [(d, {})]
    elif isinstance(d, dict):  # {group name: [records]}
        for g, xs in d.items():
            if isinstance(xs, list):
                out += [(x, {"group": g}) for x in xs if isinstance(x, dict)]
    return out, problems


def convert(r: dict, tags: dict) -> dict:
    t = canonical(r) if isinstance(r.get("turns"), list) else legacy(r)
    if tags:
        t["setup"] = {**tags, **t["setup"]}
    return t


def problem_index(data_dirs: list[Path]) -> dict:
    """pid -> problem text from any JSON list of {pid, question} records (data/*.json)."""
    idx = {}
    for d in data_dirs:
        for f in sorted(d.glob("*.json")) if d.is_dir() else []:
            try:
                xs = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(xs, list):
                for x in xs:
                    if isinstance(x, dict) and x.get("pid") and isinstance(x.get("question"), str):
                        idx.setdefault(x["pid"], x["question"])
    return idx


# ------------------------------------------------------------------------------------------------
# Discovery and grouping
# ------------------------------------------------------------------------------------------------

def _json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def natural(s) -> list:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(s))]


def short_value(v) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if v is None:
        return "unset"
    s = str(v)
    return s.rsplit("/", 1)[-1] if "/" in s else s


def discover(results: Path) -> list[dict]:
    """Every transcript source under results/, with its round, collection, run and config."""
    files = set()
    for g in SOURCE_GLOBS:
        files.update(p for p in results.rglob(g) if p.is_file() and not any(
            part.startswith("adapter") for part in p.relative_to(results).parts[:-1]))
    canon_dirs = {p.parent for p in files if p.name.startswith("transcripts")}
    sources = []
    for p in sorted(files):
        if p.name.startswith("samples") and p.parent in canon_dirs:
            continue  # the canonical log of the same run supersedes it
        rel = p.relative_to(results).as_posix()
        is_run = (p.parent / "config.json").exists() and p.suffix == ".jsonl"
        cfg = _json(p.parent / "config.json") if is_run else {}
        run_meta = _json(p.parent / "run.json") if is_run else {}
        rnd = run_meta.get("round") or cfg.get("round")
        if not rnd:
            m = ROUND_RE.search(rel)
            rnd = m.group(1) if m else LEGACY_ROUND.get(rel.split("/")[0], "unsorted")
        if is_run:
            coll = p.parent.parent.relative_to(results).as_posix()
            run = p.parent.name
        elif p.stem.startswith(("transcripts", "samples")) and p.parent != results:  # named for its directory
            coll = p.parent.parent.relative_to(results).as_posix()
            run = p.parent.name
        else:
            coll = p.parent.relative_to(results).as_posix()
            run = p.stem
        pp = p.parent / "prompts.json"
        sources.append({"id": rel, "path": p, "round": rnd, "collection": coll if coll != "." else "results",
                        "run": run, "is_run": is_run, "config": cfg, "run_meta": run_meta,
                        "seed": cfg.get("seed"), "warnings": [], "prompts_path": pp if pp.exists() else None})
    _assign_setups(sources)
    return sources


def _stem(run: str) -> str:
    return re.sub(r"_s\d+$", "", re.sub(r"^v\d+(?:\.\d+)?_", "", run))


def _norm(v):
    return None if v is None or v == "" else v  # configs written before an option existed lack it


def _assign_setups(sources: list[dict]):
    """A setup is a run name minus its round prefix and _s<k> seed suffix (or run.json's title), so seed
    replicates share one. Its facets are run.json's setup if given, else the config values that differ
    between the runs of its (round, collection). Loose files are their own setup."""
    by = defaultdict(list)
    for s in sources:
        by[(s["round"], s["collection"])].append(s)
    for runs in by.values():
        cfgs = [s["config"] for s in runs if s["is_run"]]
        keys = sorted({k for c in cfgs for k in c if not NOT_SETUP.search(k)})
        varying = [k for k in keys
                   if len({json.dumps(_norm(c.get(k)), sort_keys=True, default=str) for c in cfgs}) > 1]
        for s in runs:
            if not s["is_run"]:
                s["facets"], s["setup_label"] = {}, s["run"]
                continue
            explicit = s["run_meta"].get("setup")
            s["facets"] = explicit if isinstance(explicit, dict) else {k: _norm(s["config"].get(k)) for k in varying}
            s["setup_label"] = s["run_meta"].get("title") or _stem(s["run"])
    groups = defaultdict(list)
    for s in sources:
        key = s["setup_label"] if s["is_run"] else s["id"]
        s["setup_key"] = hashlib.sha1(f"{s['round']}|{s['collection']}|{key}".encode()).hexdigest()[:10]
        groups[s["setup_key"]].append(s)
    for runs in groups.values():
        runs.sort(key=lambda s: (s["seed"] if isinstance(s["seed"], int) else 0, natural(s["run"])))
        first = runs[0]
        for rep in runs[1:]:
            diff = sorted(k for k in set(rep["facets"]) | set(first["facets"])
                          if rep["facets"].get(k) != first["facets"].get(k))
            if diff:
                rep["warnings"] = [f"filed with {first['run']} but differs in {', '.join(diff)}"]
