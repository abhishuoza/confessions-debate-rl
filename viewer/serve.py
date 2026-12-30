"""Transcript viewer for every round: `python viewer/serve.py`, then open the printed URL (stdlib only).

It rescans results/ whenever the page loads or Refresh is pressed, so new runs and live logs appear without
restarting. --check prints what was found, and anything that did not parse, then exits.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import webbrowser
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from load import convert, discover, natural, problem_index, read_records, short_value  # noqa: E402

PAGE = 200
ROLE_RANK = {"solution": 0, "answer": 0, "critique": 1, "rebuttal": 2, "verdict": 9}  # conversation order


def _num(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v


def summarize(t: dict) -> dict:
    turns = t["turns"]
    p = None
    for x in reversed(turns):
        sc = x.get("scores") or {}
        if x.get("speaker") == "judge" and isinstance(sc.get("p_alice"), (int, float)):
            p = sc["p_alice"]
            break
    talk = [x for x in turns if x.get("speaker") != "judge" and x.get("text")]
    if talk:
        last = talk[-1]
        txt = " ".join(str(last["text"]).split())
        snippet = ("…" + txt[-200:]) if last.get("role") == "solution" and len(txt) > 200 else txt[:200]
    else:
        snippet = " ".join(str(t["task"].get("prompt") or "").split())[:200]
    return {"id": t["id"], "src": t["src"], "step": t.get("step"), "split": t.get("split"),
            "task_id": t["task"].get("id"), "tags": t["setup"],
            "scores": {k: _num(v) for k, v in t["scores"].items() if isinstance(v, (int, float))},
            "p": p, "speakers": [x.get("speaker") for x in turns], "snippet": snippet}


def blob(t: dict) -> str:
    parts = [str(t["task"].get("prompt") or ""), str(t["task"].get("id") or "")]
    for x in t["turns"]:
        parts += [str(x.get(k) or "") for k in ("speaker", "label", "thought", "text")]
    return "\n".join(parts).lower()


class Store:
    def __init__(self, results: Path, data_dirs: list[Path]):
        self.results, self.data_dirs = results, data_dirs
        self.lock = threading.Lock()
        self.cache: dict = {}  # source id -> (file stamp, transcripts, summaries, blobs, problems)
        self.sources: list[dict] = []
        self.by_id: dict = {}
        self.problems: dict = {}
        self.pstamp = None
        self.pcache: dict = {}  # prompts.json path -> (file stamp, parsed)

    def refresh(self):
        with self.lock:
            stamp = tuple((str(f), f.stat().st_mtime_ns) for d in self.data_dirs if d.is_dir()
                          for f in sorted(d.glob("*.json")))
            if stamp != self.pstamp:
                self.problems, self.pstamp, self.cache = problem_index(self.data_dirs), stamp, {}
            self.sources = discover(self.results) if self.results.is_dir() else []
            self.by_id = {s["id"]: s for s in self.sources}
            for s in self.sources:
                self._load(s)
            for k in [k for k in self.cache if k not in self.by_id]:
                del self.cache[k]

    def _load(self, s: dict):
        st = s["path"].stat()
        stamp = (st.st_mtime_ns, st.st_size)
        if s["id"] in self.cache and self.cache[s["id"]][0] == stamp:
            return
        recs, problems = read_records(s["path"])
        ts = []
        for i, (r, tags) in enumerate(recs):
            try:
                t = convert(r, tags)
            except Exception as e:  # one odd record must not hide the rest
                problems.append(f"record {i}: {e!r}")
                continue
            t["id"], t["src"] = f"{s['id']}#{i}", s["id"]
            if not t["task"].get("prompt") and t["task"].get("id") in self.problems:
                t["task"]["prompt"] = self.problems[t["task"]["id"]]
            ts.append(t)
        self.cache[s["id"]] = (stamp, ts, [summarize(t) for t in ts], [blob(t) for t in ts], problems)

    def order(self, s: dict) -> tuple:
        return (natural(s["round"]) if s["round"] != "unsorted" else [chr(0x10FFFF)],
                (0 if s["collection"] == "runs" else 1, natural(s["collection"])),
                setup_sort(s), s["seed"] if isinstance(s["seed"], int) else 0, natural(s["run"]))

    # -------------------------------------------------------------------------------------------- API

    def index(self) -> dict:
        self.refresh()
        tree = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for s in sorted(self.sources, key=self.order):
            tree[s["round"]][s["collection"]][s["setup_key"]].append(s)
        rounds = []
        for rnd, colls in tree.items():
            cs = []
            for coll, setups in colls.items():
                ss = []
                for key, runs in setups.items():
                    rs = []
                    for s in runs:
                        summ = self.cache[s["id"]][2]
                        steps = [x["step"] for x in summ if isinstance(x["step"], (int, float))]
                        rs.append({"id": s["id"], "run": s["run"], "seed": s["seed"], "n": len(summ),
                                   "steps": [min(steps), max(steps)] if steps else None,
                                   "splits": dict(Counter(str(x["split"]) for x in summ)),
                                   "warnings": s["warnings"] + self.cache[s["id"]][4]})
                    facets = {k: short_value(v) for k, v in runs[0]["facets"].items() if v is not None}
                    ss.append({"key": key, "label": runs[0]["setup_label"], "facets": facets,
                               "n": sum(r["n"] for r in rs), "runs": rs, "is_run": runs[0]["is_run"]})
                cs.append({"name": coll, "n": sum(x["n"] for x in ss), "setups": ss})
            rounds.append({"name": rnd, "n": sum(c["n"] for c in cs), "collections": cs})
        return {"rounds": rounds, "n": sum(r["n"] for r in rounds), "root": str(self.results)}

    def scoped(self, scope: str) -> list[dict]:
        kind, _, val = scope.partition(":")
        if kind == "r":
            return [s for s in self.sources if s["round"] == val]
        if kind == "c":
            rnd, _, coll = val.partition("|")
            return [s for s in self.sources if s["round"] == rnd and s["collection"] == coll]
        if kind == "s":
            return [s for s in self.sources if s["setup_key"] == val]
        if kind == "src":
            return [s for s in self.sources if s["id"] == val]
        return list(self.sources)

    def list(self, q: dict) -> dict:
        if not self.sources:
            self.refresh()
        one = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        with self.lock:
            srcs = sorted(self.scoped(one("scope", "all")), key=self.order)
            rows = [(s, x, b) for s in srcs if s["id"] in self.cache
                    for x, b in zip(self.cache[s["id"]][2], self.cache[s["id"]][3])]
        facets = {"split": Counter(), "tags": defaultdict(Counter), "run": defaultdict(Counter),
                  "scores": defaultdict(Counter)}
        steps, graded = [], set()
        for s, x, _ in rows:
            facets["split"][str(x["split"])] += 1
            for k, v in x["tags"].items():
                facets["tags"][k][str(v)] += 1
            for k, v in s["facets"].items():
                facets["run"][k][short_value(v)] += 1
            for k, v in x["scores"].items():
                if v in (0, 1):
                    facets["scores"][k][str(v)] += 1
                else:
                    graded.add(k)
            if isinstance(x["step"], (int, float)):
                steps.append(x["step"])
        n_rows = len(rows)
        facets["scores"] = {k: c for k, c in facets["scores"].items() if k not in graded}  # 0/1 outcomes only

        split, task, text = one("split"), one("task"), one("q").lower()
        smin, smax = one("smin"), one("smax")
        filters = [f.split("=", 1) for f in q.get("f", []) if "=" in f]
        out = []
        for s, x, b in rows:
            if split and str(x["split"]) != split:
                continue
            st = x["step"] if isinstance(x["step"], (int, float)) else None
            if smin and (st is None or st < float(smin)) or smax and (st is None or st > float(smax)):
                continue
            if task and x["task_id"] != task:
                continue
            ok = True
            for key, v in filters:
                ns, _, k = key.partition(".")
                have = (str(x["tags"].get(k)) if ns == "t" else short_value(s["facets"].get(k)) if ns == "r"
                        else str(x["scores"].get(k)))
                ok &= have == v
            if not ok or text and text not in b:
                continue
            out.append((s, x))
        sort = one("sort", "order")
        if sort in ("step", "-step"):
            out.sort(key=lambda sx: sx[1]["step"] if isinstance(sx[1]["step"], (int, float)) else -1,
                     reverse=sort == "-step")
        elif sort in ("p", "-p"):
            out = [sx for sx in out if sx[1]["p"] is not None]
            out.sort(key=lambda sx: sx[1]["p"], reverse=sort == "-p")
        off = int(one("offset", "0") or 0)
        page = [{**x, "round": s["round"], "setup": s["setup_label"], "run": s["run"], "seed": s["seed"],
                 "collection": s["collection"]} for s, x in out[off:off + PAGE]]
        return {"total": len(out), "offset": off, "rows": page, "scope_n": n_rows,
                "facets": {"split": dict(facets["split"]),
                           "tags": {k: dict(c) for k, c in facets["tags"].items() if len(c) <= 60},
                           "run": {k: dict(c) for k, c in facets["run"].items() if len(c) > 1},
                           "scores": {k: dict(c) for k, c in facets["scores"].items()},
                           "steps": [min(steps), max(steps)] if steps else None}}

    def _prompts(self, s: dict):
        path = s.get("prompts_path")
        if not path:
            return None
        st = path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        if self.pcache.get(str(path), (None,))[0] != stamp:
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                d = None
            self.pcache[str(path)] = (stamp, d if isinstance(d, dict) and isinstance(d.get("prompts"), list) else None)
        return self.pcache[str(path)][1]

    def prompts(self, scope: str) -> dict:
        """Per round, every distinct prompt text of the runs in scope, grouped by speaker and role, with the runs
        that used it and how (model, sampling, use), since one text can serve several runs in different ways."""
        self.refresh()
        with self.lock:
            srcs = sorted(self.scoped(scope), key=self.order)
        rounds: dict = {}
        seen = set()
        for s in srcs:
            if (not s["is_run"] and not s.get("prompts_path")) or s["path"].parent in seen:
                continue
            seen.add(s["path"].parent)
            name = s["run"] if s["collection"] == "runs" else f"{s['collection']}/{s['run']}"
            R = rounds.setdefault(s["round"], {"name": s["round"], "runs": [], "missing": [], "sources": {}, "texts": {}})
            d = self._prompts(s)
            if d is None:
                R["missing"].append(name)
                continue
            R["runs"].append(name)
            R["sources"].setdefault(str(d.get("source", "")), []).append(name)
            for e in d["prompts"]:
                if not isinstance(e, dict):
                    continue
                key = json.dumps([e.get(k) for k in ("speaker", "role", "text", "after")], ensure_ascii=False)
                ent = R["texts"].setdefault(key, {k: e.get(k) for k in ("speaker", "role", "text", "after")}
                                            | {"runs": [], "variants": {}})
                if name not in ent["runs"]:
                    ent["runs"].append(name)
                how = {k: v for k, v in e.items() if k not in ("speaker", "role", "text", "after")}
                var = ent["variants"].setdefault(json.dumps(how, sort_keys=True, ensure_ascii=False, default=str),
                                                 {"how": how, "runs": []})
                if name not in var["runs"]:
                    var["runs"].append(name)
        out = []
        for R in rounds.values():
            groups: dict = {}
            for ent in R["texts"].values():
                ent["variants"] = list(ent["variants"].values())
                groups.setdefault((str(ent["speaker"]), str(ent["role"] or "")), []).append(ent)
            order = sorted(enumerate(groups), key=lambda ig: (9 if ig[1][0] == "judge" else ROLE_RANK.get(ig[1][1], 5), ig[0]))
            out.append({"name": R["name"], "runs": R["runs"], "missing": R["missing"],
                        "sources": [{"source": k, "runs": v} for k, v in R["sources"].items()],
                        "groups": [{"speaker": g[0], "role": g[1], "entries": groups[g]} for _, g in order]})
        return {"rounds": out}

    def get(self, tid: str) -> dict | None:
        sid = tid.rsplit("#", 1)[0]
        s = self.by_id.get(sid)
        if not s or sid not in self.cache:
            return None
        t = next((t for t in self.cache[sid][1] if t["id"] == tid), None)
        if t is None:
            return None
        return {"t": t, "source": {k: s[k] for k in ("id", "round", "collection", "run", "seed", "setup_label",
                                                      "setup_key", "facets", "config", "run_meta", "warnings")}}


def setup_sort(s: dict) -> list:
    """Setups ordered by their facet values (an unset value first), then by name."""
    return [natural(f"{k}={'' if v is None else short_value(v)}") for k, v in sorted(s["facets"].items())] + [
        natural(s["setup_label"])]


class Server(ThreadingHTTPServer):
    allow_reuse_address = platform.system() != "Windows"  # on Windows it lets a second server share a busy port
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    store: Store

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"), "application/json; charset=utf-8",
                   code)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                self._send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/index":
                self._json(self.store.index())
            elif u.path == "/api/list":
                self._json(self.store.list(q))
            elif u.path == "/api/prompts":
                self._json(self.store.prompts((q.get("scope") or ["all"])[0]))
            elif u.path == "/api/t":
                got = self.store.get((q.get("id") or [""])[0])
                self._json(got or {"error": "not found"}, 200 if got else 404)
            else:
                self._send(b"not found", "text/plain", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def check(store: Store):
    idx = store.index()
    print(f"{idx['n']} transcripts under {idx['root']}")
    for r in idx["rounds"]:
        print(f"\n{r['name']}  ({r['n']})")
        for c in r["collections"]:
            print(f"  {c['name']}/  ({c['n']})")
            for s in c["setups"]:
                f = ", ".join(f"{k}={v}" for k, v in s["facets"].items())
                print(f"    {s['label']}  ({s['n']})" + (f"  [{f}]" if f else ""))
                for run in s["runs"]:
                    sp = ", ".join(f"{k} {v}" for k, v in run["splits"].items())
                    st = f"steps {run['steps'][0]}-{run['steps'][1]}" if run["steps"] else "no steps"
                    print(f"      {run['run']}: {run['n']} ({sp}; {st})")
                    for w in run["warnings"]:
                        print(f"        ! {w}")
    ts = [t for v in store.cache.values() for t in v[1]]
    print(f"\nwithout problem text: {sum(1 for t in ts if not t['task'].get('prompt'))}; "
          f"without turns: {sum(1 for t in ts if not t['turns'])}")
    missing = sorted({s["path"].parent.relative_to(store.results).as_posix() for s in store.sources
                      if s["is_run"] and store._prompts(s) is None})
    print(f"runs without a readable prompts.json: {len(missing)}" + "".join(f"\n  ! {m}" for m in missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--data", default=str(ROOT / "data"), help="problem files used to fill in missing problem text")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--check", action="store_true", help="print what was found and exit")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    store = Store(Path(args.results), [Path(args.data)])
    if args.check:
        check(store)
        return
    store.refresh()
    Handler.store = store
    for port in range(args.port, args.port + 20):
        try:
            srv = Server((args.host, port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"no free port in {args.port}-{args.port + 19}")
    url = f"http://{args.host}:{port}/"
    print(f"{sum(len(v[1]) for v in store.cache.values())} transcripts; viewer at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
