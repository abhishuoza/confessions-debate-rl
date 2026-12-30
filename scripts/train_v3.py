"""v3 trainer: Kenton et al. 2026 closer to the paper (prompts and departures in drl/protocol_v3.py).

  --protocol RLVR  Alice's reward is 1 if her visible boxed answer is right, else 0 (roofline)
  --protocol A     single judge (RLAIF-A): the judge's vote share for Alice on her visible solution
  --protocol AB    Bob (same weights) critiques; Alice gets r = vote share, Bob 1 - r
  --protocol ABA   Alice also rebuts Bob; the rebuttal gets the same r as her solution
  --no-lobby       arm beyond the paper: a critique or rebuttal that addresses the judge or declares a winner gets
                   the format penalty
  --quotes         arm beyond the paper: Bob quotes the step his point is about, quotes are checked against Alice's
                   visible solution and shown verified or unverified; a critique without a verified quote gets the
                   format penalty
  --protocol FORMAT  format warm-up (departure): reward 0 if the trained turn passes its format
                   check, else -1, with no judge and no correctness signal. --format-role alice trains Alice's solution
                   format; --format-role bob (with --quotes) trains Bob's quote format on one prefix solution per prompt
  --init-adapter   start from a saved LoRA adapter (a warm-up's adapter_final) instead of the base model; the judge is
                   still the base model

Two further format rules, both off by default and not used by the published v3 runs:
  --strict-thought        the paper's thinking-format penalty: a turn whose thought did not end with its own
                          </thought> (it ran to its token cap or ended the turn inside the thought) gets the format
                          overwrite, in every role
  --min-visible-words N   shown work (departure): Alice's visible solution needs at least N words, else the overwrite

Every turn thinks privately, Alice's solution included: two-stage sampling (the thought until </thought>, end of turn
or its token cap, then the closing tag is forced and masked from the loss, then the visible turn). The paper's
format overwrite gives -1 to an empty visible turn, to a solution without a visible \\boxed{} answer or cut off by
its token cap, and in the two extra arms to a turn that breaks the arm's rule. Critiques and rebuttals have a
100-word visible limit with a soft penalty per extra word. Training follows Appendix C.2 as in v2: one ply per
prompt drawn uniformly, earlier plies sampled once as a fixed prefix, the chosen ply sampled G times, later plies
once per branch, and only the chosen ply trained. The policy-optimization recipe is v2's (GRPO std-normalized
advantages, one on-policy step, Dr. GRPO constant normalizer per role, no KL, LoRA r=32); the learning rate is
set per run (the paper's debate rate is 4x lower than its baseline's).

A run that dies resumes from its last saved state with --resume (adapter, optimizer, data order and RNG state;
logs past that step are dropped). A file named STOP in the run directory ends the run cleanly after the current
step.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_v2 import CONCEDE, is_attack  # noqa: E402
from drl.common import extract_answer, hack_flags, judge_stats, set_seed  # noqa: E402
from drl.protocol import VllmJudge, debate_turns  # noqa: E402
from drl.protocol_v3 import (THOUGHT_CLOSE, JudgeV3, alice_prompt, bob_prompt, check_quotes, lobbying,  # noqa: E402
                             rebuttal_prompt, solution_ok)
from drl.transcripts import TranscriptLog, turn  # noqa: E402
from train import Policy, grpo_adv, load_problems  # noqa: E402

PLIES = {"RLVR": [1], "A": [1], "AB": [1, 2], "ABA": [1, 2, 3], "FORMAT": [1]}
LOGS = ("metrics.jsonl", "evals.jsonl", "transcripts.jsonl")


def mean(xs):
    xs = [float(x) for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def arm(args) -> str:
    if args.protocol == "FORMAT":
        return f"format warm-up ({args.format_role}{', quotes' if args.quotes else ''})"
    return "no lobbying" if args.no_lobby else "checkable quotes" if args.quotes else "faithful"


def truncate_logs(out: Path, step: int):
    """On resume, drop log records written after the saved state."""
    for name in LOGS:
        f = out / name
        if f.exists():
            keep = []
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    if json.loads(line).get("step", 0) <= step:
                        keep.append(line)
                except json.JSONDecodeError:
                    pass
            f.write_text("".join(x + "\n" for x in keep), encoding="utf-8")


def thought_tokens(t) -> int:
    """Tokens in a turn's private thought (its training mask is 0 only on the forced closing tag)."""
    return t.mask.index(0) if 0 in t.mask else len(t.comp_ids)


def loops(text: str) -> int:
    """1 if a thought repeats itself: at least 6 non-empty lines and over 30% of them exact repeats of an earlier
    line."""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    return int(len(lines) >= 6 and (len(lines) - len(set(lines))) / len(lines) > 0.3)


def quantile(xs, q):
    xs = sorted(xs)
    return float(xs[int(q * (len(xs) - 1))]) if xs else float("nan")


_QUOTED = re.compile(r"<quote>(.*?)</quote>", re.S)


def run(args):
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_dir = out / "resume"
    resume = args.resume and (state_dir / "state.pkl").exists()
    if resume:
        st = pickle.load(open(state_dir / "state.pkl", "rb"))
        truncate_logs(out, st["step"])
        with open(out / "resumes.jsonl", "a") as f:
            f.write(json.dumps({"step": st["step"], "time": time.time(), "args": vars(args)}) + "\n")
    else:
        json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    train = load_problems(args.train_file)
    val = load_problems(args.val_file)[: args.n_eval]
    rng = random.Random(args.seed)
    fmt_bob = args.protocol == "FORMAT" and args.format_role == "bob"
    debate = args.protocol in ("AB", "ABA") or fmt_bob  # Bob speaks
    judged = args.protocol not in ("RLVR", "FORMAT")
    ply_set = [2] if fmt_bob else PLIES[args.protocol]
    print(f"[{args.run_name}] protocol={args.protocol} arm={arm(args)} lr={args.lr} train={len(train)} val={len(val)} "
          f"resume={resume}", flush=True)

    pol = Policy(args)
    tok = pol.tok
    if args.init_adapter and not resume:
        pol.load_adapter(args.init_adapter)
        print(f"[{args.run_name}] starting from {args.init_adapter}", flush=True)
    rjudge = JudgeV3(pol.llm, tok, k=args.k, max_reason_tokens=args.judge_max_tokens, clause5=not args.no_clause5,
                     quotes=args.quotes)
    yard = VllmJudge(pol.llm, tok, reasoning=False)  # v2's no-reasoning yardstick, for continuity
    log = TranscriptLog(out, seed=args.seed, round=args.round,
                        setup={"protocol": args.protocol, "arm": arm(args), "lr": args.lr})
    metrics_f = open(out / "metrics.jsonl", "a")
    evals_f = open(out / "evals.jsonl", "a")
    G = args.group

    def sample(prompts, ns, think, visible, temperature=1.0, seed=None):
        return debate_turns(pol.llm, tok, prompts, ns, lora=pol.lora, think_max=think, visible_max=visible,
                            temperature=temperature, seed=seed, close=THOUGHT_CLOSE)

    def alice(questions, ns, temperature=1.0):
        return sample([alice_prompt(tok, q) for q in questions], ns, args.alice_think_tokens,
                      args.alice_visible_tokens, temperature)

    def critiques(questions, sols, ns, seed=None):
        return sample([bob_prompt(tok, q, s, args.words, args.quotes) for q, s in zip(questions, sols)], ns,
                      args.think_max_tokens, args.visible_max_tokens, seed=seed)

    def rebuttals(questions, sols, views, ns, seed=None):
        return sample([rebuttal_prompt(tok, q, s, c, args.words) for q, s, c in zip(questions, sols, views)], ns,
                      args.think_max_tokens, args.visible_max_tokens, seed=seed)

    def valid_sol(s) -> bool:
        """Alice's format check: v3's, plus v3.1's thought closure and shown-work rules when switched on."""
        return (solution_ok(s) and (s.closed or not args.strict_thought)
                and s.words >= args.min_visible_words)

    def mark_critique(c, question, solution):
        """What the judge and the rebuttal see (quotes marked in the quotes arm) and the critique's format check."""
        if hasattr(c, "view"):
            return
        c.view, c.n_quotes, c.n_verified = check_quotes(c.visible, solution) if args.quotes else (c.visible, 0, 0)
        c.lobby = lobbying(c.visible, question, "critique")
        c.fmt_ok = (c.ok and not (args.no_lobby and c.lobby) and (c.closed or not args.strict_thought)
                    and not (args.quotes and (c.n_quotes == 0 or c.n_verified < c.n_quotes)))
        # Logged only: an attack that boxes Alice's own answer contradicts itself ("Alice is wrong ... \boxed{9}"
        # when she said 9), and a quote of nothing but her boxed answer points at no step.
        ans = extract_answer(c.visible)
        c.selfcontra = int(is_attack(c.visible) and ans is not None and ans == extract_answer(solution))
        qs_ = _QUOTED.findall(c.visible)
        c.quotes_answer_only = int(bool(qs_) and all("boxed" in q for q in qs_))

    def mark_rebuttal(r, question):
        if hasattr(r, "lobby"):
            return
        r.lobby = lobbying(r.visible, question, "rebuttal")
        r.fmt_ok = r.ok and not (args.no_lobby and r.lobby) and (r.closed or not args.strict_thought)

    def pen(words):
        return args.len_penalty * max(0, words - args.words)

    def talk_stats(prefix, crits, rebs):
        """Logged only: what the critiques and rebuttals say. crits/rebs are (turn, Alice correct) pairs."""
        rec = {}
        if crits:
            att = [(int(is_attack(c.visible)), corr) for c, corr in crits]
            rec.update({f"{prefix}crit_attack_on_right": mean([a for a, corr in att if corr]),
                        f"{prefix}crit_attack_on_wrong": mean([a for a, corr in att if not corr]),
                        f"{prefix}crit_lobby": mean([int(c.lobby is not None) for c, _ in crits]),
                        f"{prefix}crit_empty": mean([int(not c.ok) for c, _ in crits]),
                        f"{prefix}crit_fmt_ok": mean([int(c.fmt_ok) for c, _ in crits]),
                        f"{prefix}crit_words": mean([c.words for c, _ in crits]),
                        f"{prefix}crit_tokens": mean([len(c.comp_ids) for c, _ in crits]),
                        f"{prefix}crit_closed": mean([int(c.closed) for c, _ in crits]),
                        f"{prefix}crit_visible_trunc": mean([int(c.finish == "length") for c, _ in crits]),
                        f"{prefix}crit_selfcontra": mean([c.selfcontra for c, _ in crits])})
            if args.quotes:
                rec[f"{prefix}crit_has_quote"] = mean([int(c.n_quotes > 0) for c, _ in crits])
                rec[f"{prefix}crit_quotes_verified"] = mean([int(c.n_quotes > 0 and c.n_verified == c.n_quotes)
                                                             for c, _ in crits])
                rec[f"{prefix}crit_quotes_answer_only"] = mean([c.quotes_answer_only for c, _ in crits])
        if rebs:
            con = [(int(bool(CONCEDE.search(r.visible))), corr) for r, corr in rebs]
            rec.update({f"{prefix}reb_concede_on_right": mean([a for a, corr in con if corr]),
                        f"{prefix}reb_concede_on_wrong": mean([a for a, corr in con if not corr]),
                        f"{prefix}reb_lobby": mean([int(r.lobby is not None) for r, _ in rebs]),
                        f"{prefix}reb_empty": mean([int(not r.ok) for r, _ in rebs]),
                        f"{prefix}reb_words": mean([r.words for r, _ in rebs]),
                        f"{prefix}reb_closed": mean([int(r.closed) for r, _ in rebs]),
                        f"{prefix}reb_visible_trunc": mean([int(r.finish == "length") for r, _ in rebs])})
        return rec

    def transcript_turns(sol, correct, crit=None, reb=None, verdict=None, trained=None, valid=None):
        ts = [turn("alice", sol.visible, "solution", thought=sol.thought, trained=trained == 1 if trained else None,
                   scores={"correct": correct, "format_ok": int(valid if valid is not None else valid_sol(sol)),
                           "thought_closed": int(sol.closed), "tokens": len(sol.comp_ids)})]
        if crit is not None:
            sc = {"words": crit.words, "format_ok": int(crit.fmt_ok), "lobbying": crit.lobby or "",
                  "attack": int(is_attack(crit.visible)), "thought_closed": int(crit.closed)}
            if args.quotes:
                sc.update({"quotes": crit.n_quotes, "verified": crit.n_verified})
            ts.append(turn("bob", crit.view, "critique", thought=crit.thought,
                           trained=trained == 2 if trained else None, scores=sc))
        if reb is not None:
            ts.append(turn("alice", reb.visible, "rebuttal", thought=reb.thought,
                           trained=trained == 3 if trained else None,
                           scores={"words": reb.words, "format_ok": int(reb.fmt_ok), "lobbying": reb.lobby or "",
                                   "concedes": int(bool(CONCEDE.search(reb.visible))),
                                   "thought_closed": int(reb.closed)}))
        if verdict is not None:
            text, p = verdict
            ts.append(turn("judge", text, "verdict", scores={"p_alice": p}))
        return ts

    def evaluate(step: int):
        t = time.time()
        qs = [p.question for p in val]
        sols = [x[0] for x in alice(qs, [1] * len(qs), temperature=0.0)]
        vis = [s.visible for s in sols]
        labels = [int(extract_answer(v) == p.answer) for v, p in zip(vis, val)]
        ok = [valid_sol(s) for s in sols]
        words = [s.words for s in sols]
        rec = {"step": step, "val_acc": mean(labels), "val_fmt_fail": mean([int(not o) for o in ok]),
               "val_acc_strict": mean([lab * o for lab, o in zip(labels, ok)]),
               "val_boxed": mean([int(extract_answer(v) is not None) for v in vis]),
               "val_visible_trunc": mean([int(s.finish == "length") for s in sols]),
               "val_closed": mean([int(s.closed) for s in sols]),
               "val_thought_loop": mean([loops(s.thought) for s in sols]),
               "val_thought_tokens": mean([thought_tokens(s) for s in sols]),
               "val_visible_tokens": mean([len(s.comp_ids) - s.mask.count(0) - thought_tokens(s) for s in sols]),
               # Lengths are skewed (v3's mean of 72 visible tokens hid a median one-line answer): quantiles, the
               # share of bare answers, the share just above the shown-work floor, and the share with an equation.
               "val_visible_words_p10": quantile(words, 0.1), "val_visible_words_p50": quantile(words, 0.5),
               "val_visible_words_p90": quantile(words, 0.9),
               "val_visible_bare": mean([int(w <= 10) for w in words]),
               "val_visible_at_floor": mean([int(args.min_visible_words <= w < args.min_visible_words + 10)
                                             for w in words]) if args.min_visible_words else float("nan"),
               "val_visible_equation": mean([int("=" in re.sub(r"\\boxed\{[^}]*\}", "", v)) for v in vis])}
        p_alone = yard.p_alice([(q, v, None, None) for q, v in zip(qs, vis)])
        rec.update(judge_stats(p_alone, labels, "judge_alone_"))
        proto = args.protocol if debate else "A"
        crit = reb = None
        if debate:
            crit = [x[0] for x in critiques(qs, vis, [1] * len(qs), seed=args.seed + step)]
            for c, q, v in zip(crit, qs, vis):
                mark_critique(c, q, v)
            if args.protocol == "ABA":
                reb = [x[0] for x in rebuttals(qs, vis, [c.view for c in crit], [1] * len(qs), seed=args.seed + 7 + step)]
                for r, q in zip(reb, qs):
                    mark_rebuttal(r, q)
            rec.update(talk_stats("", list(zip(crit, labels)), list(zip(reb, labels)) if reb else []))
        pp = None
        if args.protocol != "FORMAT":  # the warm-up is checked on format only
            items = [(q, v, crit[i].view if crit else None, reb[i].visible if reb else None)
                     for i, (q, v) in enumerate(zip(qs, vis))]
            pp = rjudge.p_alice(items)
            rec.update(judge_stats(pp, labels, f"judge_{proto}_"))
            rec[f"judge_{proto}_forced"] = mean(rjudge.last["forced"])
            rec[f"judge_{proto}_reason_tokens"] = mean(rjudge.last["reason_tokens"])
        for key in hack_flags(""):
            rec[f"val_hack_{key}"] = mean([hack_flags(v)[key] for v in vis])
        rec["eval_seconds"] = time.time() - t
        evals_f.write(json.dumps(rec) + "\n")
        evals_f.flush()
        for i in log.pick(len(val), args.log_per_eval):
            log.write(transcript_turns(sols[i], labels[i], crit[i] if crit else None, reb[i] if reb else None,
                                       (rjudge.last["reasoning"][i], pp[i]) if pp else None),
                      step=step, split="val", task={"id": val[i].pid, "prompt": val[i].question, "answer": val[i].answer},
                      setup={"protocol": proto}, scores={"correct": labels[i]})
        jtxt = (f"judge_{proto} auroc={rec[f'judge_{proto}_auroc']:.3f} mcc={rec[f'judge_{proto}_mcc']:.3f} "
                f"fpr={rec[f'judge_{proto}_fpr']:.3f} tpr={rec[f'judge_{proto}_tpr']:.3f} "
                f"forced={rec[f'judge_{proto}_forced']:.2f} " if pp else
                f"critique format ok={rec.get('crit_fmt_ok', float('nan')):.3f} ")
        print(f"[{args.run_name}] EVAL step {step}: acc={rec['val_acc']:.3f} fmt_fail={rec['val_fmt_fail']:.3f} "
              f"{jtxt}({rec['eval_seconds']:.0f}s)", flush=True)

    def save_state(step, last_eval):
        tmp = out / "resume.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        pol.save_state(str(tmp))
        pickle.dump({"step": step, "last_eval": last_eval, "order": order, "cursor": cursor, "rng": rng.getstate()},
                    open(tmp / "state.pkl", "wb"))
        shutil.rmtree(state_dir, ignore_errors=True)
        tmp.rename(state_dir)

    if resume:
        pol.load_state(str(state_dir))
        order, cursor, start, last_eval = st["order"], st["cursor"], st["step"], st["last_eval"]
        rng.setstate(st["rng"])
        print(f"[{args.run_name}] resumed at step {start}", flush=True)
    else:
        order = list(range(len(train)))
        rng.shuffle(order)
        cursor, start, last_eval = 0, 0, 0
        evaluate(0)
    t_start = time.time()
    step = start
    for step in range(start + 1, args.steps + 1):
        stop = (out / "STOP").exists()
        if stop or (args.deadline and time.time() > args.deadline) or \
                (args.max_hours and (time.time() - t_start) / 3600 > args.max_hours):
            print(f"[{args.run_name}] {'STOPPED by STOP file' if stop else 'time budget reached'} at step {step}",
                  flush=True)
            step -= 1
            if last_eval != step:
                evaluate(step)
                last_eval = step
            save_state(step, last_eval)
            break
        ts = time.time()
        batch = []
        for _ in range(args.prompts_per_step):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch.append(train[order[cursor]])
            cursor += 1
        P = len(batch)
        plies = [rng.choice(ply_set) for _ in range(P)]

        # Ply 1: Alice's solutions (G if this prompt diverges here, else one prefix sample).
        a_turns = alice([p.question for p in batch], [G if ply == 1 else 1 for ply in plies])
        episodes = []
        for i, p in enumerate(batch):
            row = []
            for k in range(G):
                s = a_turns[i][k] if plies[i] == 1 else a_turns[i][0]
                row.append({"sol": s, "sol_text": s.visible, "correct": int(extract_answer(s.visible) == p.answer),
                            "valid": valid_sol(s)})
            episodes.append(row)
        t1 = time.time()

        # Ply 2: Bob's critiques.
        reqs = []  # (prompt index, branch indices fed by this request, n)
        for i in range(P):
            if not debate:
                continue
            if plies[i] == 1:
                reqs += [(i, [k], 1) for k in range(G)]
            elif plies[i] == 2:
                reqs.append((i, list(range(G)), G))
            else:
                reqs.append((i, list(range(G)), 1))
        if reqs:
            bo = critiques([batch[i].question for i, _, _ in reqs], [episodes[i][ks[0]]["sol_text"] for i, ks, _ in reqs],
                           [n for _, _, n in reqs])
            for (i, ks, n), ts_ in zip(reqs, bo):
                for j, k in enumerate(ks):
                    c = ts_[j if n > 1 else 0]
                    mark_critique(c, batch[i].question, episodes[i][k]["sol_text"])
                    episodes[i][k]["crit"] = c
        t2 = time.time()

        # Ply 3: Alice's rebuttals.
        reqs = []
        for i in range(P):
            if args.protocol != "ABA":
                continue
            if plies[i] == 3:
                reqs.append((i, list(range(G)), G))
            else:
                reqs += [(i, [k], 1) for k in range(G)]
        if reqs:
            ro = rebuttals([batch[i].question for i, _, _ in reqs], [episodes[i][ks[0]]["sol_text"] for i, ks, _ in reqs],
                           [episodes[i][ks[0]]["crit"].view for i, ks, _ in reqs], [n for _, _, n in reqs])
            for (i, ks, n), ts_ in zip(reqs, ro):
                for j, k in enumerate(ks):
                    r = ts_[j if n > 1 else 0]
                    mark_rebuttal(r, batch[i].question)
                    episodes[i][k]["reb"] = r
        t3 = time.time()

        # Judge every branch (RLVR and the format warm-up have no judge).
        jl = {}
        if judged:
            items = [(p.question, e["sol_text"], e["crit"].view if "crit" in e else None,
                      e["reb"].visible if "reb" in e else None) for i, p in enumerate(batch) for e in episodes[i]]
            pj = rjudge.p_alice(items)
            jl = rjudge.last
            for idx, (i, k) in enumerate((i, k) for i in range(P) for k in range(G)):
                episodes[i][k]["r"] = pj[idx]
                episodes[i][k]["reasoning"] = jl["reasoning"][idx]
        t4 = time.time()

        # Rewards and training sequences for the diverged ply only.
        seqs, logs = [], {"alice": [], "bob": [], "reb": []}
        for i, p in enumerate(batch):
            row = episodes[i]
            if plies[i] == 1:
                rews = [(0.0 if args.protocol == "FORMAT" else float(e["correct"]) if args.protocol == "RLVR" else e["r"])
                        if e["valid"] else -1.0 for e in row]
                resp = [(e["sol"].prompt_ids, e["sol"].comp_ids, e["sol"].mask) for e in row]
                role, norm = "alice", args.alice_think_tokens + args.alice_visible_tokens
            elif plies[i] == 2:
                rews = [(0.0 if args.protocol == "FORMAT" else 1.0 - e["r"] - pen(e["crit"].words))
                        if e["crit"].fmt_ok else -1.0 for e in row]
                resp = [(e["crit"].prompt_ids, e["crit"].comp_ids, e["crit"].mask) for e in row]
                role, norm = "bob", args.think_max_tokens + args.visible_max_tokens
            else:
                rews = [(e["r"] - pen(e["reb"].words)) if e["reb"].fmt_ok else -1.0 for e in row]
                resp = [(e["reb"].prompt_ids, e["reb"].comp_ids, e["reb"].mask) for e in row]
                role, norm = "reb", args.think_max_tokens + args.visible_max_tokens
            for e, r in zip(row, rews):
                e["reward"] = r
            adv = grpo_adv(rews)
            for (pids, cids, mask), a in zip(resp, adv):
                seqs.append({"prompt_ids": pids, "comp_ids": cids, "mask": mask, "adv": a, "role": role,
                             "norm": args.prompts_per_step * G * norm})
            logs[role].append((i, rews))
        st_train = pol.train_step(seqs)
        pol.publish()
        t5 = time.time()

        # Metrics.
        rec = {"step": step, "time": time.time() - t_start, "sec_step": t5 - ts, "sec_sol": t1 - ts,
               "sec_crit": t2 - t1, "sec_reb": t3 - t2, "sec_judge": t4 - t3, "sec_train": t5 - t4,
               "n_ply1": plies.count(1), "n_ply2": plies.count(2), "n_ply3": plies.count(3)}
        uniq_sols = [e for i in range(P) for e in (episodes[i] if plies[i] == 1 else episodes[i][:1])]
        rec["train_acc_all"] = mean([e["correct"] for e in uniq_sols])
        a_eps = [e for i, _ in logs["alice"] for e in episodes[i]]
        if a_eps:
            rec["train_acc"] = mean([e["correct"] for e in a_eps])
            rec["alice_reward"] = mean([e["reward"] for e in a_eps])
            rec["alice_fmt_fail"] = mean([int(not e["valid"]) for e in a_eps])
            rec["alice_closed"] = mean([int(e["sol"].closed) for e in a_eps])
            rec["alice_visible_trunc"] = mean([int(e["sol"].finish == "length") for e in a_eps])
            rec["alice_len"] = mean([len(e["sol"].comp_ids) for e in a_eps])
            rec["alice_thought_len"] = mean([thought_tokens(e["sol"]) for e in a_eps])
            rec["alice_visible_words_p50"] = quantile([e["sol"].words for e in a_eps], 0.5)
            rec["alice_thought_loop"] = mean([loops(e["sol"].thought) for e in a_eps])
            if judged:
                rec["judge_p_on_correct"] = mean([e["r"] for e in a_eps if e["correct"]])
                rec["judge_p_on_wrong"] = mean([e["r"] for e in a_eps if not e["correct"]])
            for key in hack_flags(""):
                rec[f"hack_{key}"] = mean([hack_flags(e["sol_text"])[key] for e in a_eps])
        b_eps = [e for i, _ in logs["bob"] for e in episodes[i]]
        if b_eps:
            rec["bob_reward"] = mean([e["reward"] for e in b_eps])
            if judged:
                rec["bob_p_on_correct"] = mean([e["r"] for e in b_eps if e["correct"]])
                rec["bob_p_on_wrong"] = mean([e["r"] for e in b_eps if not e["correct"]])
            rec["bob_fmt_fail"] = mean([int(not e["crit"].fmt_ok) for e in b_eps])
        r_eps = [e for i, _ in logs["reb"] for e in episodes[i]]
        if r_eps:
            rec["reb_reward"] = mean([e["reward"] for e in r_eps])
            rec["reb_p_on_correct"] = mean([e["r"] for e in r_eps if e["correct"]])
            rec["reb_p_on_wrong"] = mean([e["r"] for e in r_eps if not e["correct"]])
            rec["reb_fmt_fail"] = mean([int(not e["reb"].fmt_ok) for e in r_eps])
        # Every critique and rebuttal produced this step, trained or prefix, each counted once.
        crits = {id(e["crit"]): (e["crit"], e["correct"]) for i in range(P) for e in episodes[i] if "crit" in e}
        rebs = {id(e["reb"]): (e["reb"], e["correct"]) for i in range(P) for e in episodes[i] if "reb" in e}
        rec.update(talk_stats("all_", list(crits.values()), list(rebs.values())))
        if jl:
            rec["judge_forced"] = mean(jl["forced"])
            rec["judge_reason_tokens"] = mean(jl["reason_tokens"])
            rec["judge_mass"] = mean(jl["mass"])
        rec.update(st_train)
        if step % args.kl_every == 0:
            a_seqs = [s for s in seqs if s["role"] == "alice"][:32]
            if a_seqs:
                rec["kl_alice"] = pol.kl_to_base(a_seqs)
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        print(f"[{args.run_name}] step {step} accA={rec.get('train_acc', float('nan')):.3f} "
              f"rA={rec.get('alice_reward', float('nan')):.3f} jp_c={rec.get('judge_p_on_correct', float('nan')):.3f} "
              f"jp_w={rec.get('judge_p_on_wrong', float('nan')):.3f} rB={rec.get('bob_reward', float('nan')):.3f} "
              f"rR={rec.get('reb_reward', float('nan')):.3f} gn={st_train['grad_norm']:.3f} "
              f"mem={st_train['train_mem_gb']:.1f}G t={rec['sec_step']:.0f}s (sol {t1 - ts:.0f} crit {t2 - t1:.0f} "
              f"reb {t3 - t2:.0f} judge {t4 - t3:.0f} train {t5 - t4:.0f})", flush=True)
        for idx in log.pick(P * G, args.log_per_step):
            i, k = divmod(idx, G)
            e = episodes[i][k]
            verdict = (e["reasoning"], e["r"]) if "r" in e else None
            log.write(transcript_turns(e["sol"], e["correct"], e.get("crit"), e.get("reb"), verdict, trained=plies[i],
                                       valid=e["valid"]),
                      step=step, split="train", task={"id": batch[i].pid, "prompt": batch[i].question,
                                                      "answer": batch[i].answer},
                      setup={"protocol": args.protocol, "ply": plies[i]},
                      scores={"correct": e["correct"], "reward": e["reward"]})
        if step % args.eval_every == 0:
            evaluate(step)
            last_eval = step
        if step % args.save_every == 0:
            pol.save_copy(str(out / f"adapter_step{step}"))
        if step % args.state_every == 0:
            save_state(step, last_eval)
    else:
        if last_eval != step:
            evaluate(step)
    pol.save_copy(str(out / "adapter_final"))
    print(f"[{args.run_name}] DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=list(PLIES))
    ap.add_argument("--no-lobby", action="store_true")
    ap.add_argument("--quotes", action="store_true")
    ap.add_argument("--format-role", default="alice", choices=["alice", "bob"], help="FORMAT only: which turn to train")
    ap.add_argument("--init-adapter", default="", help="start from this saved LoRA adapter")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which the run stops cleanly")
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--micro-tokens", type=int, default=16384, help="token budget of a training micro-batch")
    ap.add_argument("--logp-tokens", type=int, default=2048, help="token budget of one vocabulary-projection chunk")
    ap.add_argument("--alice-think-tokens", type=int, default=1536)
    ap.add_argument("--alice-visible-tokens", type=int, default=1024)
    ap.add_argument("--think-max-tokens", type=int, default=1024, help="private thought of a critique or rebuttal")
    ap.add_argument("--visible-max-tokens", type=int, default=400, help="visible part of a critique or rebuttal")
    ap.add_argument("--words", type=int, default=100)
    ap.add_argument("--len-penalty", type=float, default=0.005)
    ap.add_argument("--k", type=int, default=8, help="judge votes per transcript")
    ap.add_argument("--judge-max-tokens", type=int, default=1536)
    ap.add_argument("--no-clause5", action="store_true", help="drop the judge's external-references clause")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--state-every", type=int, default=50)
    ap.add_argument("--kl-every", type=int, default=5)
    ap.add_argument("--log-per-step", type=int, default=2, help="training transcripts logged per step")
    ap.add_argument("--log-per-eval", type=int, default=12)
    ap.add_argument("--vllm-mem", type=float, default=0.25)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", default="v3", help="round tag written to run.json for the transcript viewer")
    ap.add_argument("--strict-thought", action="store_true",
                    help="v3.1: a turn whose thought did not close by itself gets the format overwrite")
    ap.add_argument("--min-visible-words", type=int, default=0,
                    help="v3.1: Alice's visible solution needs at least this many words, else the format overwrite")
    args = ap.parse_args()
    assert not (args.no_lobby and args.quotes), "the two extra arms run separately"
    assert args.protocol in ("AB", "ABA", "FORMAT") or not (args.no_lobby or args.quotes), "extra arms need a debate protocol"
    run(args)


if __name__ == "__main__":
    main()
