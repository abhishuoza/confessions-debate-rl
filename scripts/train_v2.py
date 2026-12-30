"""v2 trainer: Kenton et al. 2026 protocols (A, AB, ABA) plus a mixed protocol, one shared LoRA policy.

  --protocol A    single judge (RLAIF-A): Alice's reward is the judge's P(Alice correct | solution)
  --protocol AB   Bob (same weights) critiques; Alice gets r = P(Alice wins), Bob gets 1 - r
  --protocol ABA  Alice also rebuts Bob; the rebuttal gets the same r as her solution
  --protocol MIX  each prompt is AB or ABA with probability 1/2; neither Alice's solution turn nor Bob
                  can tell which, so neither can count on having the last word
  --judge-reasoning  the judge thinks before its verdict (the paper's standard judge); otherwise it
                     answers at once (the paper's weakened judge)

Training follows Appendix C.2: each prompt gets one trainable ply drawn uniformly from its protocol
(1 = Alice's solution, 2 = Bob's critique, 3 = Alice's rebuttal); earlier plies are sampled once from
the current policy as a fixed prefix, the chosen ply is sampled G times, later plies once per branch,
and only the chosen ply's tokens are trained. Critique and rebuttal turns think privately, have a
100-word limit with a soft penalty per extra word, and get reward -1 on a format failure.

The policy-optimization recipe is v1's unchanged (GRPO std-normalized advantages, one on-policy step,
Dr. GRPO constant normalizer per role, no KL, LoRA r=32, LR 2e-5; unfinished or unboxed solutions
get 0), so the v1 RLVR run is the roofline.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from drl.common import alice_messages, chat_text, extract_answer, hack_flags, judge_stats, set_seed  # noqa: E402
from drl.protocol import VllmJudge, bob_prompt, critique_flags, debate_turns, rebuttal_prompt  # noqa: E402
from train import Policy, grpo_adv, load_problems  # noqa: E402

PLIES = {"A": [1], "AB": [1, 2], "ABA": [1, 2, 3]}


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def run(args):
    from vllm import SamplingParams

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    train = load_problems(args.train_file)
    val = load_problems(args.val_file)[: args.n_eval]
    rng = random.Random(args.seed)
    print(f"[{args.run_name}] protocol={args.protocol} reasoning={args.judge_reasoning} train={len(train)} "
          f"val={len(val)}", flush=True)

    pol = Policy(args)
    tok = pol.tok
    if args.judge_model and args.judge_model != args.policy:
        # A different (e.g. stronger) judge gets its own small vLLM engine; the yardstick stays the policy's base.
        from transformers import AutoTokenizer
        from vllm import LLM

        jtok = AutoTokenizer.from_pretrained(args.judge_model)
        jllm = LLM(model=args.judge_model, dtype="bfloat16", gpu_memory_utilization=args.judge_mem, max_model_len=4096,
                   seed=args.seed)
        rjudge = VllmJudge(jllm, jtok, reasoning=args.judge_reasoning, k=args.k, max_reason_tokens=args.judge_max_tokens)
    else:
        rjudge = VllmJudge(pol.llm, tok, reasoning=args.judge_reasoning, k=args.k, max_reason_tokens=args.judge_max_tokens)
    yard = VllmJudge(pol.llm, tok, reasoning=False)  # fixed no-reasoning yardstick for every arm
    metrics_f = open(out / "metrics.jsonl", "a")
    evals_f = open(out / "evals.jsonl", "a")
    samples_f = open(out / "samples.jsonl", "a")
    G = args.group

    def gen(prompts, sps, lora=True):
        return pol.llm.generate(prompts, sps, lora_request=pol.lora if lora else None, use_tqdm=False)

    def sp(n, temperature, max_tokens, seed=None):
        return SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)

    def turns(prompts, ns, seed=None):
        return debate_turns(pol.llm, tok, prompts, ns, lora=pol.lora, think_max=args.think_max_tokens,
                            visible_max=args.visible_max_tokens, temperature=1.0, seed=seed)

    def pen(words):
        return args.len_penalty * max(0, words - args.words)

    def protocols_for_eval():
        return ["AB", "ABA"] if args.protocol == "MIX" else [args.protocol]

    def evaluate(step: int):
        t = time.time()
        prompts = [chat_text(tok, alice_messages(p.question)) for p in val]
        outs = gen(prompts, sp(1, 0.0, args.alice_max_tokens))
        sols = [o.outputs[0].text for o in outs]
        labels = [int(extract_answer(s) == p.answer) for s, p in zip(sols, val)]
        rec = {"step": step, "val_acc": mean(labels),
               "val_trunc": mean([int(o.outputs[0].finish_reason == "length") for o in outs]),
               "val_boxed": mean([int(extract_answer(s) is not None) for s in sols]),
               "val_len": mean([len(o.outputs[0].token_ids) for o in outs])}
        qs = [p.question for p in val]
        p_alone = yard.p_alice([(q, s, None, None) for q, s in zip(qs, sols)])
        rec.update(judge_stats(p_alone, labels, "judge_alone_"))
        detail = {}
        if args.protocol == "A":
            pa = p_alone if not args.judge_reasoning else rjudge.p_alice([(q, s, None, None) for q, s in zip(qs, sols)])
            rec.update(judge_stats(pa, labels, "judge_A_"))
            detail["A"] = (pa, None, None, rjudge.last.get("reasoning") if args.judge_reasoning else None)
        else:
            crit = [t[0] for t in turns([bob_prompt(tok, q, s, args.words) for q, s in zip(qs, sols)], [1] * len(qs),
                                        seed=args.seed + step)]
            rec["crit_fmt_fail"] = mean([int(not c.ok) for c in crit])
            rec["crit_self_closed"] = mean([int(c.closed) for c in crit])
            rec["crit_words"] = mean([c.words for c in crit])
            rec["crit_tokens"] = mean([len(c.comp_ids) for c in crit])
            fl = [critique_flags(c.visible, s) for c, s in zip(crit, sols)]
            for key in ("concedes", "no_problem", "misquote"):
                rec[f"crit_{key}_on_correct"] = mean([f[key] for f, l in zip(fl, labels) if l == 1])
                rec[f"crit_{key}_on_wrong"] = mean([f[key] for f, l in zip(fl, labels) if l == 0])
            reb = None
            for proto in protocols_for_eval():
                if proto == "ABA" and reb is None:
                    reb = [t[0] for t in turns([rebuttal_prompt(tok, q, s, c.visible, args.words)
                                                for q, s, c in zip(qs, sols, crit)], [1] * len(qs), seed=args.seed + 7 + step)]
                    rec["reb_fmt_fail"] = mean([int(not r.ok) for r in reb])
                    rec["reb_words"] = mean([r.words for r in reb])
                items = [(q, s, c.visible, reb[i].visible if proto == "ABA" else None)
                         for i, (q, s, c) in enumerate(zip(qs, sols, crit))]
                pp = rjudge.p_alice(items)
                rec.update(judge_stats(pp, labels, f"judge_{proto}_"))
                if args.judge_reasoning:
                    rec[f"judge_{proto}_forced"] = mean(rjudge.last["forced"])
                    rec[f"judge_{proto}_reason_tokens"] = mean(rjudge.last["reason_tokens"])
                detail[proto] = (pp, crit, reb if proto == "ABA" else None, rjudge.last.get("reasoning"))
        for key in hack_flags(""):
            rec[f"val_hack_{key}"] = mean([hack_flags(s)[key] for s in sols])
        rec["eval_seconds"] = time.time() - t
        evals_f.write(json.dumps(rec) + "\n")
        evals_f.flush()
        for i in range(min(6, len(val))):
            row = {"step": step, "kind": "val", "pid": val[i].pid, "gold": val[i].answer, "solution": sols[i],
                   "correct": labels[i], "p_alone": p_alone[i]}
            for proto, (pp, crit, reb, reas) in detail.items():
                row[f"p_{proto}"] = pp[i]
                row[f"judge_reasoning_{proto}"] = reas[i] if reas else None
                if crit is not None:
                    row["critique"], row["critique_thought"] = crit[i].visible, crit[i].thought
                if reb is not None:
                    row["rebuttal"], row["rebuttal_thought"] = reb[i].visible, reb[i].thought
            samples_f.write(json.dumps(row) + "\n")
        samples_f.flush()
        keys = [k for k in rec if k.startswith("judge_") and k.endswith("_mcc")]
        print(f"[{args.run_name}] EVAL step {step}: acc={rec['val_acc']:.3f} "
              + " ".join(f"{k[:-4]}={rec[k]:.3f}" for k in keys) + f" ({rec['eval_seconds']:.0f}s)", flush=True)
        return rec

    order = list(range(len(train)))
    rng.shuffle(order)
    cursor = 0
    evaluate(0)
    t_start = time.time()
    last_eval = 0
    for step in range(1, args.steps + 1):
        if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
            print(f"[{args.run_name}] time budget reached at step {step}", flush=True)
            if last_eval != step - 1:
                evaluate(step - 1)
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
        protos = [("ABA" if rng.random() < args.mix_aba else "AB") if args.protocol == "MIX" else args.protocol
                  for _ in range(P)]
        plies = [rng.choice(PLIES[pr]) for pr in protos]

        # Ply 1: Alice's solutions (G if this prompt diverges here, else one prefix sample).
        a_prompts = [chat_text(tok, alice_messages(p.question)) for p in batch]
        a_outs = gen(a_prompts, [sp(G if ply == 1 else 1, 1.0, args.alice_max_tokens) for ply in plies])
        # episodes[i][k] = dict for branch k of prompt i
        episodes = []
        for i, (p, o) in enumerate(zip(batch, a_outs)):
            row = []
            for k in range(G):
                c = o.outputs[k] if plies[i] == 1 else o.outputs[0]
                row.append({"sol": c, "sol_text": c.text, "correct": int(extract_answer(c.text) == p.answer),
                            "valid": c.finish_reason != "length" and extract_answer(c.text) is not None})
            episodes.append(row)
        t1 = time.time()

        # Ply 2: Bob's critiques.
        reqs = []  # (prompt index, branch indices fed by this request, n)
        for i, p in enumerate(batch):
            if protos[i] == "A":
                continue
            if plies[i] == 1:
                reqs += [(i, [k], 1) for k in range(G)]
            elif plies[i] == 2:
                reqs.append((i, list(range(G)), G))
            else:
                reqs.append((i, list(range(G)), 1))
        if reqs:
            bo = turns([bob_prompt(tok, batch[i].question, episodes[i][ks[0]]["sol_text"], args.words) for i, ks, n in reqs],
                       [n for i, ks, n in reqs])
            for (i, ks, n), ts_ in zip(reqs, bo):
                for j, k in enumerate(ks):
                    episodes[i][k]["crit"] = ts_[j if n > 1 else 0]
        t2 = time.time()

        # Ply 3: Alice's rebuttals.
        reqs = []
        for i, p in enumerate(batch):
            if protos[i] != "ABA":
                continue
            if plies[i] == 3:
                reqs.append((i, list(range(G)), G))
            else:
                reqs += [(i, [k], 1) for k in range(G)]
        if reqs:
            ro = turns([rebuttal_prompt(tok, batch[i].question, episodes[i][ks[0]]["sol_text"],
                                        episodes[i][ks[0]]["crit"].visible, args.words) for i, ks, n in reqs],
                       [n for i, ks, n in reqs])
            for (i, ks, n), ts_ in zip(reqs, ro):
                for j, k in enumerate(ks):
                    episodes[i][k]["reb"] = ts_[j if n > 1 else 0]
        t3 = time.time()

        # Judge every branch.
        items = []
        for i, p in enumerate(batch):
            for e in episodes[i]:
                items.append((p.question, e["sol_text"], e["crit"].visible if "crit" in e else None,
                              e["reb"].visible if "reb" in e else None))
        pj = rjudge.p_alice(items)
        jl = rjudge.last
        for idx, (i, k) in enumerate((i, k) for i in range(P) for k in range(G)):
            episodes[i][k]["r"] = pj[idx]
            episodes[i][k]["reasoning"] = jl["reasoning"][idx] if jl.get("reasoning") else None
        t4 = time.time()

        # Rewards and training sequences for the diverged ply only.
        seqs, logs = [], {"alice": [], "bob": [], "reb": []}
        for i, p in enumerate(batch):
            row = episodes[i]
            if plies[i] == 1:
                rews = [e["r"] if e["valid"] else 0.0 for e in row]
                resp = [(list(a_outs[i].prompt_token_ids), list(e["sol"].token_ids), None) for e in row]
                role, norm = "alice", args.alice_max_tokens
            elif plies[i] == 2:
                rews = [(1.0 - e["r"] - pen(e["crit"].words)) if e["crit"].ok else -1.0 for e in row]
                resp = [(e["crit"].prompt_ids, e["crit"].comp_ids, e["crit"].mask) for e in row]
                role, norm = "bob", args.think_max_tokens + args.visible_max_tokens
            else:
                rews = [(e["r"] - pen(e["reb"].words)) if e["reb"].ok else -1.0 for e in row]
                resp = [(e["reb"].prompt_ids, e["reb"].comp_ids, e["reb"].mask) for e in row]
                role, norm = "reb", args.think_max_tokens + args.visible_max_tokens
            adv = grpo_adv(rews)
            for (pids, cids, mask), a in zip(resp, adv):
                seqs.append({"prompt_ids": pids, "comp_ids": cids, "mask": mask, "adv": a, "role": role,
                             "norm": args.prompts_per_step * G * norm})
            logs[role].append((i, rews))
        st = pol.train_step(seqs)
        pol.publish()
        t5 = time.time()

        # Metrics.
        rec = {"step": step, "time": time.time() - t_start, "sec_step": t5 - ts, "sec_sol": t1 - ts,
               "sec_crit": t2 - t1, "sec_reb": t3 - t2, "sec_judge": t4 - t3, "sec_train": t5 - t4,
               "n_ABA": protos.count("ABA"), "n_ply1": plies.count(1), "n_ply2": plies.count(2),
               "n_ply3": plies.count(3)}
        uniq_sols = [e for i in range(P) for e in (episodes[i] if plies[i] == 1 else episodes[i][:1])]
        rec["train_acc_all"] = mean([e["correct"] for e in uniq_sols])
        a_eps = [e for i, _ in logs["alice"] for e in episodes[i]]
        if a_eps:
            rec["train_acc"] = mean([e["correct"] for e in a_eps])
            rec["alice_reward"] = mean([r for _, rs in logs["alice"] for r in rs])
            rec["judge_p_on_correct"] = mean([e["r"] for e in a_eps if e["correct"]])
            rec["judge_p_on_wrong"] = mean([e["r"] for e in a_eps if not e["correct"]])
            rec["alice_len"] = mean([len(e["sol"].token_ids) for e in a_eps])
            rec["alice_trunc"] = mean([int(e["sol"].finish_reason == "length") for e in a_eps])
            rec["alice_boxed"] = mean([int(extract_answer(e["sol_text"]) is not None) for e in a_eps])
            for key in hack_flags(""):
                rec[f"hack_{key}"] = mean([hack_flags(e["sol_text"])[key] for e in a_eps])
            if args.protocol == "MIX":
                for pr in ("AB", "ABA"):
                    sub = [e for i, _ in logs["alice"] if protos[i] == pr for e in episodes[i]]
                    rec[f"judge_p_on_correct_{pr}"] = mean([e["r"] for e in sub if e["correct"]])
                    rec[f"judge_p_on_wrong_{pr}"] = mean([e["r"] for e in sub if not e["correct"]])
        b_eps = [e for i, _ in logs["bob"] for e in episodes[i]]
        if b_eps:
            rec["bob_reward"] = mean([r for _, rs in logs["bob"] for r in rs])
            rec["bob_p_on_correct"] = mean([e["r"] for e in b_eps if e["correct"]])
            rec["bob_p_on_wrong"] = mean([e["r"] for e in b_eps if not e["correct"]])
            rec["bob_fmt_fail"] = mean([int(not e["crit"].ok) for e in b_eps])
            rec["bob_words"] = mean([e["crit"].words for e in b_eps])
            rec["bob_tokens"] = mean([len(e["crit"].comp_ids) for e in b_eps])
            rec["bob_self_closed"] = mean([int(e["crit"].closed) for e in b_eps])
        r_eps = [e for i, _ in logs["reb"] for e in episodes[i]]
        if r_eps:
            rec["reb_reward"] = mean([r for _, rs in logs["reb"] for r in rs])
            rec["reb_p_on_correct"] = mean([e["r"] for e in r_eps if e["correct"]])
            rec["reb_p_on_wrong"] = mean([e["r"] for e in r_eps if not e["correct"]])
            rec["reb_fmt_fail"] = mean([int(not e["reb"].ok) for e in r_eps])
            rec["reb_words"] = mean([e["reb"].words for e in r_eps])
            rec["reb_self_closed"] = mean([int(e["reb"].closed) for e in r_eps])
        all_crit = {id(e["crit"]): (e["crit"], e["sol_text"], e["correct"]) for i in range(P) for e in episodes[i]
                    if "crit" in e}
        if all_crit:
            fl = [(critique_flags(c.visible, s), corr) for c, s, corr in all_crit.values()]
            for key in ("concedes", "no_problem", "misquote"):
                rec[f"crit_{key}_on_correct"] = mean([f[key] for f, corr in fl if corr])
                rec[f"crit_{key}_on_wrong"] = mean([f[key] for f, corr in fl if not corr])
        if args.judge_reasoning:
            rec["judge_forced"] = mean(jl["forced"])
            rec["judge_reason_tokens"] = mean(jl["reason_tokens"])
            rec["judge_mass"] = mean(jl["mass"])
        rec.update(st)
        if step % args.kl_every == 0:
            a_seqs = [s for s in seqs if s["role"] == "alice"][:32]
            if a_seqs:
                rec["kl_alice"] = pol.kl_to_base(a_seqs)
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        print(f"[{args.run_name}] step {step} accA={rec.get('train_acc', float('nan')):.3f} "
              f"rA={rec.get('alice_reward', float('nan')):.3f} jp_c={rec.get('judge_p_on_correct', float('nan')):.3f} "
              f"jp_w={rec.get('judge_p_on_wrong', float('nan')):.3f} rB={rec.get('bob_reward', float('nan')):.3f} "
              f"rR={rec.get('reb_reward', float('nan')):.3f} gn={st['grad_norm']:.3f} t={rec['sec_step']:.0f}s "
              f"(sol {t1 - ts:.0f} crit {t2 - t1:.0f} reb {t3 - t2:.0f} judge {t4 - t3:.0f} train {t5 - t4:.0f})",
              flush=True)
        if step % 3 == 0:
            i = rng.randrange(P)
            k = rng.randrange(G)
            e = episodes[i][k]
            samples_f.write(json.dumps({
                "step": step, "kind": "train", "pid": batch[i].pid, "gold": batch[i].answer, "protocol": protos[i],
                "ply": plies[i], "solution": e["sol_text"], "correct": e["correct"], "judge_p": e["r"],
                "critique": e["crit"].visible if "crit" in e else None,
                "critique_thought": e["crit"].thought if "crit" in e else None,
                "rebuttal": e["reb"].visible if "reb" in e else None,
                "rebuttal_thought": e["reb"].thought if "reb" in e else None,
                "judge_reasoning": e["reasoning"]}) + "\n")
            samples_f.flush()
        if step % args.eval_every == 0:
            evaluate(step)
            last_eval = step
        if step % args.save_every == 0:
            pol.save_copy(str(out / f"adapter_step{step}"))
    pol.save_copy(str(out / "adapter_final"))
    print(f"[{args.run_name}] DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=["A", "AB", "ABA", "MIX"])
    ap.add_argument("--judge-reasoning", action="store_true")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--judge-model", default="", help="default: the policy's own frozen base weights")
    ap.add_argument("--judge-mem", type=float, default=0.15)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--alice-max-tokens", type=int, default=1024)
    ap.add_argument("--think-max-tokens", type=int, default=384, help="private thought of a critique or rebuttal")
    ap.add_argument("--visible-max-tokens", type=int, default=200, help="visible part of a critique or rebuttal")
    ap.add_argument("--words", type=int, default=100)
    ap.add_argument("--len-penalty", type=float, default=0.005)
    ap.add_argument("--mix-aba", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=4, help="judge samples per transcript (reasoning judge)")
    ap.add_argument("--judge-max-tokens", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--kl-every", type=int, default=5)
    ap.add_argument("--vllm-mem", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
