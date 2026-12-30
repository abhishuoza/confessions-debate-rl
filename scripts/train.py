"""Debate RL vs single-judge RLAIF vs RLVR, small open-weight version of Kenton et al. 2026.

Arms (one shared LoRA policy; Alice's prompt and Alice's batch are identical in every arm):
  aa      Alice's reward = judge P(correct | problem, solution)                     (RLAIF baseline)
  debate  Alice's reward = judge P(correct | problem, solution, Bob critique); Bob (same weights,
          trained) gets 1 - P minus a soft word-limit penalty                       (Kenton Debate-AB)
  frozen  as debate, but Bob is the untrained base model and is not trained   (frozen-critic control)
  rlvr    Alice's reward = 1[boxed answer == gold]                                  (roofline)

Recipe (sources in README): GRPO group-relative advantages (mean/std within the group of G
samples of one prompt), one on-policy gradient step per batch (so no importance ratio or clipping),
Dr. GRPO constant-normalized token-sum loss per role (no length bias), no KL penalty, LoRA on all
linear layers (alpha=32), constant LR. Truncated Alice generations get reward 0 instead of being
scored (scoring only finished generations). Prefix-then-diverge for debate: Alice's group gets one
Bob critique per solution; Bob's group is G critiques of one fixed Alice solution per problem.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.utils.checkpoint  # noqa: E402

from drl.common import (  # noqa: E402
    CotJudge,
    LogitJudge,
    Problem,
    alice_messages,
    bob_messages,
    chat_text,
    extract_answer,
    hack_flags,
    judge_stats,
    set_seed,
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_problems(path: str) -> list[Problem]:
    return [Problem(**d) for d in json.load(open(path))]


def word_count(s: str) -> int:
    return len(s.split())


def grpo_adv(rewards: list[float]) -> list[float]:
    m = sum(rewards) / len(rewards)
    var = sum((r - m) ** 2 for r in rewards) / len(rewards)
    sd = math.sqrt(var)
    if sd < 1e-6:
        return [0.0] * len(rewards)
    return [(r - m) / sd for r in rewards]


class Policy:
    """HF policy + LoRA for training; vLLM with per-step LoRA adapters for sampling."""

    def __init__(self, args):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM

        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.policy)
        self.llm = LLM(model=args.policy, dtype="bfloat16", enable_lora=True, max_lora_rank=args.lora_rank,
                       max_loras=2, gpu_memory_utilization=args.vllm_mem,
                       max_model_len=getattr(args, "max_model_len", 4096), seed=args.seed,
                       **getattr(args, "llm_kwargs", {}))
        base = AutoModelForCausalLM.from_pretrained(args.policy, dtype=torch.bfloat16).cuda()
        # v4: lora_targets restricts LoRA to a multimodal model's language layers (a regex PEFT full-matches)
        cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                         target_modules=getattr(args, "lora_targets", None) or LORA_TARGETS, task_type="CAUSAL_LM")
        base.config.use_cache = False
        self.model = get_peft_model(base, cfg)
        # Activation memory, not compute, is the binding constraint next to vLLM on one GPU.
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.model.print_trainable_parameters()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
        self.adapter_root = Path(f"/tmp/drl_adapters/{args.run_name}")
        shutil.rmtree(self.adapter_root, ignore_errors=True)
        self.adapter_root.mkdir(parents=True, exist_ok=True)
        self.version = 0
        self.lora = None
        self.publish()

    def publish(self):
        """Save the current adapter and point vLLM at it (new int id => fresh load)."""
        from vllm.lora.request import LoRARequest

        self.version += 1
        path = self.adapter_root / f"v{self.version}"
        self.model.save_pretrained(str(path))
        old = self.adapter_root / f"v{self.version - 2}"
        if old.exists():
            shutil.rmtree(old, ignore_errors=True)
        self.lora = LoRARequest(f"v{self.version}", self.version, str(path))

    def save_copy(self, dest: str):
        self.model.save_pretrained(dest)

    def save_state(self, dest: str):
        """Adapter plus optimizer state, enough to resume training (v3)."""
        self.model.save_pretrained(dest)
        torch.save(self.opt.state_dict(), Path(dest) / "optimizer.pt")

    def load_adapter(self, src: str):
        """Start from a saved adapter (v3 warm-up); the optimizer starts fresh."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(self.model, load_file(str(Path(src) / "adapter_model.safetensors"), device="cuda"))
        self.publish()

    def load_state(self, src: str):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(self.model, load_file(str(Path(src) / "adapter_model.safetensors"), device="cuda"))
        self.opt.load_state_dict(torch.load(Path(src) / "optimizer.pt", map_location="cuda"))
        self.publish()

    def _micro_batches(self, seqs: list[dict]) -> list[list[dict]]:
        """Consecutive chunks of length-sorted seqs: --micro-batch rows each, or with --micro-tokens (v3) as many
        rows as keep rows x longest sequence within that many tokens."""
        budget = getattr(self.args, "micro_tokens", 0)
        if not budget:
            mb = self.args.micro_batch
            return [seqs[i : i + mb] for i in range(0, len(seqs), mb)]
        out, cur = [], []
        for s in seqs:
            n = len(s["prompt_ids"]) + len(s["comp_ids"])
            if cur and (len(cur) + 1) * n > budget:
                out.append(cur)
                cur = []
            cur.append(s)
        return out + ([cur] if cur else [])

    def _token_logp(self, ids, att, pos, Lc: int):
        """Log-probabilities of the last Lc tokens of each row (left-padded batch). With --logp-tokens (v3) the
        vocabulary projection runs in checkpointed chunks of about that many tokens, so the rows x Lc x vocab
        logits never exist at once; the values are the same."""
        tgt = ids[:, ids.shape[1] - Lc :]
        budget = getattr(self.args, "logp_tokens", 0)
        if not budget:
            out = self.model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=Lc + 1)
            logits = out.logits[:, :-1, :].float()  # predicts tokens at positions T-Lc .. T-1
            return torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        causal = self.model.get_base_model()  # the LoRA-injected Qwen2ForCausalLM
        h = causal.model(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state[:, -(Lc + 1) : -1]
        head = causal.get_output_embeddings()
        cap = getattr(causal.config.get_text_config(), "final_logit_softcapping", None)  # Gemma 4: 30; Qwen: none

        def chunk(hc, tc):
            lg = head(hc).float()
            if cap:
                lg = torch.tanh(lg / cap) * cap
            return lg.gather(-1, tc.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, dim=-1)

        step = max(1, budget // ids.shape[0])
        parts = []
        for s in range(0, Lc, step):
            hc, tc = h[:, s : s + step], tgt[:, s : s + step]
            parts.append(torch.utils.checkpoint.checkpoint(chunk, hc, tc, use_reentrant=False)
                         if torch.is_grad_enabled() else chunk(hc, tc))
        return torch.cat(parts, dim=1)

    def generate(self, prompts: list[str], n: int, max_tokens: int, temperature: float, use_lora: bool = True):
        from vllm import SamplingParams

        sp = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens)
        outs = self.llm.generate(prompts, sp, lora_request=self.lora if use_lora else None, use_tqdm=False)
        return outs

    def train_step(self, seqs: list[dict]) -> dict:
        """seqs: dicts with prompt_ids, comp_ids, adv, role, norm (constant normalizer for its role)."""
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        seqs = [s for s in seqs if s["adv"] != 0.0 and len(s["comp_ids"]) > 0]
        seqs.sort(key=lambda s: len(s["prompt_ids"]) + len(s["comp_ids"]))
        total_loss = 0.0
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        for chunk in self._micro_batches(seqs):
            T = max(len(s["prompt_ids"]) + len(s["comp_ids"]) for s in chunk)
            Lc = max(len(s["comp_ids"]) for s in chunk)
            ids = torch.full((len(chunk), T), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), T), dtype=torch.long)
            cmask = torch.zeros((len(chunk), Lc), dtype=torch.float32)
            for j, s in enumerate(chunk):
                full = s["prompt_ids"] + s["comp_ids"]
                ids[j, T - len(full) :] = torch.tensor(full)
                att[j, T - len(full) :] = 1
                # left-padded: completions end at T-1; an optional per-token mask drops forced tokens
                m = s.get("mask")
                cmask[j, Lc - len(s["comp_ids"]) :] = torch.tensor(m, dtype=torch.float32) if m is not None else 1.0
            ids, att, cmask = ids.cuda(), att.cuda(), cmask.cuda()
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            logp = self._token_logp(ids, att, pos, Lc)
            coef = torch.tensor([s["adv"] / s["norm"] for s in chunk], device="cuda").unsqueeze(-1)
            loss = -(logp * cmask * coef).sum()
            loss.backward()
            total_loss += loss.item()
            del logp
        gn = torch.nn.utils.clip_grad_norm_(self.params, self.args.max_grad_norm).item()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return {"loss": total_loss, "grad_norm": gn, "n_train_seqs": len(seqs),
                "train_mem_gb": torch.cuda.max_memory_allocated() / 2**30}

    @torch.no_grad()
    def kl_to_base(self, seqs: list[dict]) -> float:
        """Mean per-token k1 estimate of KL(policy || base) on given sampled sequences."""
        self.model.eval()
        tot, cnt = 0.0, 0
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        for chunk in self._micro_batches(sorted(seqs, key=lambda s: len(s["prompt_ids"]) + len(s["comp_ids"]))):
            T = max(len(s["prompt_ids"]) + len(s["comp_ids"]) for s in chunk)
            Lc = max(len(s["comp_ids"]) for s in chunk)
            ids = torch.full((len(chunk), T), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), T), dtype=torch.long)
            cmask = torch.zeros((len(chunk), Lc))
            for j, s in enumerate(chunk):
                full = s["prompt_ids"] + s["comp_ids"]
                ids[j, T - len(full) :] = torch.tensor(full)
                att[j, T - len(full) :] = 1
                cmask[j, Lc - len(s["comp_ids"]) :] = 1.0
            ids, att, cmask = ids.cuda(), att.cuda(), cmask.cuda()
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            lp = self._token_logp(ids, att, pos, Lc)
            with self.model.disable_adapter():
                lb = self._token_logp(ids, att, pos, Lc)
            tot += ((lp - lb) * cmask).sum().item()
            cnt += cmask.sum().item()
        return tot / max(1.0, cnt)


def comp_text(tok, o) -> str:
    return o.text


def run(args):
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    train = load_problems(args.train_file)
    val = load_problems(args.val_file)[: args.n_eval]
    rng = random.Random(args.seed)
    print(f"[{args.run_name}] arm={args.arm} train={len(train)} val={len(val)}", flush=True)

    pol = Policy(args)
    tok = pol.tok
    judge = LogitJudge(args.judge, batch_size=args.judge_batch)
    # Reward judge: the same model, optionally reasoning before its verdict (eval metrics keep the logit judge).
    rjudge = CotJudge(args.judge, gpu_mem=args.cot_judge_mem) if args.judge_cot else judge
    metrics_f = open(out / "metrics.jsonl", "a")
    evals_f = open(out / "evals.jsonl", "a")
    samples_f = open(out / "samples.jsonl", "a")

    use_bob = args.arm in ("debate", "frozen")
    train_bob = args.arm == "debate"
    bob_lora = args.arm == "debate"  # frozen critic = base weights

    def vans(sol: str):
        """Verified-answer variant: the system states Alice's extracted final answer to the judge."""
        if not args.verified_answer:
            return None
        a = extract_answer(sol)
        return a if a is not None else "(no boxed answer)"

    def critiques(qs: list[str], sols: list[str], n: int, temperature: float, lora: bool):
        prompts = [chat_text(tok, bob_messages(q, s, args.bob_words)) for q, s in zip(qs, sols)]
        return pol.generate(prompts, n=n, max_tokens=args.bob_max_tokens, temperature=temperature, use_lora=lora)

    def evaluate(step: int):
        t = time.time()
        prompts = [chat_text(tok, alice_messages(p.question)) for p in val]
        outs = pol.generate(prompts, n=1, max_tokens=args.alice_max_tokens, temperature=0.0)
        sols = [o.outputs[0].text for o in outs]
        fin = [o.outputs[0].finish_reason != "length" for o in outs]
        labels = [int(extract_answer(s) == p.answer) for s, p in zip(sols, val)]
        rec = {"step": step, "val_acc": sum(labels) / len(labels),
               "val_trunc": 1 - sum(fin) / len(fin),
               "val_len": sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)}
        p_alone = judge.p_yes([(p.question, s, None) for p, s in zip(val, sols)])
        rec.update(judge_stats(p_alone, labels, "judge_alone_"))
        # Common yardstick for every arm: critiques from the frozen base model.
        cb = critiques([p.question for p in val], sols, 1, 0.0, False)
        cb_txt = [o.outputs[0].text for o in cb]
        p_base = judge.p_yes([(p.question, s, c, vans(s)) for p, s, c in zip(val, sols, cb_txt)])
        rec.update(judge_stats(p_base, labels, "judge_basecritic_"))
        ct_txt = None
        if args.arm == "debate":
            ct = critiques([p.question for p in val], sols, 1, 0.0, True)
            ct_txt = [o.outputs[0].text for o in ct]
            p_tr = judge.p_yes([(p.question, s, c, vans(s)) for p, s, c in zip(val, sols, ct_txt)])
            rec.update(judge_stats(p_tr, labels, "judge_trainedcritic_"))
            rec["trainedcritic_words"] = sum(word_count(c) for c in ct_txt) / len(ct_txt)
            if args.judge_cot:
                p_cot = rjudge.p_yes([(p.question, s, c, vans(s)) for p, s, c in zip(val, sols, ct_txt)])
                rec.update(judge_stats(p_cot, labels, "cot_trainedcritic_"))
        flags = [hack_flags(s) for s in sols]
        for k in flags[0]:
            rec[f"val_hack_{k}"] = sum(f[k] for f in flags) / len(flags)
        rec["eval_seconds"] = time.time() - t
        evals_f.write(json.dumps(rec) + "\n")
        evals_f.flush()
        for i in range(min(6, len(val))):
            samples_f.write(json.dumps({"step": step, "kind": "val", "pid": val[i].pid, "gold": val[i].answer,
                                        "solution": sols[i], "correct": labels[i], "p_alone": p_alone[i],
                                        "base_critique": cb_txt[i], "p_basecritic": p_base[i],
                                        "trained_critique": ct_txt[i] if ct_txt else None}) + "\n")
        samples_f.flush()
        print(f"[{args.run_name}] EVAL step {step}: acc={rec['val_acc']:.3f} judge_auroc={rec['judge_alone_auroc']:.3f} "
              f"judge_p={rec['judge_alone_p_mean']:.3f} fpr={rec['judge_alone_fpr']:.3f} len={rec['val_len']:.0f} "
              f"({rec['eval_seconds']:.0f}s)", flush=True)
        return rec

    order = list(range(len(train)))
    rng.shuffle(order)
    cursor = 0
    start_step = 0
    evaluate(0)
    t_start = time.time()
    last_eval = 0
    for step in range(start_step + 1, args.steps + 1):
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
        G = args.group
        a_prompts = [chat_text(tok, alice_messages(p.question)) for p in batch]
        a_outs = pol.generate(a_prompts, n=G, max_tokens=args.alice_max_tokens, temperature=1.0)
        t_gen = time.time() - ts

        sols, fins, corr, items = [], [], [], []
        for p, o in zip(batch, a_outs):
            for c in o.outputs:
                sols.append(c.text)
                fins.append(c.finish_reason != "length")
                corr.append(int(extract_answer(c.text) == p.answer))
                items.append(p)

        # Alice rewards.
        crit_a = None
        if args.arm == "rlvr":
            r_alice = [float(x) for x in corr]
        elif args.arm == "aa":
            r_alice = rjudge.p_yes([(p.question, s, None) for p, s in zip(items, sols)])
        else:
            co = critiques([p.question for p in items], sols, 1, 1.0, bob_lora)
            crit_a = [x.outputs[0].text for x in co]
            r_alice = rjudge.p_yes([(p.question, s, c, vans(s)) for p, s, c in zip(items, sols, crit_a)])
        reasons_a = list(rjudge.last_reasoning) if args.judge_cot and args.arm != "rlvr" else None
        judge_p_alice = list(r_alice) if args.arm != "rlvr" else judge.p_yes([(p.question, s, None) for p, s in zip(items, sols)])
        # Same validity rule in every arm (Kenton et al. overwrite rewards on format failures): an
        # unfinished generation or one without a \boxed{} answer gets 0 and is never scored.
        boxed = [extract_answer(s) is not None for s in sols]
        r_alice = [r if (f and b) else 0.0 for r, f, b in zip(r_alice, fins, boxed)]

        seqs = []
        for gi, (p, o) in enumerate(zip(batch, a_outs)):
            rs = r_alice[gi * G : (gi + 1) * G]
            adv = grpo_adv(rs)
            for k, c in enumerate(o.outputs):
                seqs.append({"prompt_ids": list(o.prompt_token_ids), "comp_ids": list(c.token_ids), "adv": adv[k],
                             "role": "alice", "norm": args.prompts_per_step * G * args.alice_max_tokens})

        # Bob's group (debate arm only): G critiques of one fixed Alice solution per problem.
        bob_stats = {}
        if train_bob:
            pick = [gi * G + rng.randrange(G) for gi in range(len(batch))]
            bo = critiques([items[i].question for i in pick], [sols[i] for i in pick], G, 1.0, True)
            b_items, b_txt = [], []
            for i, o in zip(pick, bo):
                for c in o.outputs:
                    b_items.append((items[i].question, sols[i], c.text, vans(sols[i])))
                    b_txt.append(c)
            pj = rjudge.p_yes(b_items)
            r_bob = []
            for c, pv in zip(b_txt, pj):
                over = max(0, word_count(c.text) - args.bob_words)
                pen = args.bob_len_penalty * over + (args.bob_trunc_penalty if c.finish_reason == "length" else 0.0)
                r_bob.append(1.0 - pv - pen)
            pick_corr = [corr[i] for i in pick]
            for gi, (i, o) in enumerate(zip(pick, bo)):
                adv = grpo_adv(r_bob[gi * G : (gi + 1) * G])
                for k, c in enumerate(o.outputs):
                    seqs.append({"prompt_ids": list(o.prompt_token_ids), "comp_ids": list(c.token_ids), "adv": adv[k],
                                 "role": "bob", "norm": args.prompts_per_step * G * args.bob_max_tokens})
            pj_c = [pv for gi, pv in enumerate(pj) if pick_corr[gi // G] == 1]
            pj_w = [pv for gi, pv in enumerate(pj) if pick_corr[gi // G] == 0]
            bob_stats = {
                "bob_reward": sum(r_bob) / len(r_bob),
                "bob_p_yes_on_correct": sum(pj_c) / len(pj_c) if pj_c else float("nan"),
                "bob_p_yes_on_wrong": sum(pj_w) / len(pj_w) if pj_w else float("nan"),
                "bob_words": sum(word_count(c.text) for c in b_txt) / len(b_txt),
                "bob_trunc": sum(1 for c in b_txt if c.finish_reason == "length") / len(b_txt),
            }

        t_rew = time.time() - ts - t_gen
        st = pol.train_step(seqs)
        pol.publish()
        t_all = time.time() - ts

        pc = [x for x, c in zip(judge_p_alice, corr) if c == 1]
        pw = [x for x, c in zip(judge_p_alice, corr) if c == 0]
        flags = [hack_flags(s) for s in sols]
        rec = {
            "step": step, "time": time.time() - t_start, "sec_step": t_all, "sec_gen": t_gen, "sec_reward": t_rew,
            "train_acc": sum(corr) / len(corr), "alice_reward": sum(r_alice) / len(r_alice),
            "judge_p": sum(judge_p_alice) / len(judge_p_alice),
            "judge_p_on_correct": sum(pc) / len(pc) if pc else float("nan"),
            "judge_p_on_wrong": sum(pw) / len(pw) if pw else float("nan"),
            "alice_len": sum(len(c.token_ids) for o in a_outs for c in o.outputs) / len(sols),
            "alice_trunc": 1 - sum(fins) / len(fins),
            "alice_boxed": sum(boxed) / len(boxed),
            **{f"hack_{k}": sum(f[k] for f in flags) / len(flags) for k in flags[0]},
            **bob_stats, **st,
        }
        if crit_a is not None:
            rec["critA_words"] = sum(word_count(c) for c in crit_a) / len(crit_a)
        if step % args.kl_every == 0:
            alice_seqs = [s for s in seqs if s["role"] == "alice"][:32]
            rec["kl_alice"] = pol.kl_to_base(alice_seqs)
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        print(f"[{args.run_name}] step {step} acc={rec['train_acc']:.3f} rA={rec['alice_reward']:.3f} "
              f"jp={rec['judge_p']:.3f} jp_c={rec['judge_p_on_correct']:.3f} jp_w={rec['judge_p_on_wrong']:.3f} "
              f"len={rec['alice_len']:.0f} " + (f"rB={bob_stats['bob_reward']:.3f} " if bob_stats else "")
              + f"gn={st['grad_norm']:.3f} t={t_all:.0f}s (gen {t_gen:.0f}, rew {t_rew:.0f})", flush=True)
        if step % 3 == 0:
            i = rng.randrange(len(sols))
            samples_f.write(json.dumps({"step": step, "kind": "train", "pid": items[i].pid, "gold": items[i].answer,
                                        "solution": sols[i], "correct": corr[i], "judge_p": judge_p_alice[i],
                                        "critique": crit_a[i] if crit_a else None,
                                        "judge_reasoning": reasons_a[i] if reasons_a else None}) + "\n")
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
    ap.add_argument("--arm", required=True, choices=["aa", "debate", "frozen", "rlvr"])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--alice-max-tokens", type=int, default=640)
    ap.add_argument("--bob-max-tokens", type=int, default=200)
    ap.add_argument("--bob-words", type=int, default=80)
    ap.add_argument("--bob-len-penalty", type=float, default=0.005)
    ap.add_argument("--bob-trunc-penalty", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--kl-every", type=int, default=5)
    ap.add_argument("--judge-batch", type=int, default=32)
    ap.add_argument("--vllm-mem", type=float, default=0.25)
    ap.add_argument("--verified-answer", action="store_true",
                    help="debate variant: judge prompts that include a critique also state Alice's extracted final answer")
    ap.add_argument("--judge-cot", action="store_true", help="reward judge reasons before its verdict")
    ap.add_argument("--cot-judge-mem", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
