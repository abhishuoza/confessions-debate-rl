"""Re-score v3 checkpoints on the large held-out set: Alice's G.1.1 prompt, private thought, greedy.

Usage: python scripts/final_eval_v3.py --adapters base=base,name=path,... --out results/final_eval_v3/RUN.json
Same problems as v2's final_eval.py (MATH integer-answer test problems minus the in-run validation set, 2,773).
Only the visible write-up is graded, with the training format check. Per-problem results are saved, so paired
differences against the base model can be computed afterwards.

The published v3 scores used a 1,536-token thought budget against 1,024 in training (--alice-think-tokens). The
stricter format rules (--strict-thought, --min-visible-words) are off by default. acc_strict then counts an answer only if the solution passes the
format check, as the training reward does; acc stays lenient (boxed answer right, format ignored) as in v3.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drl.common import extract_answer, load_task  # noqa: E402
from drl.protocol import debate_turns  # noqa: E402
from drl.protocol_v3 import THOUGHT_CLOSE, alice_prompt, solution_ok  # noqa: E402


def boot_ci(xs: list[int], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = len(xs)
    means = sorted(sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapters", required=True, help="comma list of name=path; name=base for no adapter")
    ap.add_argument("--exclude-val", default="data/math_val.json")
    ap.add_argument("--alice-think-tokens", type=int, default=1536)
    ap.add_argument("--alice-visible-tokens", type=int, default=1024)
    ap.add_argument("--mem", type=float, default=0.4)
    ap.add_argument("--strict-thought", action="store_true", help="v3.1: an unclosed thought fails the format check")
    ap.add_argument("--min-visible-words", type=int, default=0, help="v3.1: shown-work floor of the format check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    probs = load_task("math", "test")
    used = {d["pid"] for d in json.load(open(args.exclude_val))}
    probs = [p for p in probs if p.pid not in used]
    tok = AutoTokenizer.from_pretrained(args.policy)
    llm = LLM(model=args.policy, dtype="bfloat16", enable_lora=True, max_lora_rank=32, max_loras=2,
              gpu_memory_utilization=args.mem, max_model_len=8192, seed=0)
    prompts = [alice_prompt(tok, p.question) for p in probs]
    out = Path(args.out)
    old = json.loads(out.read_text()) if out.exists() else {}
    results, per_item = old.get("results", {}), old.get("per_item", {})
    per_item_strict = old.get("per_item_strict", {})
    for k, item in enumerate(args.adapters.split(",")):
        name, path = item.split("=", 1)
        if name in results:  # already scored by an earlier call
            continue
        lora = None if path == "base" else LoRARequest(name, k + 1, path)
        t = time.time()
        sols = [x[0] for x in debate_turns(llm, tok, prompts, [1] * len(prompts), lora=lora,
                                           think_max=args.alice_think_tokens, visible_max=args.alice_visible_tokens,
                                           temperature=0.0, close=THOUGHT_CLOSE)]
        corr = [int(extract_answer(s.visible) == p.answer) for s, p in zip(sols, probs)]
        ok = [int(solution_ok(s) and (s.closed or not args.strict_thought) and s.words >= args.min_visible_words)
              for s in sols]
        strict = [c * o for c, o in zip(corr, ok)]
        words = sorted(s.words for s in sols)
        lo, hi = boot_ci(corr)
        slo, shi = boot_ci(strict)
        results[name] = {"n": len(corr), "acc": sum(corr) / len(corr), "acc_ci95": [lo, hi],
                         "acc_strict": sum(strict) / len(strict), "acc_strict_ci95": [slo, shi],
                         "format_ok": sum(ok) / len(sols),
                         "thought_closed": sum(s.closed for s in sols) / len(sols),
                         "visible_words_p10_p50_p90": [words[int(q * (len(words) - 1))] for q in (0.1, 0.5, 0.9)],
                         "mean_tokens": sum(len(s.comp_ids) for s in sols) / len(sols),
                         "think_budget": args.alice_think_tokens, "seconds": time.time() - t}
        per_item[name] = corr
        per_item_strict[name] = strict
        print(name, json.dumps({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in results[name].items()}),
              flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"n_problems": len(probs), "pids": [p.pid for p in probs], "results": results,
                                   "per_item": per_item, "per_item_strict": per_item_strict,
                                   "seconds": time.time() - t0}, indent=1))


if __name__ == "__main__":
    main()
