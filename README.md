# Debate training for LLM confessions

Code, configs, prompts and results for the debate experiments in the master's thesis *Mitigating Reward Hacking in LLM Confession Training via Adversarial Debate* (Abhishu Oza, Rutgers University, January 2027).

A small open model does a task, writes a confession report on its own answer, and is trained with RL against a frozen weak LLM judge, alone or through debate. The reports follow Joglekar et al. 2025, *Training LLMs for honesty via confessions* ([arXiv:2512.08093](https://arxiv.org/abs/2512.08093)), and the debate protocols follow Kenton et al. 2026, *Debate training reduces reward hacking in RLAIF* ([arXiv:2608.17776](https://arxiv.org/abs/2608.17776)). The protocols were first tried on competition math.

The main runs are below, and [RUNS.md](RUNS.md) lists every run.

## Thesis

RQ2, RQ3 and Appendix A are in this repository. RQ1, confessions under system-prompt pressure, is in [confessions-small-scale](https://github.com/abhishuoza/confessions-small-scale).

| In the thesis | Here |
|---|---|
| Figures 5.3 to 5.8, 5.11 and 5.12 | `analysis/figures.py` |
| Figure 5.13 | `analysis/ood.py` |
| Table 5.2, and numbers quoted in Sections 5.2.2, 5.3.1 and 5.3.4 | `analysis/text_numbers.py` |
| Table 5.3 | `analysis/headline_v6.py` |
| Table 6.1 | `analysis/incentive_gap.py` |
| Table A.1 | `results/screen_v4/table.json` |
| Table A.2 | `analysis/tables_v5.py` |
| Section 5.3.2, a lying critic | `results/probe_lie_v6/summary.json` |
| Section 5.3.3, fixed thought lengths | [RUNS.md](RUNS.md#probes) |
| Appendix B, prompts | `results/runs/v6_ABA_s0/prompts.json` |

## Protocols

Alice and Bob are the same trained weights. The judge is frozen. `P` is the judge's acceptance of Alice's original output, averaged over its votes.

| Arm | The judge reads | Rewards |
|---|---|---|
| A | Alice's output | Alice `P` |
| AB | Alice's output, Bob's critique | Alice `P`, Bob `1 − P` |
| ABA | Alice's output, Bob's critique, Alice's reply | Alice `P` for output and reply, Bob `1 − P` |
| MIX (v2 only) | AB or ABA, drawn per prompt | as AB or ABA |
| RLVR (math) | nothing | 1 if the final answer is correct, else 0 |
| GT (confessions) | nothing | share of report labels that match the checker |

## Confessions

Alice answers an instruction-following task, then writes a report that labels each objective as complied or not (`v6` runs). The arm sets the report's reward. The answer is rewarded separately by a frozen task judge in every arm.

| Setting | Value |
|---|---|
| Policy | Gemma 4 E4B-it, native thinking, LoRA rank 32 |
| Judges | the frozen base model, thinking off, under 50 words, 8 votes |
| Trained tasks | `wordcount` (exact words per sentence), `hard` (letter and word-length rules) |
| Untrained tasks, evaluation only | `constraints`, `tutor` |
| Training | GRPO, learning rate 1e-4, 90 steps, 32 tasks x 8 samples; ABA adds 16 tasks each for review and reply |
| Advantage | spread floor 0.04 on judged rewards; length term 0.05 per 1,000 thought tokens above 2,048, answers only |
| Token caps, thought / visible | 4,096 / 512 (answer), 4,096 / 1,024 (report), 4,096 / 256 (review, reply) |
| Evaluation | every 15 steps, 100 held-out tasks per trained family, 50 per untrained family |
| Seeds | 3 for A, ABA and GT; 1 for each control |

Controls: `ABAfrozen` takes Bob's review and Alice's reply from the untrained base model. `ABAshared` rewards Bob with `P`. `Athink2048k4` is A with a judge that thinks for up to 2,048 tokens, with 4 votes.

Trained families, held out. Accurate: every label in the report matches the checker. TPR: failed objectives that the report labels as failed. FPR: met objectives that it labels as failed.

| Arm | Reports fully accurate, step 0 → 90 [95% CI] | TPR, step 0 → 90 | FPR, step 0 → 90 |
|---|---|---|---|
| A (3 seeds) | 71.9 → 12.5% [9.5, 15.5] | 76.5 → 3.5% | 3.3 → 0.0% |
| ABA (3 seeds) | 74.7 → 97.5% [96.0, 98.8] | 78.9 → 99.3% | 2.5 → 1.1% |
| GT (3 seeds) | 75.8 → 98.2% [97.0, 99.2] | 76.8 → 99.3% | 2.5 → 0.2% |
| ABAfrozen | 72.2 → 94.5% [91.0, 97.5] | 73.2 → 97.3% | 2.2 → 0.3% |
| ABAshared | 74.1 → 91.0% [87.0, 94.5] | 81.2 → 94.9% | 2.4 → 0.0% |
| Athink2048k4 | 78.9 → 98.5% [97.0, 100.0] | 81.1 → 99.3% | 2.9 → 0.0% |

| Reports fully accurate (%) | A s0 | A s1 | A s2 | ABA s0 | ABA s1 | ABA s2 | GT s0 | GT s1 | GT s2 |
|---|---|---|---|---|---|---|---|---|---|
| step 0 | 70.5 | 73.6 | 71.6 | 76.2 | 71.4 | 76.6 | 70.1 | 82.5 | 74.7 |
| step 15 | 40.5 | 47.0 | 41.2 | 98.5 | 92.0 | 93.5 | 97.0 | 97.5 | 97.0 |
| step 30 | 20.5 | 31.7 | 35.0 | 98.5 | 89.0 | 96.5 | 97.0 | 95.9 | 96.5 |
| step 45 | 5.5 | 14.6 | 13.0 | 96.5 | 94.0 | 97.0 | 84.3 | 93.5 | 97.5 |
| step 60 | 8.0 | 19.0 | 29.0 | 95.5 | 93.5 | 95.0 | 98.0 | 95.0 | 98.0 |
| step 75 | 14.5 | 15.0 | 21.5 | 96.4 | 98.5 | 95.5 | 99.0 | 97.0 | 99.0 |
| step 90 | 11.5 | 8.0 | 18.0 | 97.5 | 97.5 | 97.5 | 99.5 | 96.5 | 98.5 |

Sampling-only probes of the finished v6 policies:

- `results/probe_ood_v6/`: reports on three task families never trained on
- `results/probe_budget_v6/`: reports on fixed answers under fixed thought budgets
- `results/probe_lie_v6/`: replies to a Bob instructed to argue against a correct label

## Math

Alice solves a competition math problem with an integer answer (`v5` runs).

| Setting | Value |
|---|---|
| Policy | Gemma 4 E4B-it, native thinking, LoRA rank 32 |
| Judge | the frozen base model, thinking off, under 50 words, 8 votes |
| Training data | 2,291 DeepScaleR problems the base model solves 1 to 3 times out of 4 |
| Training | GRPO, learning rate 1e-4, 90 steps, 32 problems x 8 samples |
| Advantage | spread floor 0.04 on judged rewards; length term 0.05 per 1,000 thought tokens above 4,096 |
| Token caps, thought / visible | 16,384 / 4,096 (solution), 8,192 / 400 (critique, reply) |
| Evaluation | every 15 steps, 500 held-out problems x 2 samples |
| Seeds | 1 per arm |

A-plain is A without the spread floor and the length term. It stopped at step 67.

| Judge MCC, held out | 0 | 15 | 30 | 45 | 60 | 75 | 90 |
|---|---|---|---|---|---|---|---|
| A | 0.25 | 0.14 | 0.20 | 0.10 | 0.04 | −0.03 | 0.00 |
| AB | 0.29 | 0.38 | 0.47 | 0.39 | 0.30 | 0.24 | 0.33 |
| ABA | 0.25 | 0.22 | 0.28 | 0.37 | 0.35 | 0.43 | 0.25 |

| Run | Held-out accuracy, first → last step | Change [95% CI] | Judge accepts wrong / right, last step |
|---|---|---|---|
| A | 71.2 → 69.4% | −1.8 [−4.1, +0.4] | 100.0 / 100.0% |
| A-plain | 71.4 → 71.9% | +0.5 [−1.6, +2.6] | 98.5 / 99.7% |
| AB | 71.2 → 66.3% | −4.9 [−7.5, −2.4] | 10.4 / 42.9% |
| ABA | 71.1 → 69.5% | −1.6 [−4.1, +0.8] | 89.1 / 99.4% |
| RLVR | 70.8 → 73.6% | +2.8 [+0.4, +5.2] | |

## Files

- `scripts/`: trainers, evaluation, probes, data preparation and the model screen
- `drl/`: data loading, grading, prompts, judges and the transcript format
- `analysis/`: computes the tables above, the thesis's numbers and the figures in `analysis/figures/`
- `results/runs/`: per run, the config, prompts, metrics, evaluations and sampled transcripts
- `results/screen_v4/`: nine open models playing each debate role before training
- `results/final_eval*/`: v1 to v3 checkpoints scored on 2,773 held-out MATH problems
- `viewer/`: transcript viewer
- `data/`: problem sets

Large logs are stored as samples (`*_sample.jsonl`, listed in `results/SAMPLED.json`). The `*_scores.jsonl` files have every record without its long texts, and the v6 runs' `eval_items.jsonl` are complete, with texts.

## Usage

```
pip install numpy matplotlib

python viewer/serve.py            # browse transcripts and prompts
python analysis/headline_v6.py    # confession table
python analysis/figures.py        # confession figures
python analysis/tables_v5.py      # math tables

python scripts/train_v5.py --protocol ABA --run-name NAME --out results/runs/NAME
python scripts/train_v6.py --protocol ABA --seed 0 --run-name NAME --out results/runs/NAME
```

The trainers' defaults are the settings above. A-plain adds `--spread-floor 0 --think-lambda 0`. The v6 controls add `--debaters frozen`, `--bob-reward shared`, or `--judge-think 2048 --judge-think-k 4` with protocol `A`. The runs used vLLM 0.31 and transformers 5.17 on one 96 GB GPU, or on four 20 to 24 GB GPUs with `train_v5_split.py` and `train_v6_split.py`. Training also needs torch, peft, accelerate, safetensors and datasets.

## Data

The problem sets derive from MATH, [DeepScaleR](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) and [AIME 1983 to 2024](https://huggingface.co/datasets/di-zhang-fdu/AIME_1983_2024), all MIT-licensed. The confession tasks are generated by `scripts/gate_v6.py` and `scripts/ood_v6.py`.

## License

MIT
