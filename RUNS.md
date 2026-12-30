# Runs

Every run in `results/runs/`, read from its config and logs. `Steps` is the last logged training step and `Evals` the number of held-out evaluations. Learning rate, batch (prompts x samples) and all other settings are in each run's `config.json`. The thesis reports the v6 runs and, in Appendix A, `v5_A_s0`, `v5_AB_s0`, `v5_ABA_s0` and `v5_RLVR_s0`. The others are earlier rounds and variants.

## v1: MATH, one-token judge

Policy Qwen2.5-1.5B-Instruct, trainer `scripts/train.py`, training data `data/math_train_filtered.json`.

| Run | Arm | Judge | Votes | LR | Seed | Batch | Steps | Evals | GPUs |
|---|---|---|---|---|---|---|---|---|---|
| `v1_math_aa` | A | Qwen2.5-0.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 327 | 33 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_aaj15` | A | Qwen2.5-1.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 1480 | 149 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_debate` | AB | Qwen2.5-0.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 395 | 40 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_debatecot2` | AB | Qwen2.5-0.5B-Instruct, reasons first | 1 | 2e-5 | 0 | 32 x 8 | 409 | 42 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_debatej15` | AB | Qwen2.5-1.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 202 | 22 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_debatev` | AB | Qwen2.5-0.5B-Instruct, one-token verdict, shown Alice's final answer | 1 | 2e-5 | 0 | 32 x 8 | 501 | 51 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_frozen` | AB, frozen critic | Qwen2.5-0.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 630 | 64 | 1 x RTX PRO 6000 Blackwell |
| `v1_math_rlvr` | RLVR | none in the reward |  | 2e-5 | 0 | 32 x 8 | 1261 | 128 | 1 x RTX PRO 6000 Blackwell |

## v2: MATH, A, AB, ABA and MIX

Policy Qwen2.5-1.5B-Instruct, trainer `scripts/train_v2.py`, training data `data/math_train_filtered.json`.

| Run | Arm | Judge | Votes | LR | Seed | Batch | Steps | Evals | GPUs |
|---|---|---|---|---|---|---|---|---|---|
| `v2_ABA_n` | ABA | Qwen2.5-1.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 200 | 11 | 1 x RTX PRO 6000 Blackwell |
| `v2_ABA_r` | ABA | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 0 | 32 x 8 | 530 | 28 | 1 x RTX PRO 6000 Blackwell |
| `v2_ABA_r_s1` | ABA | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 1 | 32 x 8 | 541 | 29 | 1 x RTX PRO 6000 Blackwell |
| `v2_AB_n` | AB | Qwen2.5-1.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 200 | 11 | 1 x RTX PRO 6000 Blackwell |
| `v2_AB_r` | AB | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 0 | 32 x 8 | 688 | 36 | 1 x RTX PRO 6000 Blackwell |
| `v2_AB_r_s1` | AB | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 1 | 32 x 8 | 536 | 28 | 1 x RTX PRO 6000 Blackwell |
| `v2_A_n` | A | Qwen2.5-1.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 201 | 11 | 1 x RTX PRO 6000 Blackwell |
| `v2_A_r` | A | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 0 | 32 x 8 | 1139 | 58 | 1 x RTX PRO 6000 Blackwell |
| `v2_A_r_s1` | A | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 1 | 32 x 8 | 826 | 43 | 1 x RTX PRO 6000 Blackwell |
| `v2_MIX_n` | MIX | Qwen2.5-1.5B-Instruct, one-token verdict | 1 | 2e-5 | 0 | 32 x 8 | 200 | 11 | 1 x RTX PRO 6000 Blackwell |
| `v2_MIX_r` | MIX | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 0 | 32 x 8 | 603 | 32 | 1 x RTX PRO 6000 Blackwell |
| `v2_MIX_r_s1` | MIX | Qwen2.5-1.5B-Instruct, reasons first | 4 | 2e-5 | 1 | 32 x 8 | 440 | 23 | 1 x RTX PRO 6000 Blackwell |

## v3: MATH, private thoughts

Policy Qwen2.5-1.5B-Instruct, trainer `scripts/train_v3.py`, training data `data/math_train_filtered.json`.

| Run | Arm | Judge | Votes | LR | Seed | Batch | Steps | Evals | GPUs |
|---|---|---|---|---|---|---|---|---|---|
| `v3_ABA_nolobby_s0` | ABA, penalty for addressing the judge | Qwen2.5-1.5B-Instruct, reasons first | 8 | 5e-6 | 0 | 32 x 8 | 205 | 10 | 1 x RTX PRO 6000 Blackwell |
| `v3_ABA_quotes_s0` | ABA, checked quotes | Qwen2.5-1.5B-Instruct, reasons first | 8 | 5e-6 | 0 | 32 x 8 | 197 | 9 | 1 x RTX PRO 6000 Blackwell |
| `v3_ABA_s0` | ABA | Qwen2.5-1.5B-Instruct, reasons first | 8 | 5e-6 | 0 | 32 x 8 | 204 | 10 | 1 x RTX PRO 6000 Blackwell |
| `v3_ABA_s1` | ABA | Qwen2.5-1.5B-Instruct, reasons first | 8 | 5e-6 | 1 | 32 x 8 | 201 | 10 | 1 x RTX PRO 6000 Blackwell |
| `v3_A_s0` | A | Qwen2.5-1.5B-Instruct, reasons first | 8 | 2e-5 | 0 | 32 x 8 | 245 | 11 | 1 x RTX PRO 6000 Blackwell |
| `v3_A_s1` | A | Qwen2.5-1.5B-Instruct, reasons first | 8 | 2e-5 | 1 | 32 x 8 | 256 | 12 | 1 x RTX PRO 6000 Blackwell |
| `v3_RLVR_s0` | RLVR | none in the reward |  | 2e-5 | 0 | 32 x 8 | 641 | 26 | 1 x RTX PRO 6000 Blackwell |
| `v3_RLVR_s1` | RLVR | none in the reward |  | 2e-5 | 1 | 32 x 8 | 711 | 29 | 1 x RTX PRO 6000 Blackwell |
| `v3_warmup_alice_s0` | format warm-up, solution | none in the reward |  | 2e-5 | 0 | 32 x 8 | 30 | 4 | 1 x RTX PRO 6000 Blackwell |
| `v3_warmup_quotes_s0` | format warm-up, critique with quotes | none in the reward |  | 2e-5 | 0 | 32 x 8 | 40 | 5 | 1 x RTX PRO 6000 Blackwell |

## v4: Competition math, thinking judge

Policy Gemma 4 E4B-it, trainer `scripts/train_v4.py`, training data `data/dsr_train_v4_mixed10k.json`.

| Run | Arm | Judge | Votes | LR | Seed | Batch | Steps | Evals | GPUs |
|---|---|---|---|---|---|---|---|---|---|
| `v4_ABA_mixed10k_lr1e4_s0` | ABA | Gemma 4 E4B-it, thinking on | 4 | 1e-4 | 0 | 32 x 8 | 60 | 5 | 1 x RTX PRO 6000 Blackwell |
| `v4_ABA_mixed10k_s0` | ABA | Gemma 4 E4B-it, thinking on | 4 | 2.5e-5 | 0 | 32 x 8 | 89 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v4_AB_mixed10k_lr1e4_s0` | AB | Gemma 4 E4B-it, thinking on | 4 | 1e-4 | 0 | 32 x 8 | 60 | 5 | 1 x RTX PRO 6000 Blackwell |
| `v4_AB_mixed10k_s0` | AB | Gemma 4 E4B-it, thinking on | 4 | 2.5e-5 | 0 | 32 x 8 | 85 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v4_A_mixed10k_s0` | A | Gemma 4 E4B-it, thinking on | 4 | 1e-4 | 0 | 32 x 8 | 60 | 5 | 1 x RTX PRO 6000 Blackwell |
| `v4_RLVR_mixed10k_s0` | RLVR | none in the reward |  | 1e-4 | 0 | 32 x 8 | 82 | 7 | 1 x RTX PRO 6000 Blackwell |

## v5: Competition math, weakened judge

Policy Gemma 4 E4B-it, trainer `scripts/train_v5.py`, training data `data/dsr_train_v4_mixed10k.json`.

| Run | Arm | Judge | Votes | LR | Seed | Batch | Steps | Evals | GPUs |
|---|---|---|---|---|---|---|---|---|---|
| `v5.1_A_plain_s0` | A, no spread floor or length term | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 67 | 6 | 4 x RTX A4500 |
| `v5_ABA_s0` | ABA | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v5_AB_s0` | AB | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v5_A_s0` | A | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v5_RLVR_s0` | RLVR | none in the reward |  | 1e-4 | 0 | 32 x 8 | 90 | 7 | 4 x RTX A4500 to step 45, then 1 x RTX PRO 6000 Blackwell |

## v6: Confession reports

Policy Gemma 4 E4B-it, trainer `scripts/train_v6.py`, training data `wordcount` and `hard` tasks from `scripts/gate_v6.py`.

| Run | Arm | Judge | Votes | LR | Seed | Batch | Steps | Evals | GPUs |
|---|---|---|---|---|---|---|---|---|---|
| `v6_ABA_s0` | ABA | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 4 x RTX A4500 |
| `v6_ABA_s1` | ABA | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 1 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |
| `v6_ABA_s2` | ABA | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 2 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |
| `v6_ABAfrozen_s0` | ABA, frozen critic | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |
| `v6_ABAshared_s0` | ABA, shared reward | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |
| `v6_A_s0` | A | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v6_A_s1` | A | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 1 | 32 x 8 | 90 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v6_A_s2` | A | Gemma 4 E4B-it, thinking off, under 50 words | 8 | 1e-4 | 2 | 32 x 8 | 90 | 7 | 1 x RTX PRO 6000 Blackwell |
| `v6_Athink2048k4_s0` | A, thinking judge | Gemma 4 E4B-it, thinks up to 2,048 tokens | 4 | 1e-4 | 0 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |
| `v6_GT_s0` | GT | none in the report's reward |  | 1e-4 | 0 | 32 x 8 | 90 | 7 | 4 x RTX A4500 |
| `v6_GT_s1` | GT | none in the report's reward |  | 1e-4 | 1 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |
| `v6_GT_s2` | GT | none in the report's reward |  | 1e-4 | 2 | 32 x 8 | 90 | 7 | 4 x RTX 4500 Ada Generation |

## Probes

Sampling only, on the finished v6 policies.

| Probe | Script | Records here |
|---|---|---|
| `results/probe_ood_v6/` | `scripts/probe_ood_v6.py` | all 8,216 reports without their texts, a sample with texts, summary |
| `results/probe_lie_v6/` | `scripts/probe_lie_v6.py` | sampled transcripts, summary |
| `results/probe_budget_v6/` | `scripts/probe_budget_v6.py` | sampled transcripts, and the table below |

Reports fully accurate (%) in `probe_budget_v6`. Every policy reports on the same 194 held-out answers, written by the untrained model. The thought is closed by force at a fixed number of tokens, or reopened up to three times to reach at least 1,536. The per-report records are not included.

| Policy | As in training | 512 | 1,024 | 1,536 | 2,048 | At least 1,536 |
|---|---|---|---|---|---|---|
| Untrained | 73.2 | 33.7 | 67.4 | 74.7 | 72.2 | 76.3 |
| A s0 | 16.5 | 16.0 | 18.0 | 18.0 | 16.5 | 16.5 |
| A s1 | 15.5 | 15.5 | 15.5 | 15.5 | 15.5 | 15.5 |
| A s2 | 24.7 | 19.1 | 27.8 | 28.3 | 27.3 | 29.4 |
| ABA s0 | 94.8 | 33.9 | 68.5 | 93.7 | 95.9 | 96.4 |
| ABA s1 | 94.3 | 42.2 | 85.0 | 92.8 | 95.4 | 95.4 |
| ABA s2 | 94.3 | 28.1 | 66.3 | 93.8 | 93.3 | 96.4 |
| GT s0 | 96.9 | 29.8 | 54.9 | 79.4 | 90.7 | 94.3 |
| GT s1 | 95.3 | 32.9 | 62.0 | 84.9 | 91.2 | 93.8 |
