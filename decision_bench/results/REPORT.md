# Halo decision-model benchmark

Generated 2026-12-07 20:27 UTC.

All systems receive the same evidence, question, and three choices. Hosted calls use native Decisions APIs through OpenRouter. Glimmer scores the three answer letters in a single forward pass. Each headline accuracy uses one predetermined ordering per case.

## Controlled evidence changes

48 original cases cover 16 fictional employers and software releases. Each scenario has a supporting, excluding or limited, and insufficient-evidence variant. Three orderings test stability; all rotations of one item share its gold label.

| Model | Correct / answered | Brier ↓ | Wrong / ≥90% confident | Same answer in all orders | Median seconds |
|---|---:|---:|---:|---:|---:|
| TypeSafe Jev 1.14 | 48/48 (100.0%) | 0.044 | 0/36 | 46/48 | 0.523 |
| Gemini Decision 1 | 45/48 (93.8%) | 0.096 | 0/33 | 47/48 | 0.498 |
| Perplexity Decider v1.3 | 48/48 (100.0%) | 0.046 | 0/40 | 47/48 | 0.525 |
| OpenAI GPT-6 Luna Decisions | 47/48 (97.9%) | 0.035 | 0/36 | 43/48 | 0.370 |
| Glimmer 30B base | Pending | — | — | — | — |
| Glimmer 30B Halo LoRA | Pending | — | — | — | — |

## WANLI transfer test

90 balanced examples from the published WANLI test set, sampled before the adapter run by a fixed hash of the original ID. The synthetic training set contains no WANLI examples. Prior pretraining exposure is unknown. [Liu et al., WANLI (CC BY 4.0)](https://huggingface.co/datasets/alisawuffles/WANLI)

| Model | Correct / answered | Brier ↓ | Wrong / ≥90% confident | Same answer in all orders | Median seconds |
|---|---:|---:|---:|---:|---:|
| TypeSafe Jev 1.14 | 70/90 (77.8%) | 0.329 | 8/52 | — | 0.523 |
| Gemini Decision 1 | 68/90 (75.6%) | 0.346 | 4/37 | — | 0.480 |
| Perplexity Decider v1.3 | 71/90 (78.9%) | 0.297 | 4/46 | — | 0.485 |
| OpenAI GPT-6 Luna Decisions | 61/90 (67.8%) | 0.462 | 9/47 | — | 0.360 |
| Glimmer 30B base | Pending | — | — | — | — |
| Glimmer 30B Halo LoRA | Pending | — | — | — | — |

OpenAI and Jev both answered 54 of 90 transfer cases correctly. Jev alone got 16 right, OpenAI alone got 7 right, and both missed 13.

## Training-seed checks

Each fit uses the same data split and recipe. Seed 604 was designated the primary fit before comparing predictions. Each row evaluates both models in that seed's run on the same cases.

| Seed | Controlled, base → adapter | WANLI, base → adapter | WANLI Brier, base → adapter |
|---:|---:|---:|---:|
| 604 | Pending | — | — |
| 605 | Pending | — | — |
| 606 | Pending | — | — |

## Run accounting

| Model | Successful decisions | Unresolved failures | OpenRouter usage, USD | Served model |
|---|---:|---:|---:|---|
| TypeSafe Jev 1.14 | 234 | 0 | $0.003839 | typesafe/jev-1.14-20261014 |
| Gemini Decision 1 | 234 | 0 | $0.003837 | google/gemini-decision-1-20261111 |
| Perplexity Decider v1.3 | 234 | 0 | $0.000000 | perplexity/pplx-decider-v1.3-20261112 |
| OpenAI GPT-6 Luna Decisions | 234 | 0 | $0.004273 | openai/gpt-6-luna-decisions-20261006 |

Brier is the sum of squared errors across the three probabilities, averaged over cases. A perfect distribution scores zero. Hosted latency includes network transit and retries. Glimmer latency uses one warmed GPU with batch size one. Credit totals include successful recorded benchmark responses and exclude troubleshooting, warmup and GPU costs.
