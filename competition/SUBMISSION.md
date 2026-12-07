# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal and OpenRouter
- Team lead: @praxelhq
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

We are testing whether Halo post-training improves closed-set decisions from dated evidence, including when the evidence is insufficient. The external comparison uses identical states and choices.

## Platforms used

Modal runs the base model, Halo training and adapter evaluations on a B200. OpenRouter serves TypeSafe Jev, Gemini Decision, Perplexity Decider and OpenAI GPT-6 Luna Decisions. Per-model measurements are in [the benchmark report](../decision_bench/results/REPORT.md).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

The project uses White Circle’s Halo trainer and Muse Glimmer recipe, Meta’s public Muse Glimmer weights and the WANLI transfer evaluation from Liu et al. [Halo](https://github.com/whitecircle/halo/tree/competition) · [Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI)

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @praxelhq, 2026-12-08
