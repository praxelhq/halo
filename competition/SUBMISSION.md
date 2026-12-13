# Muse Decide — when should an agent ask for evidence?

Team lead: @praxelhq

Track: ft-meta · Model: `meta-models/Muse-Glimmer-30B` · Public fork branch: work

A curator requests the maximum number of prints. A missing opening-period rule matters. Ask for one more print and the visible limit settles the case. We trained Muse Glimmer with Halo to choose between answering, checking a rule and asking a person. [Try both requests and inspect failures](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence)

## Submitted hiring model

One epoch of rank-16 LoRA combined 1,792 ShARC examples and 256 fictional hiring decisions. With identical menus on one B200, seed 1701 raised accuracy from **113/160 to 127/160** on balanced ShARC and **196/320 to 241/320** on disjoint rules. On simulated NYC job cases, correct first actions rose from 273/384 to 351/384 and supported final answers from 292/384 to 351/384. On Praxy, supported answers fell from 30/36 to 27/36. All applicants are fictional. [Methods and controls](hiring-study.md) · [NYC results](nyc-hiring-transfer.md)

## Can it tell who knows the missing fact?

We used OpenAI Codex (GPT-6) to generate fictional training cases. We trained a separate adapter on 1,280 ShARC and 768 fictional policy decisions. On 40 new groups with four evidence views each, Muse Decide improved from **71/160 to 143/160** over base Muse. In this separate study, the original hiring adapter scored 81, Jev 121, Gemini 143 and Perplexity 159. The other training seeds scored 147 and 144. Unsupported verdicts fell from **74/80 to 11/80**. The model found the right source for 40/40 explicit gaps and 28/40 silent ones. The generated cases share the training rules’ two-condition logic.

On paired BoolQ passages, both decisions were correct on 91/100 questions versus 75/100 for base Muse. Unrelated passages are artificial controls. [Protocol](decide-protocol.md) · [All comparisons and limitations](decide-study.md)

## Reproduce

Run `run.command` from the [manifest](submission.yaml) in the Halo Blackwell image. [Three alternating pairs](../decision_bench/results/hiring/public-replay.json) reproduced the headline scores in 266.27 seconds including downloads. A fresh training run scored 126/160. For the separate adapter run `python decision_bench/hiring/decide_evaluate.py /tmp/decide --model decide --with-boolq`. [Public replay](../decision_bench/results/hiring/decide-v1/public-replay.json)

## Platforms used

Modal ran one B200 per training or model evaluation job. OpenRouter served 15,468 calls to four decision APIs. White Circle graded 640 actions over 128 fictional states for the offline reward comparison. The manifest credits the original datasets, models and employer sources.

## Acknowledgment

- Rules read and accepted by: @praxelhq, 2026-12-08
