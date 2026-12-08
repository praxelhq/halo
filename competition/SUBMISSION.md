# Hiring evidence decisions with Muse Glimmer

Team lead: @praxelhq

Track: ft-meta · Model: `meta-models/Muse-Glimmer-30B` · Public fork branch: work

We trained Meta Muse Glimmer with Halo to answer a question about a stated job requirement, look up the employer’s terms, or ask the applicant for missing evidence. The agent scores the caller’s permitted actions. Every applicant history is fictional. A replay shows the chosen actions and the evidence returned. [Study and case replay](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence)

## Results

On one B200 with identical menus, the selected adapter raised balanced ShARC accuracy from **113/160 to 127/160** and frozen-rule accuracy from **196/320 to 241/320**. On NYC job terms, supported answers rose from **292/384 to 351/384**. On the Praxy cases they fell from **30/36 to 27/36**. On externally reviewed posting terms, the adapter scored **37/63**, compared with **35/63** for base Muse. The hosted decision APIs were stronger on that test. A separate training experiment improved simulated hiring workflows while exposing the same difficulty with unspecified employer terms. [Benchmark methods](hiring-study.md) · [External labels](reviewed-postings.md) · [Follow-up experiment](benefit-followup.md)

On 48 fresh federal postings, the challenger with its previously fitted clarification threshold answered all 48 visible job terms and asked the employer about all 48 withheld terms. Jev got both actions right on 42 postings. Across four choice orders the challenger got 44 pairs consistently right and Jev got 37. A rule written for the three structured fields also got all 48 pairs right in the original test. On the separately reviewed free-text questions, the calibrated challenger scored 54/63, Jev 55/63 and Gemini 58/63. [Frozen federal test](federal-clarification.md) · [Free-text results](reviewed-postings.md)

## Platforms used

Modal ran Halo training and evaluation. OpenRouter served Jev, Gemini, OpenAI and Perplexity. White Circle scored proposed actions for the policy-reward experiment. Hugging Face hosts the adapters, training inputs, evaluator and write-up. The manifest credits the datasets and employer sources.

## Reproduce

Run the manifest’s `run.command` in the Halo Blackwell image. To retrain, run `python decision_bench/hiring/retrain.py scale /tmp/halo-hiring --seed 1701`. To try named questions, run `python decision_bench/hiring/ask.py decision_bench/hiring/example-request.json`. To serve the challenger’s employer-clarification policy locally, run `python decision_bench/hiring/serve.py --profile posting-clarification`. [Manifest](submission.yaml) · [Example response](../decision_bench/results/hiring/example-response.json) · [HTTP request example](hiring-study.md#run-the-hiring-decisions-endpoint-locally)

With the study files staged, an anonymous download of the public base model and four evaluations took 269 seconds. The original and trained checkouts returned 113 and 127 correct twice each. Training again from scratch scored 126/160 in a fresh run. Anonymous downloading of the study files and adapter is the remaining release check. [Evaluation receipt](../decision_bench/results/hiring/cold-model-replay.json) · [Training receipt](../decision_bench/results/hiring/clean-training-replay.json)

## Acknowledgment

- Rules read and accepted by: @praxelhq, 2026-12-08
