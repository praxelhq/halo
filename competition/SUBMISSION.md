# Hiring evidence decisions with Muse Glimmer

Team lead: @praxelhq

Track: ft-meta · Model: `meta-models/Muse-Glimmer-30B` · Public fork branch: work

We trained Meta Muse Glimmer with Halo to answer a question about a stated job requirement, look up the employer’s terms, or ask the applicant for missing evidence. The agent scores the caller’s permitted actions. Every applicant history is fictional. A replay shows the chosen actions and the evidence returned. [Study and case replay](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence)

## Results

On one B200 with identical menus, the selected adapter raised balanced ShARC accuracy from **113/160 to 127/160** and frozen-rule accuracy from **196/320 to 241/320**. On NYC job terms, supported answers rose from **292/384 to 351/384**. On the Praxy cases they fell from **30/36 to 27/36**. On externally reviewed posting terms, the adapter scored **37/63**, compared with **35/63** for base Muse. The hosted decision APIs were stronger on that test. A separate training experiment improved simulated hiring workflows while exposing the same difficulty with unspecified employer terms. [Benchmark methods](hiring-study.md) · [External labels](reviewed-postings.md) · [Follow-up experiment](benefit-followup.md)

On 48 fresh federal postings, the challenger with its previously fitted clarification threshold answered all 48 visible job terms and asked the employer about all 48 withheld terms. Jev got both actions right on 42 postings. Across four choice orders the challenger got 44 pairs consistently right and Jev got 37. A rule written for the three structured fields also got all 48 pairs right in the original test. On the separately reviewed free-text questions, the calibrated challenger scored 54/63, Jev 55/63 and Gemini 58/63. [Frozen federal test](federal-clarification.md) · [Free-text results](reviewed-postings.md)

On 35 fresh job listings from 16 employers, a workplace-specific Muse adapter got both the explicit-policy answer and the missing-evidence referral right for 30 listings. Calibrated base Muse got 18 pairs, the designated adapter 26, a frozen text rule 33 and Jev 34. Two repeat fits completed 32 and 30 of the same 35 pairs. The primary seed referred all 35 insufficient excerpts. It also asked for clarification on five that already stated the policy. [Employer excerpts and all comparators](workplace-study.md)

## Platforms used

Each Halo training and evaluation job used one Modal B200. OpenRouter served 14,028 hiring benchmark calls to Jev, Gemini, OpenAI and Perplexity. White Circle scored 640 proposed actions across 128 fictional states for the reward experiment. Hugging Face hosts the adapters, training inputs, evaluator and write-up. The manifest credits the datasets and employer sources.

## Reproduce

Run the manifest’s `run.command` in the Halo Blackwell image. To retrain, run `python decision_bench/hiring/retrain.py scale /tmp/halo-hiring --seed 1701`. To try named questions, run `python decision_bench/hiring/ask.py decision_bench/hiring/example-request.json`. To serve the challenger’s employer-clarification policy locally, run `python decision_bench/hiring/serve.py --profile posting-clarification`. [Manifest](submission.yaml) · [Example response](../decision_bench/results/hiring/example-response.json) · [HTTP request example](hiring-study.md#run-the-hiring-decisions-endpoint-locally)

Across six alternating evaluations, base Muse scored 113/160 and the designated weights scored 127/160 every time. The first four passes took 237 seconds including the public base download, with private study files staged. Training again from scratch scored 126/160. Anonymous retrieval of the study files and adapter is the remaining release check. [Evaluation receipt](../decision_bench/results/hiring/judge-cache-replay.json) · [Training receipt](../decision_bench/results/hiring/clean-training-replay.json)

## Acknowledgment

- Rules read and accepted by: @praxelhq, 2026-12-08
