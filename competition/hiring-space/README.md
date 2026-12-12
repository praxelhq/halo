---
title: Muse Decide
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# Muse Decide

Team lead: @praxelhq

When can an agent answer with a fact missing? This White Circle Halo Competition entry trains Meta Muse Glimmer to choose between answering, asking the person and checking the source. The Space replays saved choices. The hiring study combines published vacancy requirements with fictional applicant histories. The policy study uses invented rules and requests.

## Models and data

We trained rank-16 adapters from Halo’s competition checkout on a B200 using the official Blackwell 1.3.0 image. The designated adapter and the employer-clarification challenger each have an immutable revision. We also evaluated Meta’s existing decision model. [Base Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) · [Designated adapter](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/c249f0cc34a83ce2a7130149a2dfadb3ae357dbe) · [Challenger](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/0d60a2f5ba3f9ceb4c916fbd54aa46c35a93553e/variants/benefit-1701) · [MetaEncoder v1](https://huggingface.co/facebook/meta-encoder-v1/tree/7615b21aee6eee8838a4682a6346613f088257a1)

## Results and reproduction

The submitted hiring model moved from 113 to 127 correct out of 160 balanced ShARC questions and from 196 to 241 out of 320 on disjoint rules. It lost three supported answers on the 36 Praxy cases. Use the [manifest command](https://github.com/praxelhq/halo/blob/work/competition/submission.yaml) to reproduce the original score. A fresh public download on a B200 reproduced all three paired runs.

For the [separate policy adapter](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/aba4d35f9200d39b209b5cd221d2915298acd14f/variants/decide-1701), we mixed 1,280 ShARC training items with 768 generated decisions. On 160 new fictional questions the model improved from 71 to 143 correct, equalling Gemini and trailing Perplexity at 159. It gave an unsupported answer in 11 of 80 cases with an essential fact missing. The other two seeds scored 147 and 144. The separate reading check improved from 75 to 91 successful pairs on 100 BoolQ questions, each tested with two passages.

In the [public checkout](https://github.com/praxelhq/halo/tree/work) run the following in Halo's Blackwell 1.3.0 image. Each evaluation uses one B200. Commands and error cases are in the [detailed study](https://github.com/praxelhq/halo/blob/work/competition/decide-study.md).

```sh
python decision_bench/hiring/decide_evaluate.py /tmp/policy --model base --with-boolq
python decision_bench/hiring/decide_evaluate.py /tmp/policy --model decide --with-boolq
```

To rebuild this Space locally from the checkout, use the two commands below. They need only the case generator and recorded predictions.

```sh
python decision_bench/hiring/decide_holdout.py /tmp/decide-test.jsonl
python decision_bench/hiring/decide_demo.py /tmp/decide-test.jsonl decision_bench/results/hiring/decide-v1 competition/hiring-space/decisions.js
```

## Platforms used

Each Halo training and local evaluation job ran on one Modal B200. OpenRouter served 14,028 hiring calls and 1,440 transfer calls, including 640 for fictional rules and 800 for paired reading questions. The four model versions below come from the responses. In the offline reward study, White Circle graded 640 proposed actions across 128 fictional states to test whether feedback on evidence use added value. Hugging Face hosts the weights, data and this replay. [Results and per-call usage](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data/resolve/main/benchmark-results.zip)

| Hosted comparator | Model version returned by the provider |
|---|---|
| TypeSafe Jev | `typesafe/jev-1.14-20261014` |
| Gemini Decision | `google/gemini-decision-1-20261111` |
| OpenAI Decisions | `openai/gpt-6-luna-decisions-20261006` |
| Perplexity Decider | `perplexity/pplx-decider-v1.3-20261112` |

## Sources

The independent rule benchmark uses Saeidi et al.’s ShARC 1 official split. The inference check uses Liu et al.’s WANLI test set. Moritz Kremb’s recruiting fixture supplies 45 fictional applications. Matthew Muldoon’s reviewed benchmark supplies the independent free-text job labels. [ShARC](https://sharc-data.github.io/data.html) · [WANLI snapshot](https://huggingface.co/datasets/alisawuffles/WANLI/tree/61c95318fd71c55b6ba355d76253254615f387ec) · [Recruiting fixture](https://github.com/moritzkremb/jev-recruiting-screener/tree/4e15266819dbe3238bde58d5da20add6f2d50350) · [Reviewed postings](https://github.com/mattmuldoon48/structured-eval-job-postings/tree/aa308f4c7b4c546779330d4814d5e547e265d540)

Clark et al.’s [BoolQ validation data](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5) supply 100 questions and passages from Wikipedia. We pair each with an unrelated passage and add an option to request evidence. The [source protocol](https://github.com/praxelhq/halo/blob/work/competition/decide-external-source.md) explains selection, reuse, attribution and the limits of this artificial control.

The posting snapshots contain 12 employer requirements obtained through Praxy, 96 NYC vacancies, 48 USAJOBS announcements and 35 employer-authored workplace policies from 16 employers. The archive gives the study protocol and source links. Applicant histories were written for the study. [NYC postings](https://data.cityofnewyork.us/City-Government/Jobs-NYC-Postings/kpav-sd4t) · [USAJOBS archive](https://developer.usajobs.gov/api-reference/get-api-historicjoa) · [Study dataset](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data)

The work-location replay compares recorded choices on a policy excerpt and an unrelated excerpt from the same vacancy. Across 35 listings, the seed-1701 workplace adapter completed 30 pairs, Jev 34, and a fixed text rule 33. All 35 intentionally insufficient excerpts prompted the adapter to ask the employer. [Workplace evidence replay](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence#workplace)
