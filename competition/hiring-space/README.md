---
title: Hiring evidence decisions
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# Hiring evidence decisions

A reproducible decision-model study and interactive replay for the White Circle Halo Competition. Team lead: @praxelhq. The static Space displays recorded model decisions. Cases use published vacancy requirements and fictional applicant histories.

## Models and data

We trained rank-16 adapters from Halo’s competition checkout on a B200 using the official Blackwell 1.3.0 image. The designated adapter and the employer-clarification challenger each have an immutable revision. We also evaluated Meta’s existing decision model. [Base Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) · [Designated adapter](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/c249f0cc34a83ce2a7130149a2dfadb3ae357dbe) · [Challenger](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/0d60a2f5ba3f9ceb4c916fbd54aa46c35a93553e/variants/benefit-1701) · [MetaEncoder v1](https://huggingface.co/facebook/meta-encoder-v1/tree/7615b21aee6eee8838a4682a6346613f088257a1)

The OpenRouter responses identified these four versions across 14,028 successful hiring benchmark calls. The results archive includes per-call decisions and usage. [Results archive](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data/resolve/main/benchmark-results.zip)

| Hosted comparator | Model version returned by the provider |
|---|---|
| TypeSafe Jev | `typesafe/jev-1.14-20261014` |
| Gemini Decision | `google/gemini-decision-1-20261111` |
| OpenAI Decisions | `openai/gpt-6-luna-decisions-20261006` |
| Perplexity Decider | `perplexity/pplx-decider-v1.3-20261112` |

The independent rule benchmark uses Saeidi et al.’s ShARC 1 official split. The inference check uses Liu et al.’s WANLI test set. Moritz Kremb’s recruiting fixture supplies 45 fictional applications. Matthew Muldoon’s reviewed benchmark supplies the independent free-text job labels. [ShARC](https://sharc-data.github.io/data.html) · [WANLI snapshot](https://huggingface.co/datasets/alisawuffles/WANLI/tree/61c95318fd71c55b6ba355d76253254615f387ec) · [Recruiting fixture](https://github.com/moritzkremb/jev-recruiting-screener/tree/4e15266819dbe3238bde58d5da20add6f2d50350) · [Reviewed postings](https://github.com/mattmuldoon48/structured-eval-job-postings/tree/aa308f4c7b4c546779330d4814d5e547e265d540)

The posting snapshots frozen December 8 contain 12 employer requirements obtained through Praxy, 96 NYC vacancies 48 USAJOBS announcements and 35 employer-authored workplace policies from 16 employers. The archive gives the study protocol and source links. Applicant histories were written for the study. [NYC postings](https://data.cityofnewyork.us/City-Government/Jobs-NYC-Postings/kpav-sd4t) · [USAJOBS archive](https://developer.usajobs.gov/api-reference/get-api-historicjoa) · [Study dataset](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data)

The work-location replay compares recorded choices on a policy excerpt and an unrelated excerpt from the same vacancy. Across 35 listings, the seed-1701 workplace adapter completed 30 pairs, Jev 34, and a fixed text rule 33. All 35 intentionally insufficient excerpts prompted the adapter to ask the employer. [Workplace evidence replay](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence#workplace)
