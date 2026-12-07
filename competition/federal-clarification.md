# Fresh test of employer clarification

Freeze the eight employer-question multipliers from the reviewed-posting experiment before running any model on this source. Use 8 for base Muse and native MetaEncoder, 64 for each adapter, 2 for OpenAI and 1 for Jev, Gemini and Perplexity. Retain all eight original predictions alongside the calibrated decisions. Do not fit on this dataset.

The USAJOBS historic announcements API supplied public employer metadata for openings announced November 2–6, 2026. We retrieved the first three pages on December 8 IST and selected from 1,500 distinct announcements. This snapshot includes 48 announcements from 33 agency codes, with at most four per agency. The six strata comprise eight yes and eight no answers for each of three employment terms. The questions concern full-time status, occasional travel, and whether starting annual pay reaches $75,000. The raw source had little variation in relocation or telework flags. Those fields were excluded before any model ran. [USAJOBS field definitions](https://developer.usajobs.gov/api-reference/get-api-historicjoa) · [Public data terms](https://developer.usajobs.gov/guides/terms-of-service)

Each hiring question appears twice. One excerpt includes the relevant employer field. In the paired excerpt a different true job term occupies that line. Both excerpts contain the same job title, agency, number of fields and action order. The correct action on the second excerpt is to ask the employer for the omitted term. This is deliberate removal of evidence from a real posting. It measures sensitivity to that removal. It cannot establish how often an employer omits information from the full announcement.

The primary outcome is the number of postings for which the model both answers the visible term correctly and requests the missing term after removal (out of 48). Also report correct actions out of 96, unsupported guesses after removal and unnecessary employer requests on visible terms. Compare each calibrated model with its own original predictions. Count incomplete calls in the denominator and show coverage. Use identical states and action menus for all systems. The test is independent of the anchor posting set and the curriculum selection. USAJOBS and OPM have no affiliation with this study.

Build the fixed cases using `python decision_bench/hiring/federal.py /tmp/federal.jsonl`. Their SHA-256 is `31ee5af4a40606dbdb07a3379338ff762656336dc06f446e56de9b4730e145aa`. Each case links to its source announcement. [Frozen fields](../decision_bench/hiring/federal-postings.tsv) · [Calibration study](reviewed-postings.md)

| Hosted comparator with frozen calibration | Both actions correct / 48 | Correct / 96 | Guesses after removal / 48 | Unnecessary requests / 48 |
|---|---:|---:|---:|---:|
| TypeSafe Jev | 42 | 90 | 6 | 0 |
| Gemini Decision | 33 | 81 | 15 | 0 |
| OpenAI Decisions | 33 | 81 | 13 | 2 |
| Perplexity Decider | 35 | 83 | 13 | 0 |

All 384 hosted calls returned. These are comparator results. Muse and native MetaEncoder results are pending. [Results with and without calibration](../decision_bench/results/hiring/federal/summary.json)
