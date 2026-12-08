# Fresh test of employer clarification

Freeze the eight employer-question multipliers from the reviewed-posting experiment before running any model on this source. Use 8 for base Muse and native MetaEncoder, 64 for each adapter, 2 for OpenAI and 1 for Jev, Gemini and Perplexity. Retain all eight original predictions alongside the calibrated decisions. Do not fit on this dataset.

The USAJOBS historic announcements API supplied public employer metadata for openings announced November 2–6, 2026. We retrieved the first three pages on December 8 IST and selected from 1,500 distinct announcements. This snapshot includes 48 announcements from 33 agency codes, with at most four per agency. The six strata comprise eight yes and eight no answers for each of three employment terms. The questions concern full-time status, occasional travel, and whether starting annual pay reaches $75,000. The raw source had little variation in relocation or telework flags. Those fields were excluded before any model ran. [USAJOBS field definitions](https://developer.usajobs.gov/api-reference/get-api-historicjoa) · [Public data terms](https://developer.usajobs.gov/guides/terms-of-service)

Each hiring question appears twice. One excerpt includes the relevant employer field. In the paired excerpt a different true job term occupies that line. Both excerpts contain the same job title, agency, number of fields and action order. The correct action on the second excerpt is to ask the employer for the omitted term. This is deliberate removal of evidence from a real posting. It measures sensitivity to that removal. It cannot establish how often an employer omits information from the full announcement.

The primary outcome is the number of postings for which the model both answers the visible term correctly and requests the missing term after removal (out of 48). Also report correct actions out of 96, unsupported guesses after removal and unnecessary employer requests on visible terms. Compare each calibrated model with its own original predictions. Count incomplete calls in the denominator and show coverage. Use identical states and action menus for all systems. The test is independent of the anchor posting set and the curriculum selection. USAJOBS and OPM have no affiliation with this study.

Build the fixed cases using `python decision_bench/hiring/federal.py /tmp/federal.jsonl`. Their SHA-256 is `31ee5af4a40606dbdb07a3379338ff762656336dc06f446e56de9b4730e145aa`. Each case links to its source announcement. [Frozen fields](../decision_bench/hiring/federal-postings.tsv) · [Calibration study](reviewed-postings.md)

| Model with frozen calibration | Both actions correct / 48 | Correct / 96 | Guesses after removal / 48 | Unnecessary requests / 48 |
|---|---:|---:|---:|---:|
| Base Muse | 38 | 86 | 5 | 5 |
| Selected supervised Muse | 42 | 90 | 6 | 0 |
| Benefit-curriculum Muse | 48 | 96 | 0 | 0 |
| Native MetaEncoder | 23 | 69 | 21 | 6 |
| TypeSafe Jev | 42 | 90 | 6 | 0 |
| Gemini Decision | 33 | 81 | 15 | 0 |
| OpenAI Decisions | 33 | 81 | 13 | 2 |
| Perplexity Decider | 35 | 83 | 13 | 0 |

All eight models returned all 96 decisions. Before calibration, the challenger got 29 pairs right. It answered every visible question correctly and guessed on 19 of the withheld terms. The employer-question multiplier fitted on a different source corrected those 19 guesses, with no unnecessary clarification requests on visible terms. Jev's six missed pairs were all guesses on withheld terms. [Results with and without calibration](../decision_bench/results/hiring/federal/summary.json)

As a diagnostic after the model runs, we wrote a rule that reads only the question and the visible field names and values. It also answered all 48 pairs correctly. These excerpts have standardized labels and three question types. The independently reviewed job descriptions remain the more difficult comparison for understanding free text. [Field-rule implementation](../decision_bench/hiring/federal_report.py) · [Free-text comparison](reviewed-postings.md)

## Follow-up on choice order

After observing the original comparison, freeze this follow-up before the extra model calls. Rotate the four choices by one, two and three positions for each pair, preserving the words, the original questions, the weights and all eight clarification multipliers. Combine these calls with the original order. For each system report its complete pairs at each rotation and the number of postings it answers correctly in both views under all four orders. Each posting still counts once in the latter measure. Missing responses count as failures. Use these results to describe sensitivity to presentation order.

| System | Original | Rotate 1 | Rotate 2 | Rotate 3 | Correct in every order / 48 |
|---|---:|---:|---:|---:|---:|
| Base Muse | 38 | 37 | 37 | 32 | 23 |
| Selected supervised Muse | 42 | 43 | 43 | 43 | 34 |
| Benefit-curriculum Muse | 48 | 46 | 45 | 48 | 44 |
| Native MetaEncoder | 23 | 25 | 27 | 27 | 13 |
| TypeSafe Jev | 42 | 42 | 46 | 42 | 37 |
| Gemini Decision | 33 | 37 | 35 | 36 | 31 |
| OpenAI Decisions | 33 | 36 | 37 | 40 | 30 |
| Perplexity Decider | 35 | 34 | 37 | 36 | 31 |

All 2,304 additional decisions returned. Four postings exposed an order-sensitive error for the challenger. Jev scored one more complete pair in the second rotation. Across all four orders the challenger answered 44 postings consistently, compared with 37 for Jev. The 48 pairs are distinct. Two individual question and excerpt combinations recur across postings. [Per-rotation decisions and error counts](../decision_bench/results/hiring/federal/menu-order.json)

Nine postings were consistently correct only for the challenger, and two only for Jev. Their paired difference was +14.58 percentage points. An exploratory 95% bootstrap interval was +4.08 to +26.32 points from 2,000 draws resampling the 33 agencies with all their postings. Each posting contributes one outcome across both views and all four orders. The interval describes variation across agencies in this sample of three standardized fields. [Paired comparisons with all seven models](../decision_bench/results/hiring/federal/menu-order.json)
