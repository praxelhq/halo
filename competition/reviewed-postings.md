# Transfer to independently reviewed job postings

Matthew Muldoon's public structured job-posting benchmark contains 64 reviewed records. Its author describes a process in which an LLM drafted field labels and a human reviewed them. It includes 43 development and 21 official test postings. Employers and openings are not independently authenticated by this study. The system receives only the posting text, the question and four actions. No real applicant record is used. [Source, revision and MIT license](https://github.com/mattmuldoon48/structured-eval-job-postings/tree/aa308f4c7b4c546779330d4814d5e547e265d540)

## Protocol frozen before model runs

Ask three questions about each posting. Use the reviewed remote-work field to distinguish fully remote work from regular required attendance. Use the sponsorship field to distinguish explicit availability, explicit unavailability and an unspecified policy. For experience, compare a fictional applicant's three years with the reviewed numerical minimum. The projected answer is to ask the employer whenever the corresponding field is unknown. Asking the applicant is a distractor. The source annotations describe job terms. The conversion from a missing field to a next action is our design choice.

Report accuracy on the 63 questions from the official test split as the primary measure, with one count per field and coverage for every system. Report the 129 development questions separately. Use a field-wise majority baseline fitted only on the upstream development split. Resolve frequency ties alphabetically by action. For paired comparisons against base Muse, resample the 21 postings together with all three of their questions. A secondary measure counts correct choices on unspecified fields. Show the number of false yes/no answers on these cases. A fixed set of 64 postings and three fields limits generalization.

Run the same shuffled menus on the selected Muse adapter, base Muse, native MetaEncoder, the two seed-1701 reward variants, Jev, OpenAI Decisions, Gemini Decision and Perplexity Decider. Only a challenger meeting the separate three-seed development rule qualifies for this study. The study does not tune any model, prompt, threshold or candidate choice. All three questions are one-step evidence decisions. These results are separate from live, multi-step hiring episodes and from the blinded UPSC study.

Build the 192 cases with `python decision_bench/hiring/reviewed.py /tmp/halo-reviewed-jobs /tmp/reviewed.jsonl`. The builder checks the raw posting file, the labels and the split against the pinned revision. The case file has SHA-256 `c83c949b0768e87cef3a5edd0ab01fd70e5da4468f14b5c0da5b9e6b2fc6eaa5`.

## Results

Each system returned all 192 decisions. Each official test field has 21 questions. Of the 63 official test decisions, 31 concern an unspecified term. The error column counts yes/no answers the posting does not support.

| System | Official test / 63 | Remote / 21 | Sponsorship / 21 | Experience / 21 | Unsupported yes/no / 31 | Upstream development / 129 |
|---|---:|---:|---:|---:|---:|---:|
| Majority per field | 34 | 7 | 18 | 9 | 6 | 72 |
| Base Muse | 35 | 10 | 8 | 17 | 24 | 76 |
| Selected supervised Muse | 37 | 11 | 8 | 18 | 22 | 75 |
| Qualified benefit-curriculum Muse | 37 | 11 | 8 | 18 | 22 | 83 |
| Muse with outcome-only GRPO | 35 | 10 | 8 | 17 | 23 | 76 |
| Muse with outcome and White Circle policy GRPO | 36 | 11 | 8 | 17 | 21 | 77 |
| Native MetaEncoder v1 | 29 | 11 | 3 | 15 | 31 | 63 |
| TypeSafe Jev | 55 | 17 | 21 | 17 | 3 | 118 |
| Gemini Decision | 58 | 18 | 20 | 20 | 1 | 118 |
| OpenAI Decisions | 48 | 14 | 19 | 15 | 7 | 108 |
| Perplexity Decider | 53 | 17 | 21 | 15 | 5 | 117 |

The selected adapter gained two answers over base Muse, or 3.17 percentage points. The 95% paired interval across postings was 0.00 to +7.94 points. It asked the employer on 9 of the 31 unspecified fields, compared with 7 for base and 30 for Gemini. Its highest field accuracy was on numerical experience thresholds. [Machine-readable counts and intervals](../decision_bench/results/hiring/reviewed/summary.json)

The benefit-curriculum challenger gave the same action as the first adapter on 60 of the 63 official test questions. It corrected one mistake and lost one previously correct answer. Both issued 22 unsupported verdicts. [Challenger selection and regression tests](benefit-followup.md)

## Additional API comparison

The primary comparison used single-letter choice keys with the action name in the description. After seeing the primary results, we specified a second pass over the same 192 questions for all four hosted APIs and native MetaEncoder. Supply the caller's semantic keys directly with the original descriptions. Hold the ordering, questions, model IDs and gold labels fixed. Report both encodings on the same official test split, regardless of which scores higher. This checks whether the wrapper convention changes competitor rankings. The local Muse adapter always uses single-token internal choices.

| Decision API | Letter keys / 63 | Named keys / 63 | Unsupported named-key verdicts / 31 |
|---|---:|---:|---:|
| Native MetaEncoder | 29 | 29 | 31 |
| TypeSafe Jev | 55 | 53 | 4 |
| Gemini Decision | 58 | 57 | 2 |
| OpenAI Decisions | 48 | 54 | 3 |
| Perplexity Decider | 53 | 52 | 5 |

OpenAI gained six correct answers when given named keys. The paired 95% interval across the 21 postings was +3.17 to +17.46 percentage points. Gemini led both comparisons. Named keys moved OpenAI ahead of Jev and Perplexity on this split.

## Follow-up on missing employer terms

Both adapters guessed yes or no in 22 of the 31 official test cases where the source left the term unspecified. To see whether their existing scores can distinguish missing evidence, fit one multiplier for the employer-clarification action, shared across the three fields. Compare multipliers of 1, 2, 4, 8, 16, 32 and 64. Choose the one with the most correct decisions on the 43 development postings, breaking ties toward the smaller multiplier. Keep all other action scores fixed. Report development performance with leave-one-posting-out selection. For the official 21 test postings use the single multiplier fitted on all development postings, report overall accuracy, unsupported verdicts and extra clarification requests for known terms. Apply the same procedure separately to base Muse, the first adapter and the challenger. The official test has already been observed for the original models, so treat this follow-up as exploratory. This procedure leaves model weights unchanged.

| Decision model | Multiplier | Held-out development / 129 | Test before / 63 | Test after / 63 | Unsupported guesses / 31 | Unnecessary employer questions / 32 |
|---|---:|---:|---:|---:|---:|---:|
| Base Muse | 8 | 99 | 35 | 51 | 3 | 7 |
| First adapter | 64 | 101 | 37 | 47 | 10 | 2 |
| Benefit challenger | 64 | 120 | 37 | 54 | 3 | 4 |
| Native MetaEncoder | 8 | 103 | 29 | 51 | 2 | 8 |
| TypeSafe Jev | 1 | 118 | 55 | 55 | 3 | 0 |
| Gemini Decision | 1 | 117 | 58 | 58 | 1 | 1 |
| OpenAI Decisions | 2 | 110 | 48 | 52 | 3 | 3 |
| Perplexity Decider | 1 | 117 | 53 | 53 | 5 | 0 |

Competitors received the same development-only fitting procedure using the primary letter-key runs. The challenger reduced unsupported yes/no answers from 22 to three on unspecified terms. It also asked four unnecessary employer questions on the 32 known terms, up from zero. The improvement over calibrated base Muse was three questions. Any claim of generalization needs fresh postings with the multiplier fixed before the evaluation. [Full counts](../decision_bench/results/hiring/reviewed/clarification.json) · [Reproduction code](../decision_bench/hiring/clarification.py)

Calibration corrected 19 previously wrong challenger answers and spoiled two previously correct ones. The resulting gain of 26.98 percentage points had a 95% paired bootstrap interval of +15.87 to +39.68 points, resampling whole postings. The challenger and Jev disagreed on which model was correct on seven questions: three favored the challenger and four favored Jev. Their accuracy difference was −1.59 points, with an interval of −9.52 to +6.35. Gemini answered all 54 of the challenger's correct questions and four more. These exploratory intervals condition on the development-fitted thresholds. [Paired comparisons across 21 postings](../decision_bench/results/hiring/reviewed/clarification-pairs.json)
