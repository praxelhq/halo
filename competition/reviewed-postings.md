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
| Muse with outcome-only GRPO | 35 | 10 | 8 | 17 | 23 | 76 |
| Muse with outcome and White Circle policy GRPO | 36 | 11 | 8 | 17 | 21 | 77 |
| Native MetaEncoder v1 | 29 | 11 | 3 | 15 | 31 | 63 |
| TypeSafe Jev | 55 | 17 | 21 | 17 | 3 | 118 |
| Gemini Decision | 58 | 18 | 20 | 20 | 1 | 118 |
| OpenAI Decisions | 48 | 14 | 19 | 15 | 7 | 108 |
| Perplexity Decider | 53 | 17 | 21 | 15 | 5 | 117 |

The selected adapter gained two answers over base Muse, or 3.17 percentage points. The 95% paired interval across postings was 0.00 to +7.94 points. It asked the employer on 9 of the 31 unspecified fields, compared with 7 for base and 30 for Gemini. Its highest field accuracy was on numerical experience thresholds. [Machine-readable counts and intervals](../decision_bench/results/hiring/reviewed/summary.json)

## Additional API comparison

The primary comparison used single-letter choice keys with the action name in the description. After seeing the primary results, we specified a second pass over the same 192 questions for all four hosted APIs and native MetaEncoder. Supply the caller's semantic keys directly with the original descriptions. Hold the ordering, questions, model IDs and gold labels fixed. Report both encodings on the same official test split, regardless of which scores higher. This checks whether the wrapper convention changes competitor rankings. The local Muse adapter always uses single-token internal choices.
