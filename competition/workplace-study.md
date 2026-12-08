# Workplace evidence in job postings

The earlier reviewed-posting test exposed six work-location errors. It is discovery data for this experiment. Freeze one new seed-1701 adapter before a prospective test on employer-authored snippets from other employers. The training run replaces 256 ShARC rows in the previous 2,048-example benefit curriculum at deterministic positions. Replacements are 129 questions from all 43 upstream development postings and 127 synthetic workplace cases. Keep the 256 benefit rows, all other training slots and Halo settings fixed. The new training input SHA-256 is `4066160d7b6f37d4838b4bbdc5012ba1c9e7f21121d888269dc14f038d12b442`.

Use a single common question about routine workplace attendance in the hiring region. For each new posting, use one short source passage explicitly addressing work location and one passage from that posting that does not settle it. Confirm the visible passage agrees with the employer's published workplace category. Exclude employers appearing in the upstream reviewed corpus and deduplicate normalized evidence passages. Record sources and freeze cases before inference. Labels reflect the excerpt shown. They are not human-review results. The separate 60-case UPSC packet remains held back for the two independent reviewers.

The primary measure is the number of postings for which the system both correctly answers the supported question and asks the employer about the unsupported one. Report unsupported yes/no answers, needless clarification, all case counts, a text-rule comparator and results grouped by employer. Evaluate the new adapter with raw scores as primary. Also disclose the previously fixed 64-fold clarification multiplier as a sensitivity check. Compare raw and previously calibrated base Muse, the designated adapter, the benefit adapter, native MetaEncoder, Jev, Gemini, OpenAI and Perplexity on identical questions. Retain every result, including regressions. Do not promote a new model on this sample alone. Track old ShARC and benefit counts as regressions.

The frozen sample contains 35 public listings from 16 employers, retrieved on December 8 through [Ashby's public posting API](https://developers.ashbyhq.com/docs/public-job-posting-api). Each listing contributes two exact excerpts. Seven withheld excerpts contain potential distractions such as a home office stipend, commuter benefits, distributed systems or remote IT support. No employer name from the sample occurs in the earlier reviewed corpus. Organizers can audit the literal excerpts, employer categories and individual posting URLs in [worksite.tsv](../decision_bench/hiring/worksite.tsv). Selection required unambiguous evidence and excluded repeated normalized evidence text. This convenience sample favors technology employers with explicit workplace policies. It cannot estimate how often uncertainty occurs in general job searches.

The 70 serialized cases have SHA-256 `20335e7ee91614740c279f27af77f2e9d5ec8f67c9b8cf4a4dafdb0c4d981530`. Commit `0929d05c` froze the cases and text rule before inference. As additional diagnostics, replay the new adapter on the earlier reviewed examples and federal fields. These previously examined sets cannot independently confirm a model choice.

After the seed-1701 primary result of 30/35 pairs, register two repeat fits at seeds 1702 and 1703. Keep the exact training file, configuration, worksite cases and raw action selection. Report every repeat alongside seed 1701, including ShARC and benefit counts. These repetitions measure training-seed variation on the same employers. They add no independent test employers and do not change the designated submission.

## Results on employer excerpts

The new adapter answered 30 of the 35 explicit policies correctly and referred all 35 insufficient excerpts to the employer. Its five errors were unnecessary requests for information. For example, it understood a Vanta role that required three days a week in London and deferred on the same role's commuter benefit. In another Vanta listing, the sentence naming the three standard office days also triggered a referral. Jev answered that second question correctly.

| Model | Pairs, raw /35 | Pairs, specified policy /35 | Actions correct /70 | Unsupported yes/no /35 withheld | Unnecessary referrals /35 visible |
|---|---:|---:|---:|---:|---:|
| Muse workplace adapter | 30 | 30 | 65 | 0 | 5 |
| Base Muse | 4 | 18 | 53 | 3 | 14 |
| Designated Muse adapter | 18 | 26 | 61 | 3 | 3 |
| Benefit Muse adapter | 20 | 22 | 57 | 0 | 12 |
| Native MetaEncoder | 0 | 16 | 48 | 5 | 14 |
| TypeSafe Jev | 34 | 34 | 69 | 0 | 1 |
| Gemini Decision | 32 | 32 | 67 | 3 | 0 |
| OpenAI Decisions | 23 | 24 | 55 | 4 | 11 |
| Perplexity Decider | 32 | 32 | 67 | 1 | 0 |
| Frozen text rule | 33 | 33 | 67 | 2 | 1 |

The last three columns use the specified operating policy. Applying the old 64-fold clarification weight to the new adapter reduced it to 17 complete pairs and 52 correct actions. Its referrals on explicit policies increased from five to 18. We did not refit the weight on these examples.

For the primary seed, the advantage over calibrated base Muse was 34.3 percentage points on complete pairs. A paired bootstrap resampling the 16 employers gave a 95% interval of +22.6 to +46.7 points. The corresponding comparison with the designated adapter was +11.4 points (−3.9 to +26.2), and with Jev it was −11.4 points (−23.5 to −2.6). Employer selection and analyst judgment about which excerpts resolved the question limit generalization. The language rules scored strongly on this curated task.

On the earlier reviewed test, workplace Muse scored 58/63 with raw choices, including 18/21 work-location questions. Base Muse scored 35/63 raw, including 10/21 work-location questions, and 51/63 with its frozen calibration. Gemini scored 58/63 and Jev 55/63. We used earlier errors on these test postings to motivate the curriculum. On the previous federal sample, raw workplace Muse scored 95/96 actions, compared with 71 raw and 86 calibrated for base. The 64-fold multiplier lowered the new adapter to 49/63 reviewed questions and 89/96 federal decisions. On ShARC the new adapter scored 126/160, and on development benefit cases it scored 123/128. Base scores were 113/160 and 94/128, respectively.

## Training repeats

| Seed | Complete work-location pairs /35 | Unsupported yes/no /35 withheld | Unnecessary referrals /35 visible | ShARC /160 | Benefit development /128 |
|---|---:|---:|---:|---:|---:|
| 1701, primary | 30 | 0 | 5 | 126 | 123 |
| 1702 | 32 | 1 | 2 | 126 | 123 |
| 1703 | 30 | 1 | 4 | 126 | 118 |

All three weights got the same 28 posting pairs right. Both repeats made one unsupported guess. Comparing all 70 complete excerpt strings against the 2,048 normalized training prompts found zero exact phrase matches. The runs shared the same training input hash and one-epoch configuration. The trainer reserved 2.5% of the input and reported 1,996 training examples and 125 optimizer steps per fit. [Per-seed counts and case-level results](../decision_bench/results/hiring/worksite-study.json)

## Reproduction

Rebuild the cases with `python decision_bench/hiring/worksite.py worksite.jsonl`. Rebuild the adapter with `python decision_bench/hiring/retrain.py workplace /tmp/halo-workplace --seed 1701` in the Halo Blackwell image. The training command downloads the pinned previous curriculum and the upstream reviewed source, verifies their checksums, and rebuilds the exact 2,048-row input. The reviewed source's development rows may also be used for diagnostics. Its test rows never enter training.

From the repository root, run `python decision_bench/hiring/worksite_report.py decision_bench/results/hiring /tmp/worksite.json` to reproduce the primary table and employer-clustered intervals from archived decisions. Add `--data <prepared-case-directory> --repeats` to reproduce the regression and training-seed counters. The 280 new hosted decisions cost $0.003838562 in OpenRouter receipts.

The primary workplace weights have SHA-256 `870d0c69bbdf6b1bc603ced922072882866d03e7828c9585c5f25035623ceead`. The Hub verified the weight size and hash. The archived report, source passages and per-case results are available at a pinned dataset revision. [Seed-1701 adapter](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/72d7ab99293e21faf138c876b915b8d889f3ad9f/variants/workplace-1701) · [Study and evidence](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data/blob/b5585ec402f167c942d1148696d46380261aac12/workplace-study.md)
