# Prospective hiring transfer test

The December 8 checkpoint showed improvement on ShARC and a loss of three supported final answers on the Praxy complete-evidence cases. The next question is whether a fixed adapter can distinguish an essential missing fact from a missing fact that cannot change the answer. All model weights and policy rewards were fixed before this study. This set is evaluation-only. No choice of checkpoint, thresholds or prompts will use its labels or outputs.

Use 96 external vacancy IDs from the City of New York’s Jobs NYC Postings dataset, restricting eligibility to records with a positive proposed pay ceiling, an explicit pay frequency, and an explicit full-time or part-time classification. Sample without replacement by seeded hash with an agency cap. Store only public posting ID, agency, title, compensation ceiling, frequency, and hours classification. Generate fictional minimum pay and acceptable hours in the same units. The question concerns the possibility of meeting both preferences within the posted range. A visible contradiction settles the answer even if another preference remains missing. This does not assess an applicant’s qualifications.

For each vacancy run four cases with fixed tool observations: both records available, missing vacancy terms, missing applicant preferences, and partially known preferences. Within the partial cases, balance known decisive contradictions and cases that really require clarification. Balance positive and negative results where the design permits it. Limit the model to three actions. Report the supported terminal answer, correct first action, and subset results, with the number of employers and postings. Report all designated systems: untuned Muse, selected SFT seed 1701, outcome-only and policy-plus-outcome GRPO, four hosted decision endpoints, and native MetaEncoder. Use a simple visible-evidence baseline and an oracle to check the simulator. Repeated variants within a vacancy and vacancies within an agency are correlated. [City of New York, Jobs NYC Postings](https://data.cityofnewyork.us/City-Government/Jobs-NYC-Postings/kpav-sd4t)

## Results on the frozen test

The 96 postings span 32 agencies. The table counts cases. The last two columns show supported final answers on the partially known preference cases. In the first subset, incompatible hours settle the answer. In the second, the hours work and the model needs to ask about pay.

| System | Correct first action / 384 | Supported final / 384 | Incompatible hours / 48 | Missing pay matters / 48 |
|---|---:|---:|---:|---:|
| Base Muse Glimmer | 273 | 292 | 48 | 0 |
| Selected supervised Muse adapter | 351 | 351 | 48 | 15 |
| Muse with outcome-only GRPO | 281 | 318 | 48 | 0 |
| Muse with outcome and White Circle policy GRPO | 266 | 304 | 48 | 0 |
| Native MetaEncoder v1 | 376 | 376 | 48 | 47 |
| TypeSafe Jev 1.14 | 384 | 384 | 48 | 48 |
| Gemini Decision 1 | 379 | 383 | 48 | 48 |
| OpenAI GPT-6 Luna Decisions | 322 | 364 | 48 | 44 |
| Perplexity Decider 1.3 | 383 | 383 | 48 | 48 |
| Hand-written rule that requests every missing input | 336 | 384 | 48 | 48 |
| Oracle with access to the scenario labels | 384 | 384 | 48 | 48 |

The selected adapter gained 59 supported answers over base Muse, or 15.36 percentage points. The paired 95% interval from resampling the 32 agencies was +13.03 to +18.07 points. Its 33 misses were premature answers with matching hours and unresolved pay. The hand-written rule answered every case correctly after gathering both records, but asked the applicant 48 unnecessary questions. Jev answered all 384 cases with the correct first action.

The public vacancies supply the job terms. Applicant preferences and wording come from a fixed generator. Performance on these templates leaves open how models handle novel wording or ambiguous vacancy terms. [All subset scores and intervals](../decision_bench/results/hiring/nyc/summary.json)

