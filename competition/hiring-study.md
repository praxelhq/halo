# Hiring evidence study

The candidate-facing task is to answer a question about one employment condition, check the relevant vacancy document, or ask the applicant for a missing fact. A correct guess before evidence is available counts as an unsupported answer. Each tool action returns a fixed response. A model gets at most three actions. The engine records its first action, final answer, supporting evidence, premature decisions and unnecessary follow-up questions.

## Data and evaluation

- ShARC is the independently labeled decision test. We map the authors’ free-text follow-up answers to the action “inquire” and keep their yes, no and irrelevant classes. The checksum-pinned archive is from Saeidi et al., distributed under CC BY-SA 3.0. We sample exactly 128 training, 16 development and 40 test cases per class. Documents that recur verbatim after normalization across official splits are removed. The balanced sample tests decision routing; it does not evaluate the wording of a generated question. Public pretraining exposure is unknown. [ShARC](https://sharc-data.github.io/data.html)
- Moritz Kremb’s MIT-licensed Jev recruiting screener supplies 45 labeled fictional applications across three roles. We remove the synthetic profile and IDs from the requests, present the role and application in one request and score against the original three disposition labels. This comparison measures a common one-call protocol. The upstream multi-component screener tuned thresholds on these examples. [Pinned demo](https://github.com/moritzkremb/jev-recruiting-screener/tree/4e15266819dbe3238bde58d5da20add6f2d50350)
- The Praxy transfer test uses 12 real India job listings from the production jobs database, accessed read-only on December 8, 2026 IST. Each numerical threshold was checked against its stored listing excerpt. The reusable input contains only the employer, role, paraphrased experience requirement and source URL. The candidate statements are fictional. The 36 episodes are three related variants per employer, with exact numerical outcomes. These are posting-snapshot facts. No candidate records are required. In a separate 104-row sample of India listings marked open and feed-visible, 72 had a populated minimum-experience field, one had a salary floor and one had a populated sponsorship field. The sample is exploratory and uses database page sampling.
- The UPSC pilot contains 60 cases from 20 vacancy notices across two advertisement PDFs. Each vacancy has a complete-information, source-lookup and applicant-clarification case. Only the specified criterion is assessed. Official notices establish the requirement and synthetic applicant facts determine the case outcome. Blinded human annotation is pending. Keep this set out of training and withhold model evaluation until review. [2025 advertisement](https://www.upsc.gov.in/uploads/2026/05/AdvtNo-12-2025-Engl-220825.pdf) · [2026 advertisement](https://www.upsc.gov.in/uploads/2026/07/AdvtNo-06-2026-Engl-120626-1.pdf)
- WANLI provides a general inference regression check on the same pinned 90 examples as the original pilot, under CC BY 4.0. [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI)

## Training and comparisons

Meta Muse Glimmer 30B uses Halo SFT, rank-16 LoRA, one epoch, sequence length 1024, batch size two, accumulation eight and learning rate 0.00006. The source checkpoint is revision 1297fd7dfeac4598948a5d15886968435c81c2b7. The first condition uses 512 ShARC examples. The size-matched condition uses 384 ShARC examples and 128 fictional examples about requisition terms. Both use seeds 1701, 1702 and 1703. Report all seeds. Select between curricula using mean ShARC development accuracy. For a hosted checkpoint from the selected curriculum use the first seed, 1701. Report test and occupational-transfer measures separately. Independent human review is relevant only to the newly authored UPSC cases.

Each hosted model gets the same state and options through OpenRouter’s Decisions API. The comparison includes TypeSafe Jev, Gemini Decision, OpenAI GPT-6 Luna Decisions and Perplexity Decider. The source checkpoint and adapter use the same shuffled menus and choose among single-token labels. Provider errors count against coverage. Employer-grouped results matter because the same requirement appears in multiple episodes.

The two 512-example curricula are the primary comparison. A follow-up uses 1,792 ShARC training items plus 256 fictional hiring states, including states reached after a clarification. Evaluate all three seeds. Promote it over the primary winner only if its mean ShARC development accuracy is strictly higher. The final confirmation set has 320 questions sampled by hash from new rules, with at most four questions per rule. Its SHA-256 is `3de5cb8cfd05ef55d49280e8f8b3822ac11d6f4cf084da2f069ebbd0c7ebe115`. Keep model selection independent of those results. The primary Praxy task is a small diagnostic with related cases per employer.

The additional offline GRPO experiment uses five possible actions per fictional state, enumerated before optimization. The control receives credit for a correct terminal verdict or a request that leaves enough evidence to reach the right verdict. The treatment averages that reward and White Circle’s policy verdicts on the proposed action. Match the starting checkpoint, choices, seed and budget. Keep the policy scorer independent of reported benchmark labels. The matched treatment requires actual scorer coverage on every action.

A rule-text overlap check compared the 550 distinct ShARC training rules with the development, test and confirmation rules. No evaluation rule shared 80% of its combined distinct five-word sequences with a training rule. Two main-test rules exceeded 50%. Removing those two cases gave 111/158 for base and 125/158 for the selected adapter, preserving the 14-answer gain. The comparison covers the supervised training inputs. [Overlap counts and method](../decision_bench/results/hiring/sharc-rule-overlap.json)

## Reproduce

Run these from the repository root in the competition image with an output directory outside the checkout.

```bash
DATA=/tmp/halo-hiring-data
python decision_bench/hiring/data.py "$DATA"
python decision_bench/hiring/curriculum.py "$DATA/sharc-train.jsonl" "$DATA/mixed"
python decision_bench/hiring/jev_fixture.py /tmp/halo-jev-demo.tar.gz "$DATA/jev-fixture.jsonl"
python decision_bench/hiring/study.py train /tmp/halo-hiring-sharc-1701 "$DATA" 1701 "$DATA/sharc-dev.jsonl" "$DATA/sharc-test.jsonl"
python decision_bench/hiring/score.py /tmp/halo-hiring-sharc-1701/trained.jsonl "$DATA/sharc-dev.jsonl" "$DATA/sharc-test.jsonl"
python decision_bench/hiring/play.py praxy /tmp/halo-hiring-praxy --checkpoint "$BASE_CHECKPOINT" --adapter /tmp/halo-hiring-sharc-1701/adapter
python decision_bench/hiring/score.py /tmp/halo-hiring-praxy/trained.jsonl --episodes praxy
```

To run the second condition pass `"$DATA/mixed"` as the training directory with the same evaluation files. The optional Modal launcher uses the official Halo Blackwell image, a cached public model, the client pinned to 1.7.0 and `MODAL_IMAGE_BUILDER_VERSION=2025.06`. Remote inference and OpenRouter are optional for reproducing local model accuracy.

We tested the manifest command in the official image using two clean archives and a prepopulated offline cache. It returned 113/160 for the organizer's original checkout in three runs and 127/160 for the entry in three runs. First-run time was 141 seconds. The benchmark unit tests passed on the host and in the image. The upstream CPU convention suite in Modal had 25 failures and 19 errors on the original checkout and 26 failures and 19 errors on the entry snapshot. The extra numerical assertion also failed in three isolated runs on each checkout. Common failures included the sandbox's TCP port range and unavailable process-accounting interfaces. [Manifest replay receipts](../decision_bench/results/hiring/manifest-replays.json)

After integrating the blinded vacancy review, we repeated the CPU convention suite in the official image on the organizer's original checkout (`e29d6fc1`) and the entry (`cccb7883`). Both runs had 723 passes, four skips, and the same 26 failed tests and 19 errors by test ID. The entry also passed all 13 benchmark-specific tests, including scoring against reviewer labels that overturn the generated answers.

## Results

The larger curriculum won the prespecified development comparison. Across the same three seeds the development counts summed to 156 for the 2,048-example curriculum, 154 for the 512-example mixture and 145 for ShARC alone. We kept the designated first seed for release. On the balanced test it gained 14 correct decisions over base. The paired, rule-grouped bootstrap interval for the accuracy gain was +1.92 to +15.43 percentage points. On the independently frozen set it gained 45 correct decisions. The corresponding interval was +8.77 to +19.46 points across 115 rule groups. Both intervals use 2,000 paired bootstrap draws with seed 1208. The subject matter of ShARC extends beyond employment.

| System | Balanced ShARC / 160 | Frozen ShARC / 320 | Fictional recruiting fixture / 45 | Praxy first action / 36 | Praxy supported final / 36 |
|---|---:|---:|---:|---:|---:|
| Base Muse Glimmer | 113 | 196 | 34 | 31 | 30 |
| Selected supervised adapter | 127 | 241 | 35 | 33 | 27 |
| MetaEncoder v1 | 114 | 236 | 21 | 11 | 11 |
| TypeSafe Jev 1.14 | 124 | 238 | 37 | 31 | 24 |
| Gemini Decision 1 | 120 | 225 | 37 | 34 | 32 |
| OpenAI GPT-6 Luna Decisions | 119 | 218 | 36 | 34 | 34 |
| Perplexity Decider 1.3 | 125 | 250 | 33 | 33 | 31 |
| Muse with outcome-only GRPO | 117 | 218 | 33 | 35 | 32 |
| Muse with outcome and White Circle policy GRPO | 117 | 223 | 33 | 35 | 32 |

Meta already offers a general Jev-compatible decision method in MetaEncoder v1. We ran its native wrapper at revision `7615b21aee6eee8838a4682a6346613f088257a1` with the same letter-coded choices and descriptions sent to the hosted APIs. These counts describe this exact protocol. The contribution here is a post-training comparison on evidence acquisition, including the cost of calling the wrong source and the effect of a subsequent clarification. [MetaEncoder model card](https://huggingface.co/facebook/meta-encoder-v1)

| Supervised curriculum | Development / 64 | Balanced test / 160 | WANLI / 90 |
|---|---|---|---|
| Base | 48 | 113 | 66 |
| 512 ShARC | 48, 49, 48 | 126, 119, 122 | 64, 66, 68 |
| 512 mixed | 55, 51, 48 | 124, 124, 121 | 65, 66, 60 |
| 2,048 mixed | 52, 51, 53 | 127, 133, 126 | 64, 65, 69 |

The three selected-curriculum seeds scored 241, 247 and 247 on confirmation. On the employment transfer cases, the selected adapter made zero premature first-turn decisions but delivered only 27 supported final answers. A correct first action can be followed by an incorrect numerical comparison or an unnecessary step. The vacancy records and scripted applicant responses are held fixed for all models.

In the matched single-seed GRPO experiment, adding White Circle policy rewards raised confirmation accuracy from 218/320 to 223/320. The rule-grouped paired 95% interval for the difference was −0.67 to +3.69 percentage points. Two of the 36 Praxy action sequences changed. Total supported answers stayed at 32/36 in both arms.

Breaking the 36 episodes down explains the apparent contradiction. When a document or applicant fact was missing, the selected adapter chose the right source in all 24 cases. Base Muse did so in 19. Both models subsequently produced ten supported answers in the twelve document cases and eight in the twelve clarification cases. The entire three-answer regression came in the twelve cases with complete evidence from the outset, where the trained model answered nine correctly and base Muse answered all twelve. The tool-use gain and the terminal-answer regression can be replayed separately.

## Platforms used

Halo runs supervised training and offline GRPO. Each training and evaluation job used one Modal B200. Nine SFT jobs measure three curricula at three seeds. OpenRouter served 820 initial calls, 1,280 confirmation calls and 236 interactive calls, for 2,336 decisions and $0.061739838 in summed provider-reported cost. Hugging Face stores the adapters and full training inputs and serves the static replay. White Circle scored 640 actions across 128 separate fictional training states against two policies. Its verdicts yielded a reward of 1 for 463 actions and 0.5 for 177. The matched treatment averages the observed policy score with the outcome-only training reward. The training dataset includes all scored action groups so repeating training needs no live policy service.

Team lead: @praxelhq

## Menu-order sensitivity

The main scores use one deterministic menu shuffle per row. To measure dependence on that order, rotate the same four choices by one, two and three positions for every item on the 160 balanced test questions and the 320 frozen questions. Compare base Muse and the selected seed-1701 adapter with the four hosted Decisions APIs. Include all four rotations. Report lowest and highest accuracy, agreement of the four predicted labels on a question, and multiclass Brier score. Treat rotations of one item as repeated measurements. This diagnostic does not choose a new checkpoint.

| System | Correct, balanced / 160 | Same answer all orders / 160 | Brier | Correct, frozen / 320 | Same answer all orders / 320 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Base Muse | 101–114 | 107 | .466 | 190–197 | 167 | .521 |
| Selected supervised Muse | 126–127 | 146 | .282 | 235–241 | 283 | .365 |
| TypeSafe Jev | 121–124 | 147 | .356 | 238–239 | 298 | .388 |
| Gemini Decision | 120–122 | 151 | .374 | 221–229 | 282 | .446 |
| OpenAI Decisions | 113–122 | 128 | .416 | 216–224 | 252 | .494 |
| Perplexity Decider | 124–127 | 153 | .330 | 250–253 | 310 | .345 |

The supervised gain over base Muse persisted under all four menu orders. On frozen rules, the ranking of Jev and the selected adapter changed with order. Perplexity led in all four orders on that set. Brier scores average the sum of squared probability errors across the four classes. Lower is better. [Per-rotation results](../decision_bench/results/hiring/menu-order.json)

The separate prospective hiring test used 384 episodes from 96 New York City postings. The selected adapter raised supported final answers from 292 to 351. TypeSafe Jev scored 384. The two extra studies together required 8,340 hosted decisions and $0.154191946 in provider-reported usage. [NYC hiring test, baselines and limitations](nyc-hiring-transfer.md)

The external posting comparison added a human-reviewed source and two API choice encodings. A subsequent three-seed challenger improved the NYC and frozen ShARC counts, while both adapters gave 22 unsupported verdicts on 31 unspecified employer terms in the official posting test. A development-fitted clarification threshold reduced this to three for the challenger. On a fresh federal test with that threshold fixed, the challenger answered the visible term and requested the withheld term on all 48 postings, compared with 38 for calibrated base Muse, 42 for Jev and 48 for a rule written for the standardized fields. Including the fresh work-location study, 14,028 hosted decisions cost $0.284566162 in reported usage. [Reviewed postings](reviewed-postings.md) · [Curriculum experiment](benefit-followup.md) · [Fresh federal cases](federal-clarification.md) · [Usage by study](../decision_bench/results/hiring/openrouter-usage.json)

Three fresh competition-image reruns reproduced the headline count of 113 for base Muse and 127 for the selected adapter each time. All 18 manifest points matched their reported counts in three further scoring passes at each applicable seed for both base and trained weights. The 18 comparisons include both first actions and supported final answers for NYC and Praxy. In the later federal, workplace and Muse Decide studies, base Muse and the original hiring model serve as controls. Their scores are listed separately under `extra` because those studies did not repeat each control three times in the same job. The individual action sequences in the three-pass runs also matched on all three passes within each condition. [Three-pass point receipts](../decision_bench/results/hiring/manifest-point-replays.json) [Clean-checkout receipts](../decision_bench/results/hiring/manifest-replays.json)

Starting with an empty public model cache on a B200, the original checkout's manifest command downloaded Muse and returned 113/160 in 255 seconds. In a separate run the full anonymous base download took 150 seconds. Including that download, two evaluations on each checkout finished in 269 seconds and returned 113, 127, 113 and 127. Both jobs started with the private study files staged. Times exclude GPU provisioning. [Cold-model replay](../decision_bench/results/hiring/cold-model-replay.json)

The manifest evaluator can be rebuilt byte-for-byte by running `python decision_bench/hiring/bundle.py /tmp/evaluate.pyz` at commit `5a2b3696`. It produces SHA-256 `6f416c70bf5469b2bf4ac50d8f3c7124fde8f306f6606ca65bd1320ac00c7df3`. It downloads the complete pinned base snapshot and locates the adapter by its two filenames, so subsequent evaluations can use the same cached files offline.

We then ran that exact manifest command six times on a new B200. The first pass downloaded the public base from an empty cache. The second used the private study files already on disk with network access enabled. The remaining four passes ran offline. Base Muse returned 113/160 on all three passes and the adapter returned 127/160 on all three. The first four passes took 237.10 seconds including the base download. [Online and offline run records](../decision_bench/results/hiring/judge-cache-replay.json)

We also ran the manifest’s complete seed-1701 training command from a clean checkout on one B200, using the pinned inputs in an offline cache and a fresh output directory. Training and both evaluations took 424 seconds. The new weights scored 126/160 on ShARC, one answer below the designated adapter and 13 above the base model in that run. The two adapters have different file hashes. The reported 127/160 is reproducible when evaluating the designated weights. [From-scratch training receipt](../decision_bench/results/hiring/clean-training-replay.json)

For the public release we repeated the command in clean base and entry checkouts, starting with an empty cache and no study files, adapters or credentials. The first run downloaded the evaluator and Muse. The second fetched the designated adapter. All six passes completed in 266.27 seconds on one B200 including downloads, with 113/160 for base and 127/160 for the adapter on each pair. The repetitions check reproducibility on fixed questions. [Anonymous replay](../decision_bench/results/hiring/public-replay.json)

## Run the hiring decisions endpoint locally

In the Halo GPU image, start `python decision_bench/hiring/serve.py --profile posting-clarification`. It loads the pinned benefit adapter once and accepts named text-choice questions at `http://127.0.0.1:8787/api/alpha/decisions`. From another terminal send the included two-question example.

```sh
curl -sS http://127.0.0.1:8787/api/alpha/decisions -H 'Content-Type: application/json' --data-binary @decision_bench/hiring/example-posting-request.json
```

The posting profile uses the four actions and descriptions from the externally reviewed test. It returns the chosen action and normalized policy scores under `probabilities`, as well as the model's original `raw_choice` and `raw_probabilities`. The multiplier of 64 was fitted on development postings. These scores rank the next actions and should not be interpreted as an applicant's chance of qualifying. For arbitrary caller-defined choices, use the default `primary` profile with `example-request.json`. The same two profiles work in the single-request CLI. [Posting request](../decision_bench/hiring/example-posting-request.json) · [Calibration results](reviewed-postings.md)

For the local HTTP integration check, 64 posting requests replayed the previously recorded B200 model scores for 192 named questions. Every response preserved the raw scores and matched the benchmark policy decision. On the 63 official test questions the endpoint reproduced 54 correct actions and three unsupported answers. This check exercised the HTTP and decision-policy code. It reused the model outputs from the original GPU evaluation.

We then ran the downloadable HTTP client and the actual challenger weights on a B200. Across 114 loopback requests and 159 named decisions, every raw choice, raw probability and calibrated choice matched the independently saved GPU predictions. The service scored 96/96 on the federal excerpts and 54/63 on the independently reviewed questions. Median request time after model startup was 90 ms for the federal requests and 416 ms for the three-question reviewed requests. [Live HTTP replay](../decision_bench/results/hiring/http-gpu-replay.json)
