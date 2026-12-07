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
