# Hiring evidence decisions with Muse Glimmer

Team lead: @praxelhq
Track: ft-meta · Model: meta-models/Muse-Glimmer-30B
Branch of the public fork that holds the final code: work

Best-use tracks: Modal, OpenRouter and White Circle

## What changed

We trained Muse Glimmer with White Circle Halo to answer a stated job-rule question, retrieve the vacancy’s terms, or ask for a missing applicant fact. The adapter scores each permitted action in one forward pass. We selected the training curriculum on mean development accuracy and designated the first training seed for release. [Method and data provenance](hiring-study.md)

## Result

On the balanced ShARC test the base scored **113/160** and the selected adapter **127/160**. On independently frozen questions from different rules, the scores were **196/320** and **241/320**. On the Praxy posting cases, correct first actions rose from **31/36** to **33/36**. Evidence-supported final answers fell from **30/36** to **27/36**. The screening fixture and WANLI inference check are in the manifest. Each applicant history is fictional. The separate UPSC cases await independent review. [Results and case replay](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence)

On a later test frozen before model evaluation, the selected Muse adapter reached 351/384 evidence-supported answers on 96 NYC vacancies. Base Muse reached 292, native MetaEncoder reached 376 and Jev reached all 384. The adapter missed 33 of 48 cases in which a compatible schedule left pay unresolved. Reordering the action menu in the original ShARC studies preserved the gain over base Muse. [NYC study](nyc-hiring-transfer.md) · [Menu-order results](hiring-study.md#menu-order-sensitivity)

On the official test split of an external human-reviewed posting benchmark, the primary adapter answered 37/63 questions correctly, compared with 35 for base Muse, 55 for Jev and 58 for Gemini. Its most frequent error was giving a verdict when a job term was unspecified. [External posting evaluation](reviewed-postings.md)

## Run a hiring decision

In the Halo image on a B200, run `python decision_bench/hiring/ask.py decision_bench/hiring/example-request.json`. The command loads the pinned base and adapter from Hugging Face. Each named text question supplies its instructions and action descriptions. It returns a choice and a probability for every action. The example asks separately about a duration requirement and an unspecified sponsorship policy.

In the recorded run, the adapter answered that eighteen months fell below the two-year requirement and chose to ask the employer about sponsorship. [Input](../decision_bench/hiring/example-request.json) · [Actual output probabilities](../decision_bench/results/hiring/example-response.json)

## Platforms used

Modal ran the Halo training and evaluation jobs. OpenRouter served native decisions from TypeSafe Jev, Gemini, OpenAI and Perplexity. White Circle supplied policy verdicts for the separate matched reward experiment. Hugging Face hosts the adapter, complete supervised dataset and evaluator. ShARC, WANLI, the Jev screening fixture and the original vacancy sources are credited in the manifest.

## Reproduce

In the official Halo image on a B200, execute the manifest’s run command from the checkout. An empty checkpoint field evaluates base Muse. A filled field loads the pinned adapter. To retrain, execute the manifest’s finetune command. [Commands and versions](submission.yaml)

## Acknowledgment

- Rules read and accepted by: @praxelhq, 2026-12-08
