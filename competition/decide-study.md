# When should a missing fact change the answer?

Suppose a museum lends at most 14 prints. The curator requests 14 and gives the dates, but the policy excerpt omits the minimum opening period. The agent should look up the rule. Change the request to 15 prints and the visible limit settles it. Asking for the opening period now wastes a turn.

Base Muse guessed on the first question. Muse Decide asked for the rule and answered the second question correctly. [Replay the first museum loan](https://huggingface.co/spaces/praxelhq/halo-hiring-evidence) to see both decisions and the other models' choices.

The experiment grew out of a failure in our [hiring study](hiring-study.md). The designated adapter answered too early in 33 of the 48 NYC cases where pay still mattered. Could we teach the model to distinguish who knows the missing fact and whether the answer actually depends on it?

## What changed

The original hiring adapter remains the submitted model. We trained **Muse Decide** separately from the same [Muse Glimmer 30B revision](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7). Both use the same [Halo recipe](../decision_bench/hiring/glimmer-hiring.yaml). Each run used one Modal B200, rank-16 LoRA, one epoch, 1,024 tokens maximum, two examples per batch and eight accumulation steps. Halo reserved 2.5% of each 2,048-row file. Each fit ran 125 steps.

The new mixture uses 1,280 ShARC training examples and 768 generated decisions in service, training, hiring, membership and benefits. Some rules require both conditions, others accept either one. The generator varies which fact is missing, who has it and whether the other fact decides the case. The model sees a question, record and shuffled menu. It scores action letters directly. We apply no calibration or external tools to these comparisons.

We fixed the [training rule and test design](decide-protocol.md) before inspecting transfer scores. Seed 1701 was designated in advance. We required a development gain for 1701 and at least one other seed, with a mean loss of at most three ShARC answers. The average loss was one. The [decision record](../decision_bench/results/hiring/decide-v1/development.json) at commit `370409d3` predates transfer scoring of these weights.

| Seed | Hiring → Decide on policies /128 | Hiring → Decide on ShARC /64 |
|---|---:|---:|
| 1701 | 88 → 126 | 52 → 53 |
| 1702 | 95 → 126 | 51 → 50 |
| 1703 | 94 → 121 | 53 → 50 |

## Four views of a request

A separate Codex agent authored the [held-out policy templates](../decision_bench/hiring/decide_holdout.py). The four domains were museum loans, freight, conference exhibits and community gardens. We presented each request in four ways, holding the action order constant within a group. One version has all the facts, one lacks a personal detail, one lacks a rule, and one has a visible fact that settles the answer despite a gap. All labels follow from the generated rules. No human reviewer supplied them.

| System | Correct /160 | All four /40 | Guesses /80 | Wrong source /80 | Needless questions /80 |
|---|---:|---:|---:|---:|---:|
| Base Muse | 71 | 0 | 74 | 1 | 1 |
| Hiring adapter | 81 | 0 | 61 | 0 | 5 |
| **Muse Decide 1701** | **143** | **27** | **11** | **1** | **5** |
| Muse Decide 1702 | 147 | 30 | 4 | 5 | 4 |
| Muse Decide 1703 | 144 | 26 | 10 | 3 | 3 |
| MetaEncoder v1 | 77 | 0 | 71 | 0 | 2 |
| Jev | 121 | 13 | 17 | 3 | 18 |
| Gemini Decision | 143 | 25 | 3 | 5 | 8 |
| OpenAI Decisions | 95 | 5 | 30 | 6 | 20 |
| Perplexity Decider | 159 | 39 | 1 | 0 | 0 |

The designated model gained **45 percentage points** over base Muse. The paired 95% interval was +38.75 to +51.25 points, resampling 40 whole groups within their domains 2,000 times. It tied Gemini on accuracy with more guesses and fewer unnecessary requests. Perplexity led. All 1,600 predictions were present. [Predictions and per-domain scores](../decision_bench/results/hiring/decide-v1/decide-test.json)

### Where it fails

Muse Decide got 40/40 full records and 35/40 decisive partial records right. On the 80 unresolved records, it chose the right person 38/40 times and the correct policy source 30/40 times. Ten of its 11 unsupported answers were rejections.

An exploratory breakdown explains why the second museum loan in the replay matters. The rule allows either condition. The request exceeds the print limit, but the excerpt silently omits the opening-period threshold. The model said no. It should have checked that threshold. Across all domains it asked the right source in 40/40 cases with an explicit gap marker (`unreported` or `in the full policy`), versus 28/40 with an unmarked gap. It recovered just 10 of 20 unmarked policy gaps. The wording styles differ in other ways, so this comparison cannot isolate a causal effect.

The training and transfer texts share no five-word evidence sequence after lowercasing and extracting word tokens. Their logical structure still overlaps. These results measure transfer to new wording and fields within a family of rules. Neither the intervals nor the data support a claim about arbitrary policies, real eligibility decisions or human outcomes.

## Natural questions with a passage removed

We paired 100 [BoolQ validation questions](decide-external-source.md) with their original passage and an unrelated one. A successful pair requires the correct yes/no answer and an evidence request when the passage changes.

| System | Original correct /100 | Requests on unrelated text /100 | Both /100 |
|---|---:|---:|---:|
| Base Muse | 83 | 92 | 75 |
| Hiring adapter | 93 | 95 | 88 |
| **Muse Decide 1701** | **91** | **100** | **91** |
| Muse Decide 1702 | 91 | 100 | 91 |
| Muse Decide 1703 | 93 | 99 | 92 |
| MetaEncoder v1 | 99 | 13 | 13 |
| Jev | 99 | 100 | 99 |
| Gemini Decision | 99 | 100 | 99 |
| OpenAI Decisions | 86 | 100 | 86 |
| Perplexity Decider | 98 | 100 | 98 |

The new model gained 16 pairs over base and three over the hiring adapter, while losing two original answers versus the hiring adapter. The unrelated passages are artificial, easy to spot and reused across questions. The sample is curated. Exposure during pretraining is unknown. [Full reading comparison](../decision_bench/results/hiring/decide-v1/decide-external.json)

## Earlier tests revisited

These are [regression checks](../decision_bench/results/hiring/decide-v1/regression.json) on previously seen evaluations. The table uses raw choices throughout.

| Test | Base | Hiring | Muse Decide 1701 |
|---|---:|---:|---:|
| ShARC balanced /160 | 113 | 127 | 130 |
| ShARC disjoint rules /320 | 196 | 241 | 243 |
| WANLI /90 | 66 | 64 | 70 |
| Reviewed job terms /63 | 35 | 37 | 55 |
| Both workplace excerpts /35 | 4 | 18 | 31 |

## Reproduce

From the root of the [work branch](https://github.com/praxelhq/halo/tree/work), run the following in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one B200. Each evaluation fetches a fixed model revision and verifies the inputs. The optional training command uses a fresh output directory.

```sh
python decision_bench/hiring/decide_evaluate.py /tmp/base --model base --with-boolq
python decision_bench/hiring/decide_evaluate.py /tmp/hiring --model primary --with-boolq
python decision_bench/hiring/decide_evaluate.py /tmp/decide --model decide --with-boolq
python decision_bench/hiring/ask.py decision_bench/hiring/example-decide-request.json --profile decide
python decision_bench/hiring/decide_retrain.py /tmp/decide-fit --seed 1701
```

A [fresh anonymous run](../decision_bench/results/hiring/decide-v1/public-replay.json) reproduced all 360 choices from the [public adapter](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/aba4d35f9200d39b209b5cd221d2915298acd14f/variants/decide-1701). The first two commands below regenerate the inputs. The last two recalculate scores from the saved predictions without a GPU or paid API.

```sh
R=decision_bench/results/hiring/decide-v1
python decision_bench/hiring/decide_holdout.py /tmp/decide-test.jsonl
python decision_bench/hiring/decide_external.py /tmp/decide-external.jsonl
python decision_bench/hiring/decide_report.py /tmp/decide-test.jsonl "$R/decide-test" /tmp/policy-results.json
python decision_bench/hiring/decide_extra_report.py /tmp/decide-external.jsonl "$R/decide-external" /tmp/reading-results.json
```

OpenRouter served four models for 640 policy and 800 reading decisions, with no failed calls. Their reported combined cost was $0.022891344. Exact served versions and usage appear in each report's `openrouter` section. [Source and model credits](hiring-space/README.md) · [Training data](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data/tree/main/decide-v1)
