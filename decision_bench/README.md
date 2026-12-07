# Evidence-conditioned decisions with Muse Glimmer

Give the model evidence, a question and a menu of possible answers. It returns the selected option and a probability for each option. The interface accepts 2–26 labeled choices. The benchmark tests three.

## Experiment

The primary adapter uses seed 604. Two additional fits at seeds 605 and 606 check sensitivity to initialization and training order. All use the same training examples, data-split seed, architecture and hyperparameters. Report the primary fit even if a repeat scores higher. Collect all results before comparing the Glimmer scores.

The training set has 144 fictional policy decisions across 12 venues. Rotating each of the three choices gives 432 training rows. Halo sets aside 2.5% of these rows. That internal split can share rotations with training and is unused for scoring or model selection. The test sets use separate material.

- The controlled test has 16 scenarios and 48 evidence variants about employment location and feature availability. Each variant runs in three orders. The headline uses one fixed order and stability uses all three.
- The transfer test has 90 unique passages, 30 per label, from the official WANLI test split. A fixed hash of the original ID determines inclusion and the option order is fixed per case. The sample is small and pretraining exposure is unknown. The generator caches the fixed selection outside the checkout. Run `python decision_bench/transfer.py` when staging an offline environment and set `HALO_WANLI_FILE` to the cached file. [WANLI dataset and license](https://huggingface.co/datasets/alisawuffles/WANLI)
- TypeSafe Jev 1.14, Gemini Decision 1, Perplexity Decider v1.3 and OpenAI GPT-6 Luna Decisions receive the same evidence and option definitions through the native OpenRouter Decisions API. Each model completes 234 predictions. Accuracy counts each independent case once.

The deterministic Glimmer scorer reads the next-token logits for the answer letters and applies a softmax over the menu. The reported probabilities use temperature 1. The same scorer runs on the base checkpoint and every adapter.

## Reproduce

Run from the repository root in the Halo Blackwell image on a B200 with the pinned public Glimmer weights cached or reachable. The output directory stores the predictions, effective Halo YAML, training rows, PEFT adapter and stage timings.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python decision_bench/reproduce.py runs/seed-604 --seed 604
```

For the Modal path, stage the checkpoint on CPU, then run the paired benchmark. Use a separate destination for each seed.

```bash
modal run decision_bench/cache_model.py
modal run --detach decision_bench/pilot.py --pilot-name pilot-v1 --seed 604
```

To repeat the hosted measurements, supply an OpenRouter key capped at $2 or less in the environment. Each command resumes successful requests from its own output directory.

```bash
python decision_bench/hosted.py results/hosted --suite test
python decision_bench/hosted.py results/transfer --suite transfer
```

For a combined report, put the base and primary adapter JSONL predictions in `results/glimmer/`. Put additional fits in `results/replicates/<seed>/glimmer/` and run `python decision_bench/report.py results`. The archived benchmark lives in [results](results/).

## Use the adapter

Save a request like this as `request.json`.

```json
{
  "state": "The current membership notice permits all members to reserve the audio room.",
  "question": "Can a member reserve the audio room?",
  "criteria": {
    "eligible": "The current notice gives permission.",
    "ineligible": "The current notice prohibits access.",
    "unclear": "The notice leaves the question open."
  }
}
```

```bash
python decision_bench/decide.py --checkpoint /path/to/pinned/glimmer --adapter runs/seed-604/adapter request.json
```
