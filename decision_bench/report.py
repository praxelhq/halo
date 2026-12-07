"""Summarize raw, paired predictions without counting option rotations as new cases."""

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from cases import items

NAMES = {
    "typesafe/jev-1.14": "TypeSafe Jev 1.14",
    "google/gemini-decision-1": "Gemini Decision 1",
    "perplexity/pplx-decider-v1.3:free": "Perplexity Decider v1.3",
    "openai/gpt-6-luna-decisions": "OpenAI GPT-6 Luna Decisions",
    "base-glimmer": "Glimmer 30B base",
    "trained-glimmer": "Glimmer 30B Halo LoRA",
}


def load(root):
    predictions = defaultdict(dict)
    for folder in ["hosted", "transfer", "glimmer"]:
        for file in sorted((root / folder).glob("*.jsonl")):
            for line in file.read_text().splitlines():
                row = json.loads(line)
                key = (row["id"], row["rotation"])
                if "probs" in row or key not in predictions[row["model"]]:
                    predictions[row["model"]][key] = row
    return predictions


def decisions(rows, cases):
    usable = []
    for case in cases:
        row = rows.get((case["id"], 0), {})
        if "probs" not in row:
            continue
        p = row["probs"]
        if (
            set(p) != set(case["criteria"])
            or row["choice"] not in p
            or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p.values())
            or abs(sum(p.values()) - 1) > 0.01
        ):
            raise ValueError(f"Malformed evidence for {case['id']}")
        usable.append((case, row))
    return usable


def stats(rows, cases, rotations):
    pairs = decisions(rows, cases)
    if not pairs:
        return None
    correct = [r["choice"] == c["gold"] for c, r in pairs]
    confident = [(c, r) for c, r in pairs if r["probs"][r["choice"]] >= 0.9]
    brier = statistics.mean(sum((p - float(key == c["gold"])) ** 2 for key, p in r["probs"].items()) for c, r in pairs)
    by_group = defaultdict(list)
    for (c, _), ok in zip(pairs, correct, strict=True):
        by_group[c["group"]].append(ok)
    stable = []
    if rotations > 1:
        for c, _ in pairs:
            variants = [rows.get((c["id"], i), {}) for i in range(rotations)]
            if all("choice" in x for x in variants):
                stable.append(len({x["choice"] for x in variants}) == 1)
    return {
        "n": len(pairs),
        "correct": sum(correct),
        "brier": brier,
        "confwrong": sum(r["choice"] != c["gold"] for c, r in confident),
        "conf": len(confident),
        "stable": sum(stable),
        "stable_n": len(stable),
        "group_ok": sum(len(v) == 3 and all(v) for v in by_group.values()),
        "latency": statistics.median(r["seconds"] for c, r in pairs),
    }


def bootstrap(a, b, cases):
    groups = defaultdict(list)
    for c in cases:
        key = (c["id"], 0)
        if "choice" in a.get(key, {}) and "choice" in b.get(key, {}):
            groups[c["group"]].append(int(a[key]["choice"] == c["gold"]) - int(b[key]["choice"] == c["gold"]))
    if len(groups) < 2:
        return None
    g = list(groups.values())
    rand = random.Random(309)
    deltas = []
    for _ in range(3000):
        sampled = [d for group in rand.choices(g, k=len(g)) for d in group]
        deltas.append(statistics.mean(sampled))
    deltas.sort()
    return statistics.mean(d for group in g for d in group), deltas[75], deltas[2924]


def seed_table(root, primary):
    out = [
        "## Training-seed checks",
        "",
        "Each fit uses the same data split and recipe. Seed 604 was designated the primary fit before comparing predictions. Each row evaluates both models in that seed's run on the same cases.",
        "",
        "| Seed | Controlled, base → adapter | WANLI, base → adapter | WANLI Brier, base → adapter |",
        "|---:|---:|---:|---:|",
    ]
    for seed in (604, 605, 606):
        rows = primary if seed == 604 else load(root / "replicates" / str(seed))
        pairs = [
            [stats(rows[model], list(items(suite)), rotations) for model in ("base-glimmer", "trained-glimmer")]
            for suite, rotations in (("test", 3), ("transfer", 1))
        ]
        if all(s for pair in pairs for s in pair):

            def scores(pair):
                return " → ".join(f"{s['correct']}/{s['n']}" for s in pair)

            brier = " → ".join(f"{s['brier']:.3f}" for s in pairs[1])
            out.append(f"| {seed} | {scores(pairs[0])} | {scores(pairs[1])} | {brier} |")
        else:
            out.append(f"| {seed} | Pending | — | — |")
    return [*out, ""]


def write(root):
    all_rows = load(root)
    out = [
        "# Halo decision-model benchmark",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M UTC}.",
        "",
        "All systems receive the same evidence, question, and three choices. Hosted calls use native Decisions APIs through OpenRouter. Glimmer scores the three answer letters in a single forward pass. Each headline accuracy uses one predetermined ordering per case.",
        "",
    ]
    for suite, title, rotations in [
        ("test", "Controlled evidence changes", 3),
        ("transfer", "WANLI transfer test", 1),
    ]:
        cases = list(items(suite))
        out.extend(
            [
                f"## {title}",
                "",
                (
                    "48 original cases cover 16 fictional employers and software releases. Each scenario has a supporting, excluding or limited, and insufficient-evidence variant. Three orderings test stability; all rotations of one item share its gold label."
                    if suite == "test"
                    else "90 balanced examples from the published WANLI test set, sampled before the adapter run by a fixed hash of the original ID. The synthetic training set contains no WANLI examples. Prior pretraining exposure is unknown. [Liu et al., WANLI (CC BY 4.0)](https://huggingface.co/datasets/alisawuffles/WANLI)"
                ),
                "",
                "| Model | Correct / answered | Brier ↓ | Wrong / ≥90% confident | Same answer in all orders | Median seconds |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, label in NAMES.items():
            s = stats(all_rows[name], cases, rotations)
            if not s:
                out.append(f"| {label} | Pending | — | — | — | — |")
                continue
            stability = f"{s['stable']}/{s['stable_n']}" if rotations > 1 else "—"
            out.append(
                f"| {label} | {s['correct']}/{s['n']} ({s['correct'] / s['n']:.1%}) | {s['brier']:.3f} | {s['confwrong']}/{s['conf']} | {stability} | {s['latency']:.3f} |"
            )
        out.append("")
        d = bootstrap(all_rows["trained-glimmer"], all_rows["base-glimmer"], cases)
        if d:
            out.append(
                f"Paired adapter minus base accuracy: {100 * d[0]:+.1f} percentage points (95% bootstrap interval {100 * d[1]:+.1f} to {100 * d[2]:+.1f}, resampling scenarios)."
            )
            out.append("")
        if suite == "transfer":
            openai = all_rows["openai/gpt-6-luna-decisions"]
            jev = all_rows["typesafe/jev-1.14"]
            paired = [
                (openai[c["id"], 0]["choice"] == c["gold"], jev[c["id"], 0]["choice"] == c["gold"])
                for c in cases
                if "choice" in openai.get((c["id"], 0), {}) and "choice" in jev.get((c["id"], 0), {})
            ]
            if paired:
                out.extend(
                    [
                        f"OpenAI and Jev both answered {paired.count((True, True))} of {len(paired)} transfer cases correctly. Jev alone got {paired.count((False, True))} right, OpenAI alone got {paired.count((True, False))} right, and both missed {paired.count((False, False))}.",
                        "",
                    ]
                )
    out.extend(seed_table(root, all_rows))
    out.extend(
        [
            "## Run accounting",
            "",
            "| Model | Successful decisions | Unresolved failures | OpenRouter usage, USD | Served model |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for name, label in NAMES.items():
        data = list(all_rows[name].values())
        success = [r for r in data if "probs" in r]
        if not data:
            continue
        cost = sum((r.get("usage") or {}).get("cost", 0) or 0 for r in success)
        served = sorted({r.get("served") for r in success if r.get("served")})
        price = f"${cost:.6f}" if name not in ("base-glimmer", "trained-glimmer") else "GPU compute"
        out.append(
            f"| {label} | {len(success)} | {len(data) - len(success)} | {price} | {', '.join(served) or name} |"
        )
    out.extend(
        [
            "",
            "Brier is the sum of squared errors across the three probabilities, averaged over cases. A perfect distribution scores zero. Hosted latency includes network transit and retries. Glimmer latency uses one warmed GPU with batch size one. Credit totals include successful recorded benchmark responses and exclude troubleshooting, warmup and GPU costs.",
            "",
        ]
    )
    (root / "REPORT.md").write_text("\n".join(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    write(parser.parse_args().root)
