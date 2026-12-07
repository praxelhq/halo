"""Score four menu rotations per question using semantic choices and probabilities."""

import argparse
import json
import math
from pathlib import Path

from data import read_rows


def score(gold, records):
    indexed = {}
    for row in records:
        if row["id"] not in gold:
            continue
        key = (row["id"], row.get("rotation", 0))
        if key in indexed:
            raise ValueError(f"Repeated decision {key}")
        labels = set(gold[key[0]]["criteria"])
        probabilities = row["probs"]
        if row["choice"] not in labels or set(probabilities) != labels:
            raise ValueError(f"Invalid action or probability labels for {key}")
        if any(not 0 <= v <= 1 for v in probabilities.values()) or not math.isclose(
            sum(probabilities.values()), 1, abs_tol=0.001
        ):
            raise ValueError(f"Invalid probabilities for {key}")
        indexed[key] = row
    expected = {(i, rotation) for i in gold for rotation in range(4)}
    if indexed.keys() != expected:
        raise ValueError("Missing or unexpected rotations")
    correct = [0] * 4
    agree = 0
    brier = 0.0
    for i, item in gold.items():
        decisions = [indexed[i, rotation] for rotation in range(4)]
        agree += len({r["choice"] for r in decisions}) == 1
        for rotation, row in enumerate(decisions):
            correct[rotation] += row["choice"] == item["gold"]
            brier += sum((p - (label == item["gold"])) ** 2 for label, p in row["probs"].items())
    return {
        "questions": len(gold),
        "correct_by_rotation": correct,
        "agreement_count": agree,
        "brier": round(brier / len(expected), 5),
    }


def report(root, datasets):
    paths = {}
    local = root / "scale-1701"
    for name in ["base", "trained"]:
        f = name + ".jsonl"
        paths[name] = [local / f, local / "confirm" / f, local / "rotations" / f]
    for f in sorted((root / "rotations-hosted").glob("*.jsonl")):
        paths[f.stem] = [root / "hosted" / f.name, root / "confirm-hosted" / f.name, f]
    if len(paths) != 6:
        raise ValueError("Expected base Muse, the selected adapter and four hosted APIs")
    suites = {s: {r["id"]: r for r in read_rows(datasets / (s + ".jsonl"))} for s in ["sharc-test", "confirm"]}
    result = {}
    for name, files in paths.items():
        records = [r for p in files for r in read_rows(p)]
        result[name] = {suite: score(gold, records) for suite, gold in suites.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.runs, args.datasets), indent=2, sort_keys=True) + "\n")
