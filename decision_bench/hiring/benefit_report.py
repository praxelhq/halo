"""Apply the prespecified paired-curriculum development rule after all three seeds finish."""

import argparse
import hashlib
import json
from pathlib import Path

from data import read_rows
from score import summarize

EXPECTED_DEV = "8c130ddaa6cb9c084aaad84f2e7775ebf8f8a91f50ccc7381f8ccb0f6843fabc"


def report(runs, data):
    benefit = data / "benefit/benefit-dev.jsonl"
    if hashlib.sha256(benefit.read_bytes()).hexdigest() != EXPECTED_DEV:
        raise ValueError("The benefit development set differs from the frozen version.")
    suites = {"benefit": read_rows(benefit), "sharc": read_rows(data / "sharc-dev.jsonl")}
    ids = {r["id"] for rows in suites.values() for r in rows}
    results = {}
    deltas = {s: [] for s in suites}
    for seed in (1701, 1702, 1703):
        folder = runs / f"benefit-{seed}"
        scores = {}
        for model in ("base", "previous", "trained"):
            file = folder / (model + ".jsonl")
            rows = read_rows(file)
            if len(rows) != len(ids) or {r["id"] for r in rows} != ids or any(r.get("error") for r in rows):
                raise ValueError(f"Incomplete or duplicate {model} predictions at seed {seed}")
            scores[model] = summarize(file, suites)
        results[seed] = scores
        for suite in suites:
            deltas[suite].append(scores["trained"][suite]["correct"] - scores["previous"][suite]["correct"])
    advance = sum(deltas["benefit"]) > 0 and sum(deltas["sharc"]) >= -3 and sum(v > 0 for v in deltas["benefit"]) >= 2
    return {"seeds": results, "paired_differences": deltas, "advance_to_independent_evaluation": advance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.runs, args.datasets), indent=2, sort_keys=True) + "\n")
