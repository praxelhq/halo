"""Measure a development-fitted clarification threshold on the frozen reviewed postings."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from data import read_rows
from decision_policy import action
from hiring.report import paired_choices
from reviewed_report import FINGERPRINT

MULTIPLIERS = (1, 2, 4, 8, 16, 32, 64)


def fit(rows, predictions):
    def correct(multiplier):
        return sum(action(predictions[r["id"]], multiplier) == r["gold"] for r in rows)

    return max(MULTIPLIERS, key=correct)


def measure(rows, choices):
    unknown = [r for r in rows if r["gold"] == "employer"]
    known = [r for r in rows if r["gold"] != "employer"]
    return {
        "correct": sum(choices[r["id"]] == r["gold"] for r in rows),
        "n": len(rows),
        "unknown": len(unknown),
        "unsupported_yes_or_no": sum(choices[r["id"]] in {"yes", "no"} for r in unknown),
        "known": len(known),
        "unnecessary_employer_queries": sum(choices[r["id"]] == "employer" for r in known),
    }


def evaluate(cases, results):
    preds = {r["id"]: r for r in results}
    if len(preds) != len(results) or set(preds) != {r["id"] for r in cases}:
        raise ValueError("Missing or duplicate predictions")
    for row in cases:
        pred = preds[row["id"]]
        probs = pred["probs"]
        if set(probs) != set(row["criteria"]) or any(not math.isfinite(v) or v < 0 for v in probs.values()):
            raise ValueError("Invalid recorded action probabilities")
        if probs[pred["choice"]] != max(probs.values()):
            raise ValueError("The recorded choice disagrees with the probabilities")
    dev, test = ([r for r in cases if r["split"] == split] for split in ("dev", "test"))
    dev_groups = {r["group"] for r in dev}
    if dev_groups.intersection(r["group"] for r in test):
        raise ValueError("Development and test share a posting")
    held_out = {}
    for group in sorted(dev_groups):
        multiplier = fit([r for r in dev if r["group"] != group], preds)
        held_out.update({r["id"]: action(preds[r["id"]], multiplier) for r in dev if r["group"] == group})
    multiplier = fit(dev, preds)
    return {
        "multiplier": multiplier,
        "dev_original": measure(dev, {r["id"]: preds[r["id"]]["choice"] for r in dev}),
        "dev_out_of_fold": measure(dev, held_out),
        "test_original": measure(test, {r["id"]: preds[r["id"]]["choice"] for r in test}),
        "test_calibrated": measure(test, {r["id"]: action(preds[r["id"]], multiplier) for r in test}),
    }


def compare_challenger(cases, sources, scores):
    gold = [r for r in cases if r["split"] == "test"]
    choices = {}
    for name, path in sources.items():
        rows = read_rows(path)
        choices[name] = {r["id"]: action(r, scores[name]["multiplier"]) for r in rows}
        if name == "benefit":
            choices["raw_challenger"] = {r["id"]: r["choice"] for r in rows}
    challenger = choices["benefit"]
    comparisons = {}
    for name, other in choices.items():
        if name == "benefit":
            continue
        estimate = paired_choices(other, challenger, gold)
        estimate["postings"] = estimate.pop("rule_groups")
        pairs = [(challenger[r["id"]] == r["gold"], other[r["id"]] == r["gold"]) for r in gold]
        estimate.update(
            benefit_only_correct=pairs.count((True, False)), comparator_only_correct=pairs.count((False, True))
        )
        comparisons[name] = estimate
    return comparisons


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--paired-output", type=Path, help="Paired challenger comparisons on official test postings")
    args = p.parse_args()
    if hashlib.sha256(args.cases.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("Reviewed input differs from the pinned dataset")
    rows = read_rows(args.cases)
    sources = {m: args.results / m / "reviewed.jsonl" for m in ["base", "scale", "benefit", "native"]}
    hosted = sorted(args.results.with_name("reviewed-hosted").glob("*.jsonl"))
    if len(hosted) != 4:
        raise ValueError("Four hosted comparator files are required")
    sources.update({f.stem: f for f in hosted})
    scores = {m: evaluate(rows, read_rows(path)) for m, path in sources.items()}
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    if args.paired_output:
        args.paired_output.write_text(json.dumps(compare_challenger(rows, sources, scores), indent=2) + "\n")
