"""Score the predeclared work-location comparison from per-case receipts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from data import read_rows
from decision_policy import action
from federal_report import MULTIPLIERS, measure
from hiring.report import paired_choices
from worksite import cases, text_rule


def regressions(root, data):
    output = {}
    for suite in ("sharc-test", "benefit/benefit-dev", "federal", "reviewed"):
        rows = read_rows(data / (suite + ".jsonl"))
        name = Path(suite).name
        if name == "reviewed":
            rows = [r for r in rows if r["split"] == "test"]
        posting_terms = name in {"reviewed", "federal"}
        for label in ("base", "workplace"):
            path = (
                root / name / label / (name + ".jsonl")
                if posting_terms
                else root / "workplace-1701" / ("base.jsonl" if label == "base" else "trained.jsonl")
            )
            slate = [r for r in read_rows(path) if r["suite"] == name]
            preds = {r["id"]: r for r in slate}
            if len(slate) != len(preds) or not all(r["id"] in preds for r in rows):
                raise ValueError(f"Invalid {label} receipts for {name}")
            raw = {r["id"]: preds[r["id"]]["choice"] == r["gold"] for r in rows}
            summary = {"raw_correct": sum(raw.values()), "cases": len(rows)}
            if posting_terms:
                multiplier = 8 if label == "base" else 64
                summary["multiplier"] = multiplier
                summary["adjusted_correct"] = sum(action(preds[r["id"]], multiplier) == r["gold"] for r in rows)
            if name == "reviewed":
                remote = [r for r in rows if r["field"] == "remote"]
                summary["raw_work_location_correct"] = sum(raw[r["id"]] for r in remote)
                summary["work_location_cases"] = len(remote)
            output.setdefault(name, {})[label] = summary
    return output


def repeat_results(root, data):
    suites = {
        "worksite": list(cases()),
        "sharc-test": read_rows(data / "sharc-test.jsonl"),
        "benefit-dev": read_rows(data / "benefit/benefit-dev.jsonl"),
    }
    results = {}
    always_correct = {row["id"] for row in suites["worksite"]}
    for seed in (1701, 1702, 1703):
        directory = root / f"workplace-{seed}"
        predictions = read_rows(directory / "trained.jsonl")
        if seed == 1701:
            predictions += read_rows(root / "worksite/workplace/worksite.jsonl")
        summaries = {}
        for suite, rows in suites.items():
            ledger = [r for r in predictions if r["suite"] == suite]
            by_id = {r["id"]: r for r in ledger}
            if len(ledger) != len(by_id) or by_id.keys() != {r["id"] for r in rows}:
                raise ValueError(f"Incomplete repeat evaluation for seed {seed} on {suite}")
            if suite == "worksite":
                summaries[suite] = measure(rows, by_id, 1)
                always_correct.intersection_update(r["id"] for r in rows if by_id[r["id"]]["choice"] == r["gold"])
            else:
                summaries[suite] = {
                    "correct": sum(by_id[r["id"]]["choice"] == r["gold"] for r in rows),
                    "cases": len(rows),
                }
        results[str(seed)] = summaries
    return {
        "by_seed": results,
        "pairs_correct_for_all_three": sum(
            row["id"] in always_correct and row["group"] + "-withheld" in always_correct
            for row in suites["worksite"]
            if row["view"] == "visible"
        ),
    }


def report(root):
    rows = list(cases())
    ids = {row["id"] for row in rows}
    groups = defaultdict(list)
    for row in rows:
        groups[row["employer"]].append(row)
    postings = [
        {"id": row["group"], "group": row["employer"], "gold": True} for row in rows if row["view"] == "visible"
    ]
    metrics, paired = {}, {}
    for name, multiplier in {**MULTIPLIERS, "workplace": 1, "text-rule": 1}.items():
        if name == "text-rule":
            predictions = {row["id"]: {"choice": text_rule(row["state"])} for row in rows}
        else:
            path = (
                root / "worksite-hosted" / (name + ".jsonl")
                if "_" in name
                else root / "worksite" / name / "worksite.jsonl"
            )
            successful = [r for r in read_rows(path) if r.get("probs") and not r.get("error")]
            predictions = {r["id"]: r for r in successful}
            if len(successful) != len(predictions) or predictions.keys() != ids:
                raise ValueError(f"Incomplete, duplicated or unexpected decisions for {name}")
        scores = {
            "raw": measure(rows, predictions, 1),
            "operating_multiplier": multiplier,
            "operating": measure(rows, predictions, multiplier),
        }
        if name == "workplace":
            scores["sensitivity_64"] = measure(rows, predictions, 64)
        hit = {r["id"]: action(predictions[r["id"]], multiplier) == r["gold"] for r in rows}
        paired[name] = {p["id"]: all(hit[p["id"] + "-" + v] for v in ("visible", "withheld")) for p in postings}
        scores["pairs_by_employer"] = {
            emp: sum(paired[name][r["group"]] for r in erows if r["view"] == "visible")
            for emp, erows in groups.items()
        }
        metrics[name] = scores
    for name, other in paired.items():
        if name != "workplace":
            contrast = paired_choices(other, paired["workplace"], postings)
            contrast["employers"] = contrast.pop("rule_groups")
            metrics[name]["workplace_minus_comparator"] = contrast
    return {"postings_by_employer": {k: len(v) // 2 for k, v in groups.items()}, "models": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, help="Prepared source cases for the four regression checks")
    parser.add_argument("--repeats", action="store_true", help="Include the two registered repeat fits")
    args = parser.parse_args()
    if args.repeats and not args.data:
        parser.error("--repeats requires --data")
    result = report(args.root)
    if args.data:
        result["regressions"] = regressions(args.root, args.data)
    if args.repeats:
        result["training_seeds"] = repeat_results(args.root, args.data)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
