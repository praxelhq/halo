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
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.root), indent=2) + "\n")
