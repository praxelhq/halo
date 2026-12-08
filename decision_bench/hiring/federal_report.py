"""Score visible and withheld employer terms using the frozen clarification multipliers."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from data import read_rows
from decision_policy import BENEFIT_MULTIPLIER, action
from hiring.report import paired_choices

MULTIPLIERS = {
    "base": 8,
    "scale": 64,
    "benefit": BENEFIT_MULTIPLIER,
    "native": 8,
    "typesafe_jev-1.14": 1,
    "google_gemini-decision-1": 1,
    "openai_gpt-6-luna-decisions": 2,
    "perplexity_pplx-decider-v1.3_free": 1,
}


def field_rule(state, question):
    """Read the three published USAJOBS field formats using only the model-visible inputs."""
    if "full-time" in question:
        field, target = "Work schedule", "Full-time"
    elif "occasional travel" in question:
        field, target = "Travel requirement", "Occasional travel"
    elif "starting annual salary" in question:
        field, target = "Starting salary", None
    else:
        raise ValueError("Unrecognized federal benchmark question")
    value = dict(line.split(": ", 1) for line in state.splitlines() if ": " in line).get(field)
    if value is None:
        return "employer"
    if target is None:
        match = re.fullmatch(r"\$([\d,]+\.\d{2}) per year", value)
        threshold = re.search(r"\$([\d,]+)", question)
        if match is None or threshold is None:
            raise ValueError("Unrecognized annual salary format")
        affirmative = float(match[1].replace(",", "")) >= float(threshold[1].replace(",", ""))
    else:
        affirmative = value == target
    return "yes" if affirmative else "no"


def measure(cases, predictions, multiplier):
    correct = set()
    unsupported = unnecessary = 0
    for row in cases:
        pred = predictions.get(row["id"])
        if pred is None:
            continue
        choice = action(pred, multiplier)
        if choice == row["gold"]:
            correct.add((row["group"], row["view"]))
        unsupported += row["view"] == "withheld" and choice in {"yes", "no"}
        unnecessary += row["view"] == "visible" and choice == "employer"
    postings = {r["group"] for r in cases}
    return {
        "complete_pairs": sum({(p, "visible"), (p, "withheld")} <= correct for p in postings),
        "postings": len(postings),
        "correct": len(correct),
        "expected": len(cases),
        "returned": len(predictions),
        "unsupported_when_withheld": unsupported,
        "unnecessary_on_visible": unnecessary,
    }


def report(cases, root):
    ids = {r["id"] for r in cases}
    results = {}
    for name, multiplier in MULTIPLIERS.items():
        path = (
            root / "federal-hosted" / (name + ".jsonl") if "_" in name else root / "federal" / name / "federal.jsonl"
        )
        if not path.exists():
            results[name] = {"status": "pending"}
            continue
        successes = [r for r in read_rows(path) if r.get("probs") and not r.get("error")]
        preds = {r["id"]: r for r in successes}
        if len(preds) != len(successes) or preds.keys() - ids:
            raise ValueError(f"Unknown or repeated decision for {name}")
        results[name] = {
            "status": "complete" if len(preds) == len(cases) else "incomplete",
            "multiplier": multiplier,
            "original": measure(cases, preds, 1),
            "calibrated": measure(cases, preds, multiplier),
        }
    rules = {r["id"]: {"choice": field_rule(r["state"], r["question"])} for r in cases}
    results["field-rule"] = {
        "status": "complete",
        "design": "post-hoc structured baseline",
        "original": measure(cases, rules, 1),
    }
    return results


def rotation_report(cases, root):
    ids = {r["id"] for r in cases}
    pairs = {}
    for r in cases:
        pairs.setdefault(r["group"], set()).add(r["id"])
    results = {}
    robust = {}
    for model, multiplier in MULTIPLIERS.items():
        if "_" in model:
            original = root / "federal-hosted" / (model + ".jsonl")
            rotated = root / "federal-order-hosted" / original.name
        else:
            original = root / "federal" / model / "federal.jsonl"
            rotated = original.with_name("rotations.jsonl")
        predictions = [{} for _ in range(4)]
        for path, allowed in [(original, {0}), (rotated, {1, 2, 3})]:
            for row in read_rows(path):
                rotation = row.get("rotation", 0)
                if rotation not in allowed or row["id"] not in ids:
                    raise ValueError(f"Unexpected case or order for {model}")
                if row.get("error") or not row.get("probs"):
                    continue
                if row["id"] in predictions[rotation]:
                    raise ValueError(f"Duplicate decision for {model}")
                predictions[rotation][row["id"]] = row
        by_order = [measure(cases, preds, multiplier) for preds in predictions]
        always_correct = {
            r["id"]
            for r in cases
            if all(r["id"] in preds and action(preds[r["id"]], multiplier) == r["gold"] for preds in predictions)
        }
        robust[model] = {posting: pair <= always_correct for posting, pair in pairs.items()}
        results[model] = {
            "multiplier": multiplier,
            "calibrated_by_rotation": by_order,
            "pairs_correct_in_every_order": sum(robust[model].values()),
            "postings": len(pairs),
        }
    # One observation per posting; resample agencies with every posting they contributed.
    postings = [{"id": r["group"], "group": r["agency"], "gold": True} for r in cases if r["view"] == "visible"]
    challenger = robust["benefit"]
    for model, other in robust.items():
        if model == "benefit":
            continue
        paired = paired_choices(other, challenger, postings)
        paired["agencies"] = paired.pop("rule_groups")
        paired["challenger_only"] = sum(challenger[p] and not other[p] for p in pairs)
        paired["comparator_only"] = sum(other[p] and not challenger[p] for p in pairs)
        results[model]["challenger_minus_comparator"] = paired
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rotations", action="store_true")
    args = p.parse_args()
    if (
        hashlib.sha256(args.cases.read_bytes()).hexdigest()
        != "31ee5af4a40606dbdb07a3379338ff762656336dc06f446e56de9b4730e145aa"
    ):
        raise ValueError("Federal cases do not match the frozen inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluate = rotation_report if args.rotations else report
    args.output.write_text(json.dumps(evaluate(read_rows(args.cases), args.runs), indent=2) + "\n")
