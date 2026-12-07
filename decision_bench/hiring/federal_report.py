"""Score visible and withheld employer terms using the frozen clarification multipliers."""

import argparse
import hashlib
import json
from pathlib import Path

from data import read_rows
from decision_policy import BENEFIT_MULTIPLIER, action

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
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if (
        hashlib.sha256(args.cases.read_bytes()).hexdigest()
        != "31ee5af4a40606dbdb07a3379338ff762656336dc06f446e56de9b4730e145aa"
    ):
        raise ValueError("Federal cases do not match the frozen inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report(read_rows(args.cases), args.runs), indent=2) + "\n")
