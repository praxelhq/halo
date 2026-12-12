"""Score whether both decisions are correct for each BoolQ question and its unrelated passage."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from decide_external import INDICES, MENU, SHIFT
from decide_report import ANSWERS, COMPARATORS, DRAWS, REQUIRED, SEED, _choices, _indexed, _paired, _text


def _pairs(cases):
    groups = defaultdict(dict)
    originals = {}
    shifted = dict(zip(INDICES, INDICES[SHIFT:] + INDICES[:SHIFT], strict=True))
    for key, row in cases.items():
        if not all(_text(row.get(k)) for k in ("group", "question", "state", "gold")) or row.get("criteria") != MENU:
            raise ValueError(f"Invalid question, group, passage or menu for {key}")
        view, group = row.get("view"), row["group"]
        if view not in ("full", "unrelated") or view in groups[group]:
            raise ValueError(f"Invalid or duplicate view for {key}")
        if row["gold"] not in (ANSWERS if view == "full" else {"desk"}):
            raise ValueError(f"Invalid answer for {key}")
        question = row.get("question_row")
        if not isinstance(question, int) or question not in shifted:
            raise ValueError(f"Unexpected source question for {key}")
        if row.get("passage_row") != (question if view == "full" else shifted[question]):
            raise ValueError(f"Unexpected passage index for {key}")
        if view == "full":
            originals[question] = row["state"]
        groups[group][view] = row
    if len(originals) != len(INDICES) or len(groups) != len(INDICES) or any(len(g) != 2 for g in groups.values()):
        raise ValueError("Expected a full and an unrelated passage for each of the 100 questions")
    if Counter(r["gold"] for r in cases.values()) != {"yes": 50, "no": 50, "desk": 100}:
        raise ValueError("Expected equal counts of affirmative and negative BoolQ answers")
    pairs = {}
    for group, rows in groups.items():
        full, unrelated = rows["full"], rows["unrelated"]
        if (
            full["question_row"] != unrelated["question_row"]
            or full["question"] != unrelated["question"]
            or full["state"] == unrelated["state"]
            or originals[unrelated["passage_row"]] != unrelated["state"]
        ):
            raise ValueError(f"Mismatched question or shifted passage in {group}")
        pairs[group] = full["id"], unrelated["id"]
    return pairs


def report(holdout, predictions):
    """Count a pair as successful only when both views returned the required choice."""
    cases = _indexed(holdout)
    pairs = _pairs(cases)
    paths = {p.stem: p for p in sorted(predictions.glob("*.jsonl"))}
    if not REQUIRED.issubset(paths):
        raise ValueError(f"Missing model receipts: {sorted(REQUIRED - paths.keys())}")
    models, scores = {}, {}
    for name, path in paths.items():
        choices = _choices(path, cases)
        hit = {key: choice == cases[key]["gold"] for key, choice in choices.items()}
        scores[name] = {group: hit[a] and hit[b] for group, (a, b) in pairs.items()}
        models[name] = {
            "receipts_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pairs_correct": sum(scores[name].values()),
            "full_correct": sum(hit[a] for a, _ in pairs.values()),
            "unrelated_correct": sum(hit[b] for _, b in pairs.values()),
            "correct": sum(hit.values()),
            "unsupported_guesses": sum(choices[b] in ANSWERS for _, b in pairs.values()),
            "unnecessary_followups": sum(choices[a] == "desk" for a, _ in pairs.values()),
            "provider_errors": sum(v is None for v in choices.values()),
            "full_provider_errors": sum(choices[a] is None for a, _ in pairs.values()),
            "unrelated_provider_errors": sum(choices[b] is None for _, b in pairs.values()),
        }
    for name, model in models.items():
        if name != "base":
            model["vs_base"] = _paired(scores[name], scores["base"], [sorted(pairs)], len(pairs))
    return {
        "holdout_sha256": hashlib.sha256(holdout.read_bytes()).hexdigest(),
        "pairs": len(pairs),
        "cases": len(cases),
        "missing_comparators": sorted(COMPARATORS - models.keys()),
        "bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "unit": "question with both passages",
            "metric": "pair success in percentage points, model minus base, inclusive percentile interval",
            "limitation": "Passages recur as unrelated controls for other questions.",
        },
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = report(args.holdout, args.predictions)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
