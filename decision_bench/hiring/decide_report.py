"""Score one decision per case and compare models on matched groups within each held-out domain."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

from data import read_rows

ANSWERS = frozenset(("yes", "no"))
SOURCES = frozenset(("person", "desk"))
VIEWS = ("complete", "decisive", "person", "desk")
REQUIRED = frozenset(("base", "scale", "decide"))
COMPARATORS = frozenset(("jev", "gemini", "native", "openai", "perplexity"))
SEED = 20261213
DRAWS = 2000


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _indexed(path):
    rows = {}
    for row in read_rows(path):
        if not isinstance(row, dict) or not _text(row.get("id")):
            raise ValueError(f"{path.name} requires a nonempty string id on every row")
        if row["id"] in rows:
            raise ValueError(f"Duplicate id {row['id']} in {path.name}")
        rows[row["id"]] = row
    return rows


def _cases(path):
    cases = _indexed(path)
    groups = defaultdict(dict)
    domains = defaultdict(set)
    for key, row in cases.items():
        if not all(_text(row.get(k)) for k in ("state", "question", "domain", "group", "view", "gold")):
            raise ValueError(f"Missing or malformed case fields for {key}")
        menu = row.get("criteria")
        if not isinstance(menu, dict) or menu.keys() != ANSWERS | SOURCES or not all(map(_text, menu.values())):
            raise ValueError(f"Invalid four-action menu for {key}")
        group, view = row["group"], row["view"]
        if view not in VIEWS or row["gold"] not in ({view} if view in SOURCES else ANSWERS):
            raise ValueError(f"Incompatible view and answer for {key}")
        if view in groups[group]:
            raise ValueError(f"Duplicate view {view} for group {group}")
        groups[group][view] = key
        domains[row["domain"]].add(group)

    if len(groups) != 40 or any(set(views) != set(VIEWS) for views in groups.values()):
        raise ValueError("Expected 40 groups, each with one case per view")
    if len(domains) != 4 or any(len(ids) != 10 for ids in domains.values()):
        raise ValueError("Expected four domains with ten disjoint groups each")
    return cases, groups, {d: sorted(ids) for d, ids in sorted(domains.items())}


def _choices(path, cases):
    rows = _indexed(path)
    if rows.keys() != cases.keys():
        raise ValueError(f"Case IDs differ in {path.name}: {sorted(rows.keys() ^ cases.keys())}")
    choices = {}
    for key, row in rows.items():
        choice, error = row.get("choice"), row.get("error")
        if "group" in row and row["group"] != cases[key]["group"]:
            raise ValueError(f"Wrong group for {key} in {path.name}")
        if error is not None:
            if not _text(error) or choice is not None:
                raise ValueError(f"Expected only an error for {key} in {path.name}")
        elif not _text(choice) or choice not in cases[key]["criteria"]:
            raise ValueError(f"Invalid choice for {key} in {path.name}")
        choices[key] = choice
    return choices


def _counts(rows, choices):
    counts = Counter()
    for row in rows:
        gold, choice = row["gold"], choices[row["id"]]
        counts["n"] += 1
        counts["requires_followup"] += gold in SOURCES
        counts["answerable"] += gold in ANSWERS
        counts["correct"] += choice == gold
        counts["provider_errors"] += choice is None
        counts["unsupported_guesses"] += gold in SOURCES and choice in ANSWERS
        counts["wrong_source"] += gold in SOURCES and choice in SOURCES and choice != gold
        counts["unnecessary_followups"] += gold in ANSWERS and choice in SOURCES
        counts["incorrect_answers"] += gold in ANSWERS and choice in ANSWERS and choice != gold
    return dict(counts)


def _paired(scores, reference, strata, n):
    # A draw keeps all four cases together and uses the same groups for both models.
    differences = [[scores[g] - reference[g] for g in groups] for groups in strata]
    rng = random.Random(SEED)
    draws = [100 * sum(sum(rng.choices(ds, k=len(ds))) for ds in differences) / n for _ in range(DRAWS)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return {
        "pp": 100 * (sum(scores.values()) - sum(reference.values())) / n,
        "bootstrap_95_pp": [round(cuts[0], 3), round(cuts[-1], 3)],
    }


def report(holdout, predictions):
    """Count explicit provider errors as wrong and reject missing or conflicting receipts."""
    cases, groups, domains = _cases(holdout)
    paths = {p.stem: p for p in sorted(predictions.glob("*.jsonl"))}
    if not REQUIRED.issubset(paths):
        raise ValueError(f"Missing model receipts: {sorted(REQUIRED - paths.keys())}")
    models, scores = {}, {}
    for name, path in paths.items():
        choices = _choices(path, cases)
        scores[name] = {
            g: sum(choices[key] == cases[key]["gold"] for key in views.values()) for g, views in groups.items()
        }
        models[name] = {
            "receipts_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "overall": _counts(cases.values(), choices),
            "groups_correct": sum(v == len(VIEWS) for v in scores[name].values()),
            "by_domain": {
                d: _counts((cases[key] for g in ids for key in groups[g].values()), choices)
                for d, ids in domains.items()
            },
            "by_view": {v: _counts((cases[views[v]] for views in groups.values()), choices) for v in VIEWS},
        }
    for name, model in models.items():
        for ref in ("base", "decide"):
            if name != ref:
                model[f"vs_{ref}"] = _paired(scores[name], scores[ref], domains.values(), len(cases))
    return {
        "holdout_sha256": hashlib.sha256(holdout.read_bytes()).hexdigest(),
        "groups": len(groups),
        "cases": len(cases),
        "missing_comparators": sorted(COMPARATORS - models.keys()),
        "bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "unit": "group of four views",
            "stratum": "domain",
            "metric": "exact accuracy in percentage points, model minus reference, inclusive percentile interval",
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
