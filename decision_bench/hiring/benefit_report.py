"""Apply the prespecified paired-curriculum development rule after all three seeds finish."""

import argparse
import hashlib
import json
from pathlib import Path

from data import read_rows
from episodes import cases
from nyc_report import aggregate, paired
from score import interactive, summarize

EXPECTED_DEV = "8c130ddaa6cb9c084aaad84f2e7775ebf8f8a91f50ccc7381f8ccb0f6843fabc"


def report(runs, data, control_seeds=()):
    benefit = data / "benefit/benefit-dev.jsonl"
    if hashlib.sha256(benefit.read_bytes()).hexdigest() != EXPECTED_DEV:
        raise ValueError("The benefit development set differs from the frozen version.")
    suites = {"benefit": read_rows(benefit), "sharc": read_rows(data / "sharc-dev.jsonl")}
    ids = {r["id"] for rows in suites.values() for r in rows}
    results = {}
    deltas = {s: [] for s in suites}
    matched_deltas = {s: [] for s in suites}
    for seed in (1701, 1702, 1703):
        folder = runs / f"benefit-{seed}"
        scores = {}
        models = {m: folder / (m + ".jsonl") for m in ["base", "previous", "trained"]}
        if seed in control_seeds:
            models["matched_control"] = runs / f"benefit-control-{seed}" / "trained.jsonl"
        for model, file in models.items():
            rows = read_rows(file)
            if len(rows) != len(ids) or {r["id"] for r in rows} != ids or any(r.get("error") for r in rows):
                raise ValueError(f"Incomplete or duplicate {model} predictions at seed {seed}")
            scores[model] = summarize(file, suites)
        results[seed] = scores
        for suite in suites:
            deltas[suite].append(scores["trained"][suite]["correct"] - scores["previous"][suite]["correct"])
            if seed in control_seeds:
                matched_deltas[suite].append(
                    scores["trained"][suite]["correct"] - scores["matched_control"][suite]["correct"]
                )
    advance = sum(deltas["benefit"]) > 0 and sum(deltas["sharc"]) >= -3 and sum(v > 0 for v in deltas["benefit"]) >= 2
    result = {"seeds": results, "paired_differences": deltas, "advance_to_independent_evaluation": advance}
    if control_seeds:
        result["position_matched_control_seeds"] = sorted(control_seeds)
        result["differences_vs_position_matched_control"] = matched_deltas
    return result


def follow_up(runs, data):
    suite = {name: read_rows(data / (name + ".jsonl")) for name in ["sharc-test", "confirm"]}
    suite["wanli90"] = read_rows(data.parent / "wanli90.jsonl")
    model = runs / "benefit-1701"
    fixed = summarize(model / "probe.jsonl", suite)
    fixed.update(
        summarize(model / "transfer/trained-fixture.jsonl", {"fixture": read_rows(data / "jev-fixture.jsonl")})
    )
    praxy = interactive(model / "transfer/trained.jsonl", [r["id"] for r in cases("praxy")])
    for result in [*fixed.values(), praxy]:
        if result["returned"] != result["expected"]:
            raise ValueError("Incomplete follow-up results")
    roster = {r["id"]: r for r in cases("nyc")}
    city = read_rows(runs / "nyc/benefit/trained.jsonl")
    scores = aggregate(city, roster)
    scores["vs_previous"] = paired(read_rows(runs / "nyc/scale/trained.jsonl"), city, roster)
    return {"fixed": fixed, "praxy": praxy, "nyc": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--follow-up", action="store_true")
    parser.add_argument("--order-control", action="store_true")
    parser.add_argument("--control-seeds", nargs="+", type=int, choices=(1701, 1702, 1703))
    args = parser.parse_args()
    if args.control_seeds and not args.order_control:
        parser.error("--control-seeds requires --order-control")
    control_seeds = (args.control_seeds or (1701, 1702, 1703)) if args.order_control else ()
    result = report(args.runs, args.datasets, control_seeds)
    if args.follow_up:
        if not result["advance_to_independent_evaluation"]:
            raise ValueError("The candidate did not meet the development criteria")
        result["follow_up"] = follow_up(args.runs, args.datasets)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
