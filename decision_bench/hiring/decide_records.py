"""Build the development decision and public transfer records without private request IDs."""

import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from archive import safe
from data import ordered, read_rows, write_rows
from decide_extra_report import report as external_report
from decide_report import report
from hosted import MODELS

SEEDS = (1701, 1702, 1703)
HOSTED = ("jev", "gemini", "perplexity", "openai")
MODELS_LOCAL = ("base", "scale", "decide", "decide-1702", "decide-1703", "native")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _counts(cases, predictions):
    expected = {r["id"]: r["gold"] for r in read_rows(cases)}
    if Counter(r["id"] for r in predictions) != Counter(expected.keys()):
        raise ValueError(f"Missing or duplicate predictions for {cases.name}")
    return sum(r["choice"] == expected[r["id"]] for r in predictions)


def development(data, runs, dest):
    suites = [data / "decide-v1/decide-dev.jsonl", data / "sharc-dev.jsonl"]
    decisions = []
    for seed in SEEDS:
        folder = runs / f"fit-{seed}"
        if (folder / "training-data.sha256").read_text().strip() != _hash(data / "decide-v1/sft.jsonl"):
            raise ValueError("Training digest mismatch")
        state = json.loads((folder / "adapter/trainer_state.json").read_text())
        if state["global_step"] != 125 or state["epoch"] < 0.99:
            raise ValueError("Incomplete SFT run")
        row = {
            "seed": seed,
            "steps": state["global_step"],
            "adapter_sha256": _hash(folder / "adapter/adapter_model.safetensors"),
        }
        for model in ("base", "original", "trained"):
            records = [safe(r) for r in read_rows(folder / f"{model}.jsonl")]
            write_rows(dest / f"{model}-{seed}.jsonl", records)
            row[model] = {path.stem: _counts(path, [r for r in records if r["suite"] == path.stem]) for path in suites}
        decisions.append(row)
    advances = [r["trained"]["decide-dev"] > r["original"]["decide-dev"] for r in decisions]
    delta = sum(r["trained"]["sharc-dev"] - r["original"]["sharc-dev"] for r in decisions)
    return {
        "seeds": decisions,
        "designated_seed": 1701,
        "input_sha256": _hash(data / "decide-v1/sft.jsonl"),
        "sharc_delta_total": delta,
        "advance": advances[0] and sum(advances) >= 2 and delta >= -9,
    }


def transfer(data, runs, dest):
    if not (dest / "development.json").is_file():
        raise ValueError("Record the development decision before scoring the transfer sets")
    for suite, scorer in (("decide-test", report), ("decide-external", external_report)):
        labels = data / "decide-v1" / f"{suite}.jsonl"
        menus = {r["id"]: ordered(r, 0) for r in read_rows(labels)}
        target = dest / suite
        target.mkdir(exist_ok=True)
        counts, receipts, cost = Counter(), set(), Decimal(0)
        for name, model in zip(HOSTED, MODELS, strict=True):
            filename = model.replace("/", "_").replace(":", "_") + ".jsonl"
            records = read_rows(runs / f"{suite}-hosted" / filename)
            for row in records:
                if row["model"] != model or row["order"] != menus[row["id"]] or row["rotation"] != 0:
                    raise ValueError("Hosted model, order or rotation mismatch")
                if row.get("error"):
                    continue
                if not row.get("receipt") or row["receipt"] in receipts:
                    raise ValueError("Duplicate or missing receipt")
                receipts.add(row["receipt"])
                cost += Decimal(str(row["usage"]["cost"]))
                counts[row["served"]] += 1
            write_rows(target / f"{name}.jsonl", [safe(r) for r in records])
        for name in MODELS_LOCAL:
            src = runs / "transfer" / name / (f"{suite}.jsonl" if name == "native" else "combined.jsonl")
            rows = [safe(r) for r in read_rows(src) if r["suite"] == suite]
            write_rows(target / f"{name}.jsonl", rows)
        summary = scorer(labels, target)
        summary["openrouter"] = {"calls": len(receipts), "usd": str(cost), "versions": counts}
        _write(dest / f"{suite}.json", summary)

    regression = {}
    records = read_rows(runs / "transfer/decide/combined.jsonl")
    paths = [data / f"{name}.jsonl" for name in ("sharc-test", "confirm", "reviewed", "worksite")]
    for path in [*paths, data.parent / "wanli90.jsonl"]:
        rows = [safe(r) for r in records if r["suite"] == path.stem]
        _counts(path, rows)
        labels = [r for r in read_rows(path) if r.get("split", "test") == "test"]
        answers = {r["id"]: r["choice"] for r in rows}
        correct = Counter(r["group"] for r in labels if answers[r["id"]] == r["gold"])
        regression[path.stem] = {"correct": sum(correct.values()), "n": len(labels), "source_sha256": _hash(path)}
        if path.stem == "worksite":
            regression[path.stem]["pairs_correct"] = sum(n == 2 for n in correct.values())
        write_rows(dest / f"regression-{path.stem}.jsonl", rows)
    _write(dest / "regression.json", regression)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["development", "transfer"])
    for field in ("data", "runs", "dest"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    if args.phase == "development":
        _write(args.dest / "development.json", development(args.data, args.runs, args.dest))
    else:
        transfer(args.data, args.runs, args.dest)
