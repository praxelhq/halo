"""Compare first actions on independent job-posting labels with posting-clustered uncertainty."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from data import read_rows, write_rows
from hiring.report import paired

FINGERPRINT = "c83c949b0768e87cef3a5edd0ab01fd70e5da4468f14b5c0da5b9e6b2fc6eaa5"


def field_majority(cases):
    counts = {}
    for item in cases:
        if item["split"] == "dev":
            counts.setdefault(item["field"], Counter())[item["gold"]] += 1
    return {field: min(freq, key=lambda label: (-freq[label], label)) for field, freq in counts.items()}


def summarize(rows, choices):
    correct = sum(choices[r["id"]] == r["gold"] for r in rows)
    missing = [r for r in rows if r["gold"] == "employer"]
    return {
        "correct": correct,
        "n": len(rows),
        "postings": len({r["group"] for r in rows}),
        "fields": {
            k: sum(choices[r["id"]] == r["gold"] for r in rows if r["field"] == k)
            for k in sorted({r["field"] for r in rows})
        },
        "missing": len(missing),
        "correct_when_missing": sum(choices[r["id"]] == "employer" for r in missing),
        "unsupported_verdicts": sum(choices[r["id"]] in {"yes", "no"} for r in missing),
    }


def report(data, root, dest, benefit=False, named=False):
    if hashlib.sha256(data.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("The reviewed cases have changed.")
    cases = read_rows(data)
    ids = {r["id"] for r in cases}
    dest.mkdir(parents=True, exist_ok=True)
    baseline = field_majority(cases)
    ref = dest / "field-majority.jsonl"
    write_rows(ref, [{"id": r["id"], "choice": baseline[r["field"]]} for r in cases])
    paths = {
        m: root / "reviewed" / m / "reviewed.jsonl" for m in ["base", "scale", "outcome", "whitecircle", "native"]
    }
    paths["field-majority"] = ref
    if benefit:
        paths["benefit"] = root / "reviewed/benefit/reviewed.jsonl"
    hosted = sorted((root / "reviewed-hosted").glob("*.jsonl"))
    if len(hosted) != 4:
        raise ValueError("Four hosted systems are required")
    paths.update({p.stem: p for p in hosted})
    if named:
        paths["native-named"] = root / "reviewed-named/native/reviewed.jsonl"
        for original in hosted:
            paths[original.stem + "-named"] = root / "reviewed-named-hosted" / original.name
    scores = {}
    for name, path in paths.items():
        rows = read_rows(path)
        successes = [r for r in rows if r.get("choice") and not r.get("error")]
        choices = {r["id"]: r["choice"] for r in successes}
        if choices.keys() != ids or len(choices) != len(successes):
            raise ValueError(f"Missing or duplicate reviewed decisions for {name}")
        if any(choices[r["id"]] not in r["criteria"] for r in cases):
            raise ValueError(f"Unrecognized choice from {name}")
        scores[name] = {"request_errors": len(rows) - len(successes)}
        for split in ("dev", "test"):
            subset = [r for r in cases if r["split"] == split]
            scores[name][split] = summarize(subset, choices)
        comparison = paired(paths["base"], path, [r for r in cases if r["split"] == "test"])
        comparison["postings"] = comparison.pop("rule_groups")
        scores[name]["test_vs_base"] = comparison
        if name.endswith("-named"):
            diff = paired(paths[name.removesuffix("-named")], path, [r for r in cases if r["split"] == "test"])
            diff["postings"] = diff.pop("rule_groups")
            scores[name]["test_vs_letter_keys"] = diff
    (dest / "summary.json").write_text(json.dumps(scores, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benefit", action="store_true")
    parser.add_argument("--named", action="store_true")
    args = parser.parse_args()
    report(args.data, args.runs, args.output, args.benefit, args.named)
