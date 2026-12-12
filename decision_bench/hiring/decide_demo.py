"""Build the read-only policy replay from the exact predictions that produced the report."""

import argparse
import hashlib
import json
from pathlib import Path

from data import read_rows
from decide_report import report

LABELS = {
    "base": "Base Muse",
    "scale": "Hiring adapter",
    "decide": "Muse Decide",
    "native": "MetaEncoder",
    "jev": "Jev",
    "gemini": "Gemini Decision",
    "openai": "OpenAI Decisions",
    "perplexity": "Perplexity Decider",
}


def build(cases, results, output):
    rows = read_rows(cases)
    saved = json.loads((results / "decide-test.json").read_text())
    usage = saved.pop("openrouter")
    directory = results / "decide-test"
    if report(cases, directory) != saved:
        raise ValueError("The recorded scores or inputs changed")
    predictions = {}
    for name in LABELS:
        path = directory / (name + ".jsonl")
        if hashlib.sha256(path.read_bytes()).hexdigest() != saved["models"][name]["receipts_sha256"]:
            raise ValueError("Prediction hash mismatch")
        predictions[name] = {r["id"]: r.get("choice") for r in read_rows(path)}
    for r in rows:
        r["predictions"] = {name: choices[r["id"]] for name, choices in predictions.items()}
    replay = {
        "models": LABELS,
        "cases": rows,
        "hosted_calls": usage["calls"],
        "note": "Muse Decide uses the prespecified seed 1701. The comparison uses raw choices without calibration.",
    }
    output.write_text("window.DECISIONS = " + json.dumps(replay, ensure_ascii=False, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "results", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.cases, args.results, args.output)
