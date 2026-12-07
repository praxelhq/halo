"""Repeatedly score the manifest's secondary points from one fixed model load, without response caching."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from data import ordered, read_rows
from episodes import cases, execute


def run(model, datasets, selected, repeats):
    suites = {name: read_rows(datasets / (name + ".jsonl")) for name in ["sharc-dev", "sharc-test", "confirm"]}
    suites["wanli90"] = read_rows(datasets.parent / "wanli90.jsonl")
    if selected:
        suites["jev-fixture"] = read_rows(datasets / "jev-fixture.jsonl")
        suites["reviewed-test"] = [r for r in read_rows(datasets / "reviewed.jsonl") if r["split"] == "test"]

    def predict(row):
        menu = {k: row["criteria"][k] for k in ordered(row, 0)}
        return model.decide(row["state"], row["question"], menu)

    receipts = []
    for index in range(repeats):
        start = time.monotonic()
        scores = {}
        choices = []
        for suite, roster in suites.items():
            decisions = [predict(row)["choice"] for row in roster]
            scores[suite] = [sum(c == r["gold"] for c, r in zip(decisions, roster, strict=True)), len(roster)]
            choices.extend([r["id"], c] for r, c in zip(roster, decisions, strict=True))
        if selected:
            for source in ["praxy", "nyc"]:
                episodes = [execute(case, predict) for case in cases(source)]
                for field in ["first_correct", "supported_answer"]:
                    scores[source + "-" + field] = [sum(row[field] for row in episodes), len(episodes)]
                choices.extend([r["id"], [t["choice"] for t in r["turns"]]] for r in episodes)
        receipts.append(
            {
                "repeat": index + 1,
                "scores": scores,
                "seconds": round(time.monotonic() - start, 3),
                "semantic_choices_sha256": hashlib.sha256(
                    json.dumps(choices, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        )
    return receipts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("datasets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--adapter")
    p.add_argument("--selected", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    from decide import GlimmerChoices  # noqa: E402, PLC0415

    model = GlimmerChoices(a.checkpoint, a.adapter)
    a.output.write_text(json.dumps(run(model, a.datasets, a.selected, a.repeats), indent=2) + "\n")
