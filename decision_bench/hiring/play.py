"""Replay the interactive evidence task with a Meta checkpoint or a hosted decision model."""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import ordered, read_rows
from episodes import cases, execute
from hosted import MODELS, one


def run(source, predict, destination):
    rows = list(cases(source))
    done = {r["id"] for r in read_rows(destination) if not r.get("error")} if destination.is_file() else set()
    with destination.open("a", buffering=1) as stream:
        for case in rows:
            if case["id"] in done:
                continue
            result = execute(case, predict)
            if any("error" in turn for turn in result["turns"]):
                result["error"] = True
            stream.write(json.dumps(result) + "\n")
            if result.get("error"):
                raise RuntimeError("Provider failure; previous successful episodes are resumable.")


def batch(source, out, model=None, adapter=None):
    out.mkdir(parents=True, exist_ok=True)
    if model:
        from decide import GlimmerChoices  # noqa: PLC0415 -- loaded only inside the GPU image

        chooser = GlimmerChoices(model, adapter)

        def predict(row):
            keys = ordered(row, 0)
            return chooser.decide(row["state"], row["question"], {k: row["criteria"][k] for k in keys})

        run(source, predict, out / ("trained.jsonl" if adapter else "base.jsonl"))
        return
    key = os.environ["OPENROUTER_API_KEY"]
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=15) as stream:
        info = json.load(stream)["data"]
    if info.get("limit") is None or info["limit"] > 2 or info["limit_remaining"] <= 0:
        raise SystemExit("Use the funded capped benchmark key")

    def hosted_model(name):
        run(source, lambda row: one(key, name, row, 0), out / (name.replace("/", "_").replace(":", "_") + ".jsonl"))

    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        list(pool.map(hosted_model, MODELS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["notices", "praxy", "nyc"])
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint")
    p.add_argument("--adapter")
    args = p.parse_args()
    batch(args.source, args.output, args.checkpoint, args.adapter)
