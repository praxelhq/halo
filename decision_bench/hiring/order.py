"""Measure sensitivity to four rotations of an unchanged four-action menu."""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import ordered, read_rows
from hosted import MODELS, one


def evaluate(suites, predict, out, workers=1):
    done = {(r["id"], r["rotation"]) for r in read_rows(out) if "choice" in r} if out.is_file() else set()
    jobs = []
    for path in suites:
        for row in read_rows(path):
            if len(row["criteria"]) != 4:
                raise ValueError("Order study requires four alternatives")
            jobs.extend((path.stem, row, i) for i in (1, 2, 3) if (row["id"], i) not in done)

    def decide(job):
        suite, row, rotation = job
        ans = predict(row, rotation)
        if not ans.get("choice"):
            raise RuntimeError(f"Unsuccessful request: {ans.get('error')}")
        return {"id": row["id"], "group": row["group"], "suite": suite, "rotation": rotation, **ans}

    with out.open("a", buffering=1) as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(jobs), 16):
            batch = jobs[offset : offset + 16]
            results = map(decide, batch) if workers == 1 else pool.map(decide, batch)
            for result in results:
                f.write(json.dumps(result) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("suites", type=Path, nargs="+")
    p.add_argument("--checkpoint")
    p.add_argument("--adapter")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.checkpoint:
        from decide import GlimmerChoices  # noqa: PLC0415

        model = GlimmerChoices(a.checkpoint, a.adapter)

        def local(row, rotation):
            return model.decide(row["state"], row["question"], {k: row["criteria"][k] for k in ordered(row, rotation)})

        evaluate(a.suites, local, a.output / ("trained.jsonl" if a.adapter else "base.jsonl"))
        return
    key = os.environ["OPENROUTER_API_KEY"]
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=20) as resp:
        info = json.load(resp)["data"]
    if info.get("limit") is None or info["limit"] > 2 or info["limit_remaining"] <= 0:
        raise ValueError("Expected funded, capped benchmark key")

    def run(name):
        evaluate(
            a.suites,
            lambda row, i: one(key, name, row, i),
            a.output / (name.replace("/", "_").replace(":", "_") + ".jsonl"),
            workers=4,
        )

    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        list(pool.map(run, MODELS))


if __name__ == "__main__":
    main()
