"""Run externally labeled cases against native Decisions endpoints with the capped benchmark key."""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import read_rows
from hosted import MODELS, one


def compare(model, key, suite, directory, *, named=False):
    out = directory / (model.replace("/", "_").replace(":", "_") + ".jsonl")
    done = {r["id"] for r in read_rows(out) if "probs" in r} if out.exists() else set()
    errors = 0
    with out.open("a", buffering=1) as f:
        for row in read_rows(suite):
            if row["id"] in done:
                continue
            result = one(key, model, row, 0, named=named)
            result["suite"] = suite.stem
            f.write(json.dumps(result) + "\n")
            errors = errors + 1 if "error" in result else 0
            if errors >= 4:
                print(model, result.get("error"), flush=True)  # noqa: T201 -- CLI progress
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("suites", nargs="+", type=Path)
    p.add_argument("--named", action="store_true", help="Pass caller-defined action names directly as API choice keys")
    a = p.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=15) as stream:
        info = json.load(stream)["data"]
    if info.get("limit") is None or info["limit"] > 2 or info["limit_remaining"] <= 0:
        raise SystemExit("Expected a funded key with a hard limit of at most $2")
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        for suite in a.suites:
            for f in [pool.submit(compare, m, key, suite, a.out, named=a.named) for m in MODELS]:
                f.result()
