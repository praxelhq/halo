"""Sum successful hosted decision receipts per study, including individual turns."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from data import read_rows

SUITES = ("hosted", "confirm-hosted", "praxy-hosted", "nyc-hosted", "rotations-hosted", "reviewed-hosted")


def totals(runs):
    by_suite = {}
    receipts = set()
    total_cost = Decimal(0)
    for suite in SUITES:
        cost = Decimal(0)
        count = 0
        for path in sorted((runs / suite).glob("*.jsonl")):
            for row in read_rows(path):
                for turn in row.get("turns", [row]):
                    if turn.get("error"):
                        continue
                    receipt = turn["receipt"]
                    if not receipt or receipt in receipts:
                        raise ValueError("Missing or duplicate successful request receipt.")
                    receipts.add(receipt)
                    cost += Decimal(str(turn["usage"]["cost"]))
                    count += 1
        by_suite[suite] = {"calls": count, "usd": str(cost)}
        total_cost += cost
    return {"suites": by_suite, "calls": len(receipts), "usd": str(total_cost)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(totals(args.runs), indent=2) + "\n")
