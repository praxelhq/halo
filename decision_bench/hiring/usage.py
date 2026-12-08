"""Sum successful hosted decision receipts per study, including individual turns."""

import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from data import read_rows

SUITES = (
    "hosted",
    "confirm-hosted",
    "praxy-hosted",
    "nyc-hosted",
    "rotations-hosted",
    "reviewed-hosted",
    "reviewed-named-hosted",
    "federal-hosted",
    "federal-order-hosted",
    "worksite-hosted",
)


def totals(runs):
    by_suite = {}
    receipts = set()
    decisions = set()
    total_cost = Decimal(0)
    served = defaultdict(Counter)
    for suite in SUITES:
        cost = Decimal(0)
        count = 0
        for path in sorted((runs / suite).glob("*.jsonl")):
            for row in read_rows(path):
                for step, turn in enumerate(row.get("turns", [row])):
                    if turn.get("error"):
                        continue
                    key = (suite, path.stem, row["id"], row.get("rotation", 0), step)
                    if key in decisions:
                        raise ValueError("Duplicate successful decision.")
                    decisions.add(key)
                    receipt = turn.get("receipt")
                    if receipt:
                        if receipt in receipts:
                            raise ValueError("Duplicate provider receipt.")
                        receipts.add(receipt)
                    cost += Decimal(str(turn["usage"]["cost"]))
                    served[turn["model"]][turn["served"]] += 1
                    count += 1
        by_suite[suite] = {"calls": count, "usd": str(cost)}
        total_cost += cost
    return {
        "suites": by_suite,
        "calls": len(decisions),
        "usd": str(total_cost),
        "served_versions": dict(sorted(served.items())),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(totals(args.runs), indent=2) + "\n")
