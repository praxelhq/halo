"""Report paired, agency-clustered support and first-action scores on the frozen NYC transfer task."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from data import read_rows, write_rows
from episodes import cases, execute

AMOUNT = re.compile(r"USD ([0-9,.]+) per (year|day|hour)")
HOURS = re.compile(r"\b(full-time|part-time)\b")


def request_if_missing(view):
    """A hand-written baseline that always obtains both records before it compares the terms."""
    menu = view["criteria"]
    state = view["state"].splitlines()
    employer = next((s for s in reversed(state) if "proposed pay range tops out" in s), None)
    person = next((s for s in reversed(state) if "need at least USD" in s), None)
    if not employer:
        return {"choice": next(k for k, v in menu.items() if "official pay and hours entry" in v)}
    if not person:
        return {"choice": next(k for k, v in menu.items() if "outstanding pay or hours" in v)}
    cost1, unit1 = AMOUNT.search(employer).groups()
    cost2, unit2 = AMOUNT.search(person).groups()
    if unit1 != unit2:
        raise ValueError("Input frequency does not match")
    compatible = HOURS.search(employer).group() == HOURS.search(person).group() and Decimal(
        cost1.replace(",", "")
    ) >= Decimal(cost2.replace(",", ""))
    return {"choice": "yes" if compatible else "no"}


def aggregate(records, roster):
    rows = {r["id"]: r for r in records if not r.get("error")}
    if rows.keys() != roster.keys() or len(rows) != len(records):
        raise ValueError("Incomplete or duplicate NYC episode set")
    terms = ["first_correct", "supported_answer", "premature_answer", "unnecessary_questions"]
    counters = defaultdict(Counter)
    for i, r in rows.items():
        stage = roster[i]["mode"]
        if stage == "partial":
            stage = "partial-decisive" if roster[i]["partial_decisive"] else "partial-unresolved"
        for key in ["overall", stage]:
            counters[key]["n"] += 1
            for t in terms:
                counters[key][t] += r[t]
    return dict(counters)


def paired(base, model, roster):
    b = {r["id"]: r["supported_answer"] for r in base}
    scores = defaultdict(list)
    for r in model:
        scores[roster[r["id"]]["agency"]].append(int(r["supported_answer"]) - int(b[r["id"]]))
    groups = [(sum(v), len(v)) for v in scores.values()]
    rng = random.Random(20261208)
    draws = []
    for _ in range(2000):
        s = rng.choices(groups, k=len(groups))
        draws.append(100 * sum(d for d, _ in s) / sum(n for _, n in s))
    draws.sort()
    return {
        "pp": round(100 * sum(d for d, _ in groups) / len(roster), 2),
        "bootstrap_95_pp": [round(draws[49], 2), round(draws[1949], 2)],
        "agencies": len(groups),
    }


def report(root, destination):
    roster = {r["id"]: r for r in cases("nyc")}
    reference = [execute(r, request_if_missing) for r in roster.values()]
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "request-if-missing.jsonl", reference)
    data = {"request-if-missing": reference}
    for model in ["base", "scale", "outcome", "whitecircle", "native"]:
        path = (
            root
            / "nyc"
            / model
            / ("episodes.jsonl" if model == "native" else "base.jsonl" if model == "base" else "trained.jsonl")
        )
        if path.exists():
            data[model] = read_rows(path)
    for path in sorted((root / "nyc-hosted").glob("*.jsonl")):
        data[path.stem] = read_rows(path)
    if len(data) != 10:
        raise ValueError(f"Expected ten complete systems including the reference baseline, received {list(data)}")
    result = {}
    for name, rows in data.items():
        result[name] = aggregate(rows, roster)
        result[name]["vs_base"] = paired(data["base"], rows, roster)
    (destination / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    report(args.runs, args.destination)
