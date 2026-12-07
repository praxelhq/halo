"""Prepare and combine matched off-policy action groups for Halo offline GRPO."""

import argparse
from pathlib import Path

from curriculum import generated
from data import ordered, prompt, read_rows, write_rows


def groups():
    # Separate fictional requisitions from the SFT curriculum and all evaluation sets.
    for row in generated(start=7800, with_outcome=True):
        keys = ordered(row, 0)
        completions = [[{"role": "assistant", "content": chr(65 + j)}] for j in range(len(keys))]
        # A terminal action receives outcome credit for a correct verdict, including a lucky guess.
        # A request gets outcome credit if the next state makes a correct verdict possible.
        # Redundant requests can consequently receive outcome credit when evidence is already complete.
        complete = row["gold"] in {"compatible", "incompatible"}
        reward = [
            float(k == row["terminal"] if k in {"compatible", "incompatible"} else (complete or k == row["gold"]))
            for k in keys
        ]
        yield {
            "id": row["id"],
            "prompt": [{"role": "user", "content": prompt(row, keys)}],
            "completions": completions,
            "rewards": reward,
        }


def combine(control, verdicts, out):
    rows = read_rows(control)
    records = read_rows(verdicts)
    scored = {r["id"]: r for r in records}
    if len(records) != len(scored) or len(rows) != len(scored) or {r["id"] for r in rows} != scored.keys():
        raise ValueError("The control and scored data must cover the identical groups.")
    result = []
    for r in rows:
        wc = scored[r["id"]]
        if wc["prompt"] != r["prompt"] or wc["completions"] != r["completions"]:
            raise ValueError("Scorer coverage differs; repeat the scoring step.")
        rs = wc["rewards"]
        if len(rs) != len(r["rewards"]) or any(not 0 <= x <= 1 for x in rs):
            raise ValueError("Invalid White Circle reward")
        result.append({**r, "rewards": [(a + b) / 2 for a, b in zip(r["rewards"], rs, strict=True)]})
    write_rows(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--control", type=Path)
    p.add_argument("--whitecircle", type=Path)
    a = p.parse_args()
    if bool(a.control) != bool(a.whitecircle):
        p.error("Supply both matched inputs or neither.")
    if a.control:
        combine(a.control, a.whitecircle, a.output)
    else:
        write_rows(a.output, groups())
