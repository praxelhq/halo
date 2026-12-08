"""Export public case predictions and provider usage, excluding private account and request identifiers."""

import argparse
import json
from pathlib import Path

from data import read_rows, write_rows

PUBLIC = {
    "review_sha256",
    "id",
    "group",
    "suite",
    "rotation",
    "model",
    "provider",
    "served",
    "order",
    "probs",
    "choice",
    "seconds",
    "attempts",
    "source",
    "first_correct",
    "answer_correct",
    "supported_answer",
    "unnecessary_questions",
    "premature_answer",
    "error",
    "request",
    "observation",
}


def safe(row):
    record = {key: value for key, value in row.items() if key in PUBLIC}
    if "usage" in row:
        record["usage"] = {k: row["usage"][k] for k in ("input_tokens", "output_tokens", "cost") if k in row["usage"]}
    if "turns" in row:
        record["turns"] = [safe(turn) for turn in row["turns"]]
    return record


def archive(src, dest):
    for path in sorted(src.rglob("*.jsonl")):
        rel = path.relative_to(src)
        if "clean-checkout" in rel.parts or rel.parts[0].startswith("whitecircle-verdicts"):
            continue
        if rel.parts[0] not in {
            "hosted",
            "praxy-hosted",
            "confirm-hosted",
            "metaencoder",
            "nyc",
            "nyc-hosted",
            "rotations-hosted",
            "reviewed",
            "reviewed-hosted",
            "reviewed-named",
            "reviewed-named-hosted",
            "federal",
            "federal-hosted",
            "federal-order-hosted",
            "worksite",
            "worksite-hosted",
        } and not rel.parts[0].endswith(("1701", "1702", "1703")):
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        write_rows(target, [safe(row) for row in read_rows(path)])
    (dest / "summary.json").write_text(
        json.dumps(json.loads((src / "summary.json").read_text()), indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    archive(a.runs, a.dest)
