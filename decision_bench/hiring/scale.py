"""Build the larger follow-up curriculum from training rules and fictional scheduling decisions."""

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

from curriculum import generated
from data import SHA, digest, norm, ordered, project, prompt, write_rows


def build(archive, out):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected ShARC input")
    with zipfile.ZipFile(archive) as z:
        parts = {s: json.loads(z.read(f"sharc1-official/json/sharc_{s}.json")) for s in ("train", "dev", "test")}
    forbidden = {norm(r["snippet"]) for s in ("dev", "test") for r in parts[s]}
    counts, trees, examples = Counter(), Counter(), []
    for r in sorted(parts["train"], key=lambda r: digest("halo-scale/v1/" + r["utterance_id"])):
        item = project(r)
        if counts[item["gold"]] >= 448 or norm(r["snippet"]) in forbidden or trees[r["tree_id"]] >= 12:
            continue
        if len(item["state"]) + len(item["question"]) > 2300:
            continue
        counts[item["gold"]] += 1
        trees[r["tree_id"]] += 1
        examples.append(item)
    if sorted(counts.values()) != [448] * 4:
        raise ValueError(f"Unbalanced training subset: {counts}")
    # Exercise a second choice after observation; the first action and response are visible in the next state.
    for row in generated(start=3200, with_outcome=True):
        examples.append(row)
    for row in generated(start=4200, with_outcome=True):
        if row["gold"] in {"candidate", "schedule"}:
            row["state"] += "\n" + row["criteria"][row["gold"]] + "\n" + row["observation"][row["gold"]]
            row["criteria"] = {k: v for k, v in row["criteria"].items() if k != row["gold"]}
            row["gold"] = row["terminal"]
        examples.append(row)
    random.Random(1208).shuffle(examples)
    rows = []
    for r in examples:
        keys = ordered(r, 0)
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": prompt(r, keys)},
                    {"role": "assistant", "content": chr(65 + keys.index(r["gold"]))},
                ]
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "sft.jsonl", rows)
    write_rows(out / "training-items.jsonl", examples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.archive, a.output)
