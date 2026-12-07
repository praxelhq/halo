"""Freeze a separate ShARC confirmation set from rules never used in the main benchmark."""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

from data import SHA, digest, hashlib, norm, project, read_rows, write_rows


def build(archive, pilot, output):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected ShARC archive")
    with zipfile.ZipFile(archive) as z:
        parts = {s: json.loads(z.read(f"sharc1-official/json/sharc_{s}.json")) for s in ("train", "dev", "test")}
    pilot_trees = {r["group"] for r in read_rows(pilot)}
    blocked = {norm(r["snippet"]) for split in ["train", "dev"] for r in parts[split]}
    blocked.update(norm(r["snippet"]) for r in parts["test"] if r["tree_id"] in pilot_trees)
    used = Counter()
    sample = []
    for r in sorted(parts["test"], key=lambda r: digest("halo-hiring-confirm/v1/" + r["utterance_id"])):
        doc = norm(r["snippet"])
        if doc in blocked or used[doc] >= 4 or r["tree_id"] in pilot_trees:
            continue
        sample.append(project(r))
        used[doc] += 1
        if len(sample) == 320:
            break
    if len(sample) != 320:
        raise ValueError("Insufficient disjoint rules")
    write_rows(output, sample)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("pilot_test", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.archive, a.pilot_test, a.output)
