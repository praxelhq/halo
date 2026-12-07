"""Construct a same-order control for the benefit curriculum using the previous training examples."""

import argparse
from collections import Counter
from pathlib import Path


def build(previous, candidate, destination):
    old = previous.read_bytes().splitlines()
    new = candidate.read_bytes().splitlines()
    shared = set(old) & set(new)
    if (
        len(set(old)) != len(old)
        or len(set(new)) != len(new)
        or (len(old), len(new), len(shared)) != (2048, 2048, 1792)
    ):
        raise ValueError("Expected two unique 2,048-row inputs with 1,792 identical shared examples")
    replacements = iter(row for row in old if row not in shared)
    comparison = [row if row in shared else next(replacements) for row in new]
    if Counter(comparison) != Counter(old) or sum(a == b for a, b in zip(new, comparison, strict=True)) != len(shared):
        raise ValueError("Matched training slots or original curriculum contents changed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"\n".join(comparison) + b"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.previous, args.candidate, args.output)
