"""Evaluate the raw decision policy on two reproducible transfer sets, one model at a time."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from ask import load_model
from data import ordered, read_rows, write_rows
from decide_external import CACHE, source
from decide_external import cases as external_cases
from decide_holdout import cases

CHECKSUMS = {
    "decide-test": "967efdcf0fe30164d2aee1e1b6c4c001ed9129dbcfeab725fb0cb7c65df11826",
    "decide-external": "d97f98db22e2962c414e08bbb1368194fee5bbe7eb77cb1b400e8dd53ccb8c38",
}


def materials(directory, external):
    paths = [directory / "decide-test.jsonl"]
    write_rows(paths[0], cases())
    if external:
        paths.append(directory / "decide-external.jsonl")
        write_rows(paths[1], external_cases(source(CACHE)))
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[path.stem]:
            raise ValueError(f"Unexpected transfer input {path.name}")
    return paths


def evaluate(model, path, out):
    answers, hits, groups = [], 0, defaultdict(list)
    for row in read_rows(path):
        keys = ordered(row, 0)
        scores = model.decide(row["state"], row["question"], {k: row["criteria"][k] for k in keys})
        answers.append({"id": row["id"], "group": row["group"], "suite": path.stem, **scores})
        correct = scores["choice"] == row["gold"]
        hits += correct
        groups[row["group"]].append(correct)
    write_rows(out, answers)
    return {
        "correct": hits,
        "n": len(answers),
        "complete_groups": sum(all(v) for v in groups.values()),
        "groups": len(groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=["base", "primary", "decide"], default="decide")
    parser.add_argument("--checkpoint", help="Local copy of the pinned base model")
    parser.add_argument("--adapter", help="Local PEFT directory for this run")
    parser.add_argument("--with-boolq", action="store_true", help="Include the separate BoolQ study")
    args = parser.parse_args()
    if args.adapter and args.model == "base":
        parser.error("The baseline cannot take an adapter")
    args.output.mkdir(exist_ok=True, parents=True)
    paths = materials(args.output, args.with_boolq)
    if args.model == "base":
        from ask import BASE, BASE_REV  # noqa: PLC0415
        from decide import GlimmerChoices  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        model = GlimmerChoices(args.checkpoint or snapshot_download(BASE, revision=BASE_REV))
    else:
        model = load_model(args.model, args.checkpoint, args.adapter)
    results = {p.stem: evaluate(model, p, args.output / f"{args.model}-{p.name}") for p in paths}
    print(json.dumps(results))  # noqa: T201


if __name__ == "__main__":
    main()
