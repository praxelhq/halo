"""Compare the released MetaEncoder decision wrapper on the same evidence menus."""

import argparse
import importlib
import json
import sys
from pathlib import Path

from data import read_rows
from hosted import choice_question
from play import run
from vacancy_eval import VacancyReview


def evaluate(checkpoint, data, out, episodes_only=None, suite_only=None, *, named=False, rotate=False, review=None):
    # The wrapper comes from the pinned public Meta model revision. Load only its local copy.
    sys.path.insert(0, str(checkpoint))
    encoder = importlib.import_module("modeling_metaencoder").MetaEncoder.from_pretrained(
        str(checkpoint), device_map={"": "cuda"}
    )

    def choose(row, rotation=0):
        letters, questions = choice_question(row, rotation, named=named)
        decision = encoder.decide(row["state"], questions)["questions"]["decision"]
        return {
            "choice": letters[decision["value"]],
            "probs": {letters[k]: v for k, v in decision["probabilities"].items()},
        }

    out.mkdir(parents=True, exist_ok=True)
    if rotate:
        from order import evaluate as evaluate_rotations  # noqa: PLC0415

        if suite_only is None:
            raise ValueError("Choose a single suite for menu rotations")
        evaluate_rotations([data / (suite_only + ".jsonl")], choose, out / "rotations.jsonl")
        return
    if episodes_only:
        run(episodes_only, choose, out / "episodes.jsonl", review)
        return
    if suite_only is None:
        run("praxy", choose, out / "episodes.jsonl")
    for suite in [suite_only] if suite_only is not None else ["sharc-test", "jev-fixture", "confirm"]:
        dest = out / (suite + ".jsonl")
        finished = {entry["id"] for entry in read_rows(dest)} if dest.exists() else set()
        with dest.open("a", buffering=1) as writer:
            for row in read_rows(data / (suite + ".jsonl")):
                if row["id"] not in finished:
                    writer.write(
                        json.dumps({"id": row["id"], "group": row["group"], "suite": suite, **choose(row)}) + "\n"
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["checkpoint", "data", "output"]:
        p.add_argument(field, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--episodes-only", choices=["nyc", "notices"])
    p.add_argument("--review-labels", type=Path)
    mode.add_argument("--suite-only", choices=["reviewed", "federal", "worksite"])
    p.add_argument("--named", action="store_true")
    p.add_argument("--rotate", action="store_true")
    args = p.parse_args()
    if (args.episodes_only == "notices") != bool(args.review_labels):
        p.error("Supply --review-labels for notices only")
    evaluate(
        args.checkpoint,
        args.data,
        args.output,
        args.episodes_only,
        args.suite_only,
        named=args.named,
        rotate=args.rotate,
        review=VacancyReview(args.review_labels) if args.review_labels else None,
    )
