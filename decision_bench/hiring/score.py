"""Print auditable correctness counts and denominators for fixed-label and interactive runs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from data import read_rows


def summarize(predictions, labels):
    latest = {}
    errors = Counter()
    for row in read_rows(predictions):
        if row.get("error"):
            errors[row["id"]] += 1
        else:
            latest[row["id"]] = row
    output = {}
    for suite, rows in labels.items():
        gold = {r["id"]: r["gold"] for r in rows}
        results = {k: latest[k] for k in gold if k in latest}
        correct = sum(r["choice"] == gold[k] for k, r in results.items())
        by_class = {}
        for label, n in Counter(gold.values()).items():
            by_class[label] = [sum(gold[k] == label and r["choice"] == label for k, r in results.items()), n]
        output[suite] = {
            "correct": correct,
            "expected": len(rows),
            "returned": len(results),
            "provider_errors": sum(errors[k] for k in gold),
            "per_class": by_class,
        }
    return output


def interactive(path, expected):
    rows = {r["id"]: r for r in read_rows(path) if not r.get("error")}
    if set(rows) - set(expected):
        raise ValueError("Unknown episode in results")
    return {
        "expected": len(expected),
        "returned": len(rows),
        **{
            key: sum(r[key] for r in rows.values())
            for key in (
                "first_correct",
                "answer_correct",
                "supported_answer",
                "premature_answer",
                "unnecessary_questions",
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("datasets", type=Path, nargs="*")
    p.add_argument("--episodes", choices=["praxy", "notices"])
    p.add_argument("--review-labels", type=Path)
    a = p.parse_args()
    if (a.episodes == "notices") != bool(a.review_labels):
        p.error("Supply --review-labels for notices only")
    if a.episodes == "notices":
        from vacancy_eval import VacancyReview

        summary = VacancyReview(a.review_labels).score(a.predictions)
    elif a.episodes:
        from episodes import cases

        summary = interactive(a.predictions, [r["id"] for r in cases(a.episodes)])
    else:
        if not a.datasets:
            p.error("Supply the ground-truth datasets or --episodes")
        summary = summarize(a.predictions, {path.stem: read_rows(path) for path in a.datasets})
    print(json.dumps(summary, indent=2))  # noqa: T201 -- CLI result
