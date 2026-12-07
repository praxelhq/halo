"""Compare two independently completed vacancy-review CSVs before opening model scores."""

import argparse
import csv
import json
from pathlib import Path

from episodes import cases


def load_review(path, lookup):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != lookup.keys():
        raise ValueError(f"{path.name} must cover every case exactly once")
    review = {}
    for row in rows:
        case = lookup[row["id"]]
        action = row["preferred_first_action"].strip()
        terminal = row["final_answer_after_observations"].strip().lower()
        evidence = row["evidence_page_or_passage"].strip()
        alternatives = sorted({x.strip() for x in row["acceptable_alternatives"].split(",") if x.strip()})
        if (
            action not in case["criteria"]
            or terminal not in {"yes", "no", "unresolved"}
            or not evidence
            or not set(alternatives) <= case["criteria"].keys()
        ):
            raise ValueError(f"Incomplete or invalid review for {row['id']} in {path.name}")
        review[row["id"]] = {"first": action, "terminal": terminal, "alternatives": alternatives, "citation": evidence}
    return review


def compare(first, second):
    if first.resolve() == second.resolve():
        raise ValueError("Supply files from two independent reviewers")
    lookup = {r["id"]: r for r in cases("notices")}
    a, b = load_review(first, lookup), load_review(second, lookup)
    disagreement = []
    first_agree = final_agree = 0
    for i in sorted(lookup):
        first_agree += a[i]["first"] == b[i]["first"]
        final_agree += a[i]["terminal"] == b[i]["terminal"]
        if "unresolved" in {a[i]["terminal"], b[i]["terminal"]} or any(
            a[i][key] != b[i][key] for key in ["first", "alternatives", "terminal"]
        ):
            disagreement.append({"id": i, "reviewer_a": a[i], "reviewer_b": b[i]})
    return {
        "total": len(lookup),
        "first_action_agreements": first_agree,
        "terminal_agreements": final_agree,
        "requires_adjudication": disagreement,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_a", type=Path)
    parser.add_argument("review_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.review_a, args.review_b), indent=2, ensure_ascii=False) + "\n")
