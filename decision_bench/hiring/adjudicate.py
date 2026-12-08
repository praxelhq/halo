"""Compare two independently completed vacancy-review CSVs before opening model scores."""

import argparse
import csv
import json
from pathlib import Path

from episodes import cases


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def online_rows(first, followup):
    observations = read_csv(followup)
    by_id = {row["Case ID"]: row for row in observations}
    if len(observations) != len(by_id) or {row["Case ID"] for row in first} != by_id.keys():
        raise ValueError("The two tabs must contain the same unique case IDs")
    rows = []
    for row in first:
        other = by_id[row["Case ID"]]
        if row["Question"] != other["Question"]:
            raise ValueError(f"Questions differ between tabs for {row['Case ID']}")
        rows.append(
            {
                "id": row["Case ID"],
                "preferred_first_action": row["Preferred first action"],
                "acceptable_alternatives": row["Other acceptable actions"],
                "final_answer_after_observations": other["Final answer"],
                "evidence_page_or_passage": other["Evidence page or passage"],
            }
        )
    return rows


def load_review(path, lookup, followup=None):
    rows = read_csv(path)
    if followup is not None:
        rows = online_rows(rows, followup)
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


def compare(first, second, followup_a=None, followup_b=None):
    if (followup_a is None) != (followup_b is None):
        raise ValueError("Supply follow-up tabs for both online reviewers")
    if first.resolve() == second.resolve() or (followup_a and followup_a.resolve() == followup_b.resolve()):
        raise ValueError("Supply files from two independent reviewers")
    lookup = {r["id"]: r for r in cases("notices")}
    a, b = load_review(first, lookup, followup_a), load_review(second, lookup, followup_b)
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
    parser.add_argument("--followup-a", type=Path, help="Follow-up evidence tab as CSV for reviewer A")
    parser.add_argument("--followup-b", type=Path, help="Follow-up evidence tab as CSV for reviewer B")
    args = parser.parse_args()
    result = compare(args.review_a, args.review_b, args.followup_a, args.followup_b)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
