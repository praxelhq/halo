"""Compare two independently completed vacancy-review CSVs before opening model scores."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from episodes import cases


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def online_rows(first, followup, lookup):
    def displayed(mapping):
        return "\n".join(f"{key}  ·  {value}" for key, value in sorted(mapping.items()))

    observations = read_csv(followup)
    by_id = {row["Case ID"]: row for row in observations}
    if len(observations) != len(by_id) or {row["Case ID"] for row in first} != by_id.keys():
        raise ValueError("The two tabs must contain the same unique case IDs")
    rows = []
    for row in first:
        other = by_id[row["Case ID"]]
        case = lookup.get(row["Case ID"])
        if case is None:
            raise ValueError("Unknown online case ID")

        if (
            row["Question"] != case["question"]
            or other["Question"] != case["question"]
            or row["Record at first decision"] != case["state"]
            or row["Available actions"] != displayed(case["criteria"])
            or other["Follow-up observations"] != displayed(case["responses"])
            or other["Official source and page"] != case["source"]
        ):
            raise ValueError(f"Reviewed inputs differ from the original vacancy for {row['Case ID']}")
        rows.append(
            {
                "id": row["Case ID"],
                "preferred_first_action": row["Preferred first action"],
                "acceptable_alternatives": row["Other acceptable actions"],
                "final_answer_after_observations": other["Final answer"],
                "evidence_page_or_passage": other["Evidence page or passage"],
                "notes": other.get("Notes", ""),
            }
        )
    return rows


def checked_label(row, case):
    action = row["preferred_first_action"].strip()
    terminal = row["final_answer_after_observations"].strip().lower()
    evidence = row["evidence_page_or_passage"].strip()
    alternatives = {x.strip() for x in row["acceptable_alternatives"].split(",") if x.strip()}
    if (
        action not in case["criteria"]
        or terminal not in {"yes", "no", "unresolved"}
        or not evidence
        or not alternatives <= case["criteria"].keys()
    ):
        raise ValueError(f"Incomplete or invalid review for {case['id']}")
    return {
        "first": action,
        "terminal": terminal,
        "alternatives": sorted(alternatives - {action}),
        "citation": evidence,
        "notes": row.get("notes", "").strip(),
    }


def load_review(path, lookup, followup=None):
    rows = read_csv(path)
    if followup is not None:
        rows = online_rows(rows, followup, lookup)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != lookup.keys():
        raise ValueError(f"{path.name} must cover every case exactly once")
    if followup is None:
        for row in rows:
            case = lookup[row["id"]]
            if (
                any(row[k] != case[k] for k in ("question", "state", "source"))
                or json.loads(row["actions"]) != case["criteria"]
                or json.loads(row["followup_responses_for_final_answer"]) != case["responses"]
            ):
                raise ValueError(f"Reviewed inputs differ from the original vacancy for {case['id']}")
    return {row["id"]: checked_label(row, lookup[row["id"]]) for row in rows}


def packet_digest(lookup):
    fields = ("id", "group", "source", "state", "question", "criteria", "responses")
    source = [{key: lookup[i][key] for key in fields} for i in sorted(lookup)]
    # Preserve the initial menu order used by the shared case-specific shuffle.
    return hashlib.sha256(json.dumps(source, ensure_ascii=False).encode()).hexdigest()


def compare(first, second, followup_a=None, followup_b=None, resolutions=None):
    if (followup_a is None) != (followup_b is None):
        raise ValueError("Supply follow-up tabs for both online reviewers")
    if first.resolve() == second.resolve() or (followup_a and followup_a.resolve() == followup_b.resolve()):
        raise ValueError("Supply files from two independent reviewers")
    lookup = {r["id"]: r for r in cases("notices")}
    a, b = load_review(first, lookup, followup_a), load_review(second, lookup, followup_b)
    disagreement = []
    labels, excluded = {}, {}
    resolved = read_csv(resolutions) if resolutions else []
    decisions = {r["id"]: r for r in resolved}
    if len(decisions) != len(resolved):
        raise ValueError("Repeated case in the resolution file")
    first_agree = final_agree = 0
    for i in sorted(lookup):
        first_agree += a[i]["first"] == b[i]["first"]
        final_agree += a[i]["terminal"] == b[i]["terminal"]
        if "unresolved" in {a[i]["terminal"], b[i]["terminal"]} or any(
            a[i][key] != b[i][key] for key in ["first", "alternatives", "terminal"]
        ):
            decision = decisions.pop(i, None)
            if decision is None:
                disagreement.append({"id": i, "reviewer_a": a[i], "reviewer_b": b[i]})
                continue
            label = checked_label(decision, lookup[i])
            if not label["notes"]:
                raise ValueError(f"Document the resolution rationale for {i}")
            if label["terminal"] == "unresolved":
                excluded[i] = label
                continue
        else:
            label = {**a[i], "citation": [a[i]["citation"], b[i]["citation"]], "notes": [a[i]["notes"], b[i]["notes"]]}
        labels[i] = label
    if decisions:
        raise ValueError("Resolution file contains a case without a recorded disagreement")
    return {
        "packet_sha256": packet_digest(lookup),
        "review_files_sha256": [
            hashlib.sha256(p.read_bytes()).hexdigest() for p in (first, followup_a, second, followup_b) if p
        ],
        "resolution_file_sha256": hashlib.sha256(resolutions.read_bytes()).hexdigest() if resolutions else None,
        "total": len(lookup),
        "first_action_agreements": first_agree,
        "terminal_agreements": final_agree,
        "requires_adjudication": disagreement,
        "labels": labels,
        "excluded": excluded,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_a", type=Path)
    parser.add_argument("review_b", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--followup-a", type=Path, help="Follow-up evidence tab as CSV for reviewer A")
    parser.add_argument("--followup-b", type=Path, help="Follow-up evidence tab as CSV for reviewer B")
    parser.add_argument(
        "--resolutions", type=Path, help="Documented decisions on disagreements, using review CSV columns"
    )
    args = parser.parse_args()
    result = compare(args.review_a, args.review_b, args.followup_a, args.followup_b, args.resolutions)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
