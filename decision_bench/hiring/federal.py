"""Build matched decisions from a frozen subset of public USAJOBS announcements."""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from data import write_rows
from reviewed import MENU

FACTS = Path(__file__).with_name("federal-postings.tsv")
QUESTIONS = {
    "schedule": "Is this a full-time position?",
    "travel": "Does the announcement list occasional travel as part of the job?",
    "pay": "Does the stated starting annual salary reach $75,000?",
}


def extract(raw):
    if raw["salaryType"] != "Per Year" or (raw["minimumSalary"] or 0) <= 0:
        return None
    if raw["workSchedule"] not in {"Full-time", "Part-time", "Intermittent"}:
        return None
    if raw["travelRequirement"] not in {"Occasional travel", "Not required"}:
        return None
    if re.search(r"full.time|part.time|intermittent|occasional travel|\$[\d,]+", raw["positionTitle"], re.I):
        return None
    return {
        "control": str(raw["usajobsControlNumber"]),
        "agency": raw["hiringAgencyCode"],
        "employer": raw["hiringAgencyName"],
        "role": raw["positionTitle"],
        "schedule": raw["workSchedule"],
        "travel": raw["travelRequirement"],
        "pay": str(raw["minimumSalary"]),
    }


def answer(row, field):
    return {
        "schedule": row["schedule"] == "Full-time",
        "travel": row["travel"] == "Occasional travel",
        "pay": float(row["pay"]) >= 75000,
    }[field]


def select(page):
    postings = [r for raw in page["data"] if (r := extract(raw)) is not None]
    groups = {(f, v): [r for r in postings if answer(r, f) == v] for f in QUESTIONS for v in (True, False)}
    used, agencies, selected = set(), Counter(), []
    for (field, _), candidates in sorted(groups.items(), key=lambda g: (len(g[1]), g[0])):
        ordered = sorted(
            candidates, key=lambda r: hashlib.sha256(f"federal-v1/{field}/{r['control']}".encode()).digest()
        )
        count = 0
        for row in ordered:
            if row["control"] in used or agencies[row["agency"]] >= 4:
                continue
            selected.append({**row, "field": field})
            used.add(row["control"])
            agencies[row["agency"]] += 1
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(f"Insufficient eligible postings for {field}")
    return sorted(selected, key=lambda r: r["control"])


def cases(rows):
    for r in rows:
        field = r["field"]
        facts = {
            "schedule": "Work schedule: " + r["schedule"],
            "travel": "Travel requirement: " + r["travel"],
            "pay": f"Starting salary: ${float(r['pay']):,.2f} per year",
        }
        rng = random.Random(r["control"])
        others = [k for k in QUESTIONS if k != field]
        rng.shuffle(others)
        shared_first = rng.choice([True, False])
        for view, term in [("visible", field), ("withheld", others[1])]:
            lines = [facts[others[0]], facts[term]]
            if not shared_first:
                lines.reverse()
            key = "federal-" + r["control"]
            yield {
                "id": key + "-" + view,
                "menu_id": key,
                "group": key,
                "agency": r["agency"],
                "field": field,
                "view": view,
                "source": "https://www.usajobs.gov/job/" + r["control"],
                "state": "\n".join([r["role"], r["employer"], *lines]),
                "question": QUESTIONS[field] + " Use only the supplied excerpt and choose the next action.",
                "criteria": MENU,
                "gold": ("yes" if answer(r, field) else "no") if view == "visible" else "employer",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source-page", type=Path, help="Rebuild the frozen posting snapshot from the original API page")
    p.add_argument("--snapshot", type=Path, default=FACTS)
    args = p.parse_args()
    if args.source_page:
        selected = select(json.loads(args.source_page.read_text()))
        with args.snapshot.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(selected[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
    with args.snapshot.open() as file:
        records = list(csv.DictReader(file, delimiter="\t"))
    write_rows(args.output, list(cases(records)))
