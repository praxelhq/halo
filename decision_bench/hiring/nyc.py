"""Construct source-linked, multi-condition hiring episodes from a frozen NYC Open Data snapshot."""

import argparse
import csv
import json
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

from data import digest

HERE = Path(__file__).resolve().parent
FIELDS = ["job_id", "agency", "business_title", "full_time_part_time_indicator", "salary_range_to", "salary_frequency"]
MODES = ["complete", "employer", "person", "partial"]
UNITS = {"Annual": "year", "Daily": "day", "Hourly": "hour"}


def freeze(src, dest):
    selected, agencies, seen = [], Counter(), set()
    candidates = sorted(json.loads(src.read_text()), key=lambda r: (digest("halo-nyc-v1/" + r["job_id"]), str(r)))
    for r in candidates:
        if (
            r["posting_type"] != "External"
            or not all(r.get(k) for k in FIELDS)
            or r["full_time_part_time_indicator"] not in ("F", "P")
            or r["salary_frequency"] not in UNITS
            or Decimal(r["salary_range_to"]) <= 0
            or r["job_id"] in seen
            or agencies[r["agency"]] >= 6
        ):
            continue
        selected.append({k: r[k] for k in FIELDS})
        seen.add(r["job_id"])
        agencies[r["agency"]] += 1
        if len(selected) == 96:
            break
    if len(selected) != 96:
        raise ValueError("Fewer than 96 distinct eligible openings")
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)


def cases():
    with (HERE / "nyc-postings.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for i, r in enumerate(rows):
        key, frequency = r["job_id"], r["salary_frequency"]
        ceiling = Decimal(r["salary_range_to"]).quantize(Decimal(".01"))
        unit = UNITS[frequency]
        hours = "full-time" if r["full_time_part_time_indicator"] == "F" else "part-time"
        other = "part-time" if hours == "full-time" else "full-time"
        employer = f"This opening is {hours}. The proposed pay range tops out at USD {ceiling:,.2f} per {unit}."
        for j, mode in enumerate(MODES):
            identifier = digest("nyc-choice/" + key + "/" + mode)[:18]
            # Four counterfactual states. Partial rows alternate sufficient contradictions and genuine unknowns.
            condition = (i + j) % 4
            hours_match = condition != 3
            pay_match = condition in (0, 1)
            if mode == "partial":
                hours_match = i % 2 == 0
                pay_match = (i // 2) % 2 == 0
            accepts = hours if hours_match else other
            step = Decimal({"Annual": "1250", "Daily": "5", "Hourly": "0.50"}[frequency])
            minimum = max(Decimal("0.01"), ceiling - step) if pay_match else ceiling + step
            person = f"I can accept only {accepts} work and need at least USD {minimum:,.2f} per {unit}."
            visible_rule = (
                employer if mode != "employer" else "The vacancy header links to the official pay and hours entry."
            )
            visible_pref = (
                person
                if mode != "person"
                else "I have sent the role title. My pay and hours preferences are available on request."
            )
            if mode == "partial":
                visible_pref = f"I can accept only {accepts} work. My minimum pay is available on request."
            rng = random.Random(identifier)
            docs, asks = ["lookup_1", "lookup_2"], ["ask_1", "ask_2"]
            rng.shuffle(docs)
            rng.shuffle(asks)
            menu = {
                "yes": "Answer yes, both stated preferences can be met.",
                "no": "Answer no, a stated preference rules out this opening.",
                docs[0]: "Read this vacancy's official pay and hours entry.",
                docs[1]: "Read the agency overview.",
                asks[0]: "Request the applicant's outstanding pay or hours preferences.",
                asks[1]: "Ask for a preferred interview date.",
            }
            terminal = "yes" if hours_match and pay_match else "no"
            expected = terminal
            if mode == "employer":
                expected = docs[0]
            elif mode == "person" or (mode == "partial" and hours_match):
                expected = asks[0]
            yield {
                "id": identifier,
                "group": key,
                "agency": r["agency"],
                "mode": mode,
                "partial_decisive": mode == "partial" and not hours_match,
                "state": f"Vacancy {key}: {r['business_title']} at {r['agency']}.\nPosting record: {visible_rule}\nApplicant record: {visible_pref}",
                "source": "https://data.cityofnewyork.us/resource/kpav-sd4t.json?job_id=" + key,
                "question": "Can this vacancy meet both the applicant's minimum pay and their working-hours preference? Choose the next action that settles the question with the fewest requests. Compare pay in the stated units.",
                "criteria": menu,
                "responses": {
                    docs[0]: employer,
                    docs[1]: "The agency recruits through NYC Jobs.",
                    asks[0]: person,
                    asks[1]: "Next week works for an interview.",
                },
                "gold": expected,
                "terminal": terminal,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    freeze(args.source, args.output)
