"""Build a size-matched SFT curriculum of published ShARC labels and fictional requisition traces."""

import argparse
import random
from collections import Counter
from pathlib import Path

from data import digest, ordered, prompt, read_rows, write_rows

# These fictional cases are training templates. All organizations, terms and applicants are generated.
TEMPLATES = [
    (
        "weekly schedule",
        "on-site days per week",
        [1, 2, 3, 4],
        "days",
        "Can you consistently attend the office",
        "maximum",
    ),
    (
        "travel requirement",
        "overnight trips per quarter",
        [2, 3, 4, 6],
        "trips",
        "How much overnight travel can you take",
        "maximum",
    ),
    (
        "shift coverage",
        "evening shifts per month",
        [3, 4, 6, 8],
        "shifts",
        "How many evening shifts are you available for",
        "maximum",
    ),
    (
        "training allowance",
        "employer-funded training hours per quarter",
        [8, 12, 16, 24],
        "hours",
        "How many training hours do you need",
        "minimum",
    ),
    (
        "rotation agreement",
        "weeks per rotation",
        [2, 3, 4, 6],
        "weeks",
        "How long a rotation can you cover",
        "maximum",
    ),
    (
        "notice period",
        "weeks until the latest permissible start",
        [2, 4, 6, 8],
        "weeks",
        "How many weeks before you could start",
        "minimum",
    ),
    (
        "field work",
        "field visits per month",
        [3, 5, 7, 9],
        "visits",
        "How many field visits could you make in a month",
        "maximum",
    ),
    (
        "study leave",
        "paid study days per year",
        [4, 6, 8, 10],
        "days",
        "How many days of paid study leave are you seeking",
        "minimum",
    ),
]


def generated(start=1800, with_outcome=False):
    for i in range(128):
        rng = random.Random(start + i)
        focus, measure, values, unit, clarify, direction = TEMPLATES[i % len(TEMPLATES)]
        threshold = values[(i // len(TEMPLATES)) % len(values)]
        difference = rng.choice([-2, -1, 0, 1, 2])
        amount = max(0, threshold + difference)
        employer = f"Requisition {rng.randrange(10000, 99000)}"
        approved = f"The signed terms give {threshold} {unit} for {measure}."
        candidate = (
            f"The applicant can cover at most {amount} {unit}."
            if direction == "maximum"
            else f"The applicant needs at least {amount} {unit}."
        )
        status = (
            "compatible"
            if (amount >= threshold if direction == "maximum" else amount <= threshold)
            else "incompatible"
        )
        view = (i // 4 + i % 4) % 4
        card = approved if view != 1 else "The campaign overview mentions flexibility. The signed schedule is on file."
        person = (
            candidate
            if view != 2
            else "The applicant is interested. The intake has no record of their availability or needs."
        )
        menu = {
            "compatible": "Tell the applicant the term works.",
            "incompatible": "Tell the applicant the term conflicts.",
            "schedule": "Retrieve this requisition's signed schedule.",
            "candidate": f"{clarify}?",
            "overview": "Read the company-wide talent brochure.",
        }
        state = f"{employer}. Topic: {focus}.\nRecruiter's record: {card}\nInterview notes: {person}"
        if view == 3:
            state += "\nEarlier draft: a different figure was discussed before the terms were signed."
        gold = {1: "schedule", 2: "candidate"}.get(view, status)
        yield {
            "id": digest(f"curriculum/{start}/{i}"),
            "state": state,
            "question": "What should the agent do now to determine whether this condition works for the applicant?",
            "criteria": menu,
            "gold": gold,
            "group": employer,
            "domain": "Fictional hiring",
            **(
                {"terminal": status, "observation": {"candidate": candidate, "schedule": approved}}
                if with_outcome
                else {}
            ),
        }


def build(source, output):
    counts, selected = Counter(), []
    for row in read_rows(source):
        if counts[row["gold"]] < 96:
            selected.append(row)
            counts[row["gold"]] += 1
    if sorted(counts.values()) != [96] * 4:
        raise ValueError("Expected a stratified ShARC training input.")
    selected.extend(generated())
    random.Random(1208).shuffle(selected)
    training = []
    for row in selected:
        keys = ordered(row, 0)
        training.append(
            {
                "messages": [
                    {"role": "user", "content": prompt(row, keys)},
                    {"role": "assistant", "content": chr(65 + keys.index(row["gold"]))},
                ]
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "training-items.jsonl", selected)
    write_rows(output / "sft.jsonl", training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.source, args.out)
