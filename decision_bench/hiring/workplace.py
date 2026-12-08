"""Build a fixed-size work-location curriculum using the published benefit training file."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

from data import digest, ordered, prompt, read_rows, write_rows
from decision_policy import MENU

BENEFIT_SHA = "f4d2b0b6488e7f17ea69efeecf637183815698b3072192c8f6f5c2f72001981b"
ROLES = ("Support specialist", "Research associate", "Account manager", "Operations lead")
TEAMS = ("Merchant tools", "Research services", "Customer success", "Platform operations")
POLICIES = {
    "remote": (
        "The ordinary workweek can be spent at home. The downtown desks are optional.",
        "This is a distributed appointment. Residence in the hiring region is required for payroll.",
        "There is no routine commute. We meet once a year for planning.",
        "The team uses video calls for its regular working week. Staff can choose a shared office if they like.",
    ),
    "hybrid": (
        "Tuesdays and Thursdays are team collaboration days at our branch. The other days are flexible.",
        "Home working is available three days a week. Everyone comes to the office for the remaining two.",
        "The contract describes a blended arrangement with a required weekly visit to the hub.",
        "Much of this work is asynchronous. This particular opening still requires a desk in the office on Fridays.",
    ),
    "onsite": (
        "Every regular shift takes place at the service centre. Scheduling is flexible.",
        "The organisation has a distributed division. This opening belongs to the full-time office team.",
        "The workstation stays in the lab and employees use it there throughout the working week.",
        "Interviews take place over video. After starting, the employee reports to the branch each working day.",
    ),
    "silent": (
        "The team works with partners across several time zones. Our main office is downtown.",
        "Applicants may interview by video. We can discuss a flexible start time.",
        "You'll help colleagues who use remote desktop software. A city is listed for payroll purposes.",
        "The business rents office space and also supports distributed customers. The listing gives a flexible location.",
    ),
}
QUESTIONS = (
    "Does this opening permit an ordinary workweek entirely away from the employer’s premises, within any stated hiring region?",
    "Can someone in the hiring region do this role without coming into the office on a recurring basis?",
    "An applicant in the permitted region cannot make regular trips to the office. Does this work arrangement fit?",
    "An applicant needs a week with zero office days. Decide whether that works, accounting for any explicit residence restriction.",
)
PERSON = {
    "inside": "I can live and work in the employer’s hiring region.",
    "outside": "I permanently live outside the hiring region and cannot move there.",
    "unknown": "I haven't said whether I live inside the hiring region.",
}


def examples():
    for (policy, statements), variant, role, team in product(POLICIES.items(), range(4), range(4), range(4)):
        index = (variant + role + team) % 4
        residence = tuple(PERSON)[(variant + team) % 3]
        statement = statements[variant]
        restricted = policy == "remote" and (variant == 1 or team == 2)
        if restricted and variant != 1:
            statement += " Staff must reside in our hiring region."
        gold = {"remote": "yes", "onsite": "no", "hybrid": "no", "silent": "employer"}[policy]
        if index == 3 and restricted:
            gold = {"inside": "yes", "outside": "no", "unknown": "applicant"}[residence]
        facts = f"{ROLES[role]} | {TEAMS[team]}. {statement}"
        if index == 3:
            facts += "\nApplicant: " + PERSON[residence]
        yield {
            "id": f"workplace-{policy}-{variant}-{role}-{team}",
            "state": facts,
            "question": QUESTIONS[index],
            "criteria": MENU,
            "gold": gold,
        }


def build(previous, reviewed, output):
    if hashlib.sha256(previous.read_bytes()).hexdigest() != BENEFIT_SHA:
        raise ValueError("The input must be the pinned 2,048-row benefit curriculum.")
    rows = read_rows(previous)
    # The previous benefit items are distinguished by their recorded prompt prefix.
    sharc = [i for i, row in enumerate(rows) if not row["messages"][0]["content"].startswith("Evidence:\nBenefit: ")]
    if len(sharc) != 1792:
        raise ValueError("Expected the 1,792 original ShARC rows")
    if (
        hashlib.sha256(reviewed.read_bytes()).hexdigest()
        != "c83c949b0768e87cef3a5edd0ab01fd70e5da4468f14b5c0da5b9e6b2fc6eaa5"
    ):
        raise ValueError("Expected the published reviewed-posting inputs")
    human = [r for r in read_rows(reviewed) if r["split"] == "dev"]
    if len(human) != 129 or len({r["group"] for r in human}) != 43:
        raise ValueError("Unexpected development partition")
    synthetic = sorted(examples(), key=lambda r: digest("synthetic/v1/" + r["id"]))
    items = human + synthetic[:127]
    slots = sorted(sharc, key=lambda i: digest(f"replacement-slot/{i}"))[: len(items)]
    for slot, row in zip(slots, items, strict=True):
        keys = ordered(row, 0)
        rows[slot] = {
            "messages": [
                {"role": "user", "content": prompt(row, keys)},
                {"role": "assistant", "content": chr(65 + keys.index(row["gold"]))},
            ]
        }
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "sft.jsonl", rows)
    write_rows(output / "training-items.jsonl", items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.previous, args.reviewed, args.output)
