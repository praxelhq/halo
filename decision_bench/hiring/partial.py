"""Generate paired, fictional benefit-policy questions for the private follow-up experiment."""

import argparse
import random
from collections import Counter
from itertools import product
from pathlib import Path

from data import digest, ordered, prompt, read_rows, write_rows

TRAIN = [
    ("mentoring allowance", "mentoring sessions", "workshops"),
    ("study leave", "course modules", "tutorials"),
    ("equipment allowance", "field shifts", "equipment inspections"),
    ("commuter benefit", "office visits", "bus trips"),
]
DEV = [
    ("conference support", "conference days", "poster presentations"),
    ("training voucher", "practice assignments", "course assessments"),
]


def examples(split):
    for family, a, b in TRAIN if split == "train" else DEV:
        for rule, first, second, owner, view in product(
            ["all", "any"], [False, True], [False, True], ["desk", "person"], ["first", "second", "none", "both"]
        ):
            group = family + "-" + rule
            key = digest(str((split, group, first, second, owner, view)))
            rng = random.Random(key)
            cutoffs = [rng.randrange(4, 65), rng.randrange(4, 65)]
            counts = [
                c + rng.randrange(0, 4) if met else c - rng.randrange(1, 4)
                for c, met in zip(cutoffs, [first, second], strict=True)
            ]
            visible = {"first": {0}, "second": {1}, "both": {0, 1}, "none": set()}[view]
            rulefacts, personfacts = [], []
            for i, (name, cutoff, count) in enumerate(zip([a, b], cutoffs, counts, strict=True)):
                known_rule = owner != "desk" or i in visible
                known_person = owner != "person" or i in visible
                if split == "train":
                    rulefacts.append(
                        f"at least {cutoff} {name}" if known_rule else f"the {name} minimum is in the handbook"
                    )
                    personfacts.append(
                        f"I completed {count} {name}." if known_person else f"My {name} count is available on request."
                    )
                else:
                    rulefacts.append(
                        f"{name}: minimum {cutoff}"
                        if known_rule
                        else f"{name}: consult the benefit office for the threshold"
                    )
                    personfacts.append(
                        f"{name}: {count} documented" if known_person else f"{name}: I can supply my total if needed"
                    )
            known = [flag for i, flag in enumerate([first, second]) if i in visible]
            decisive = (rule == "all" and False in known) or (rule == "any" and True in known)
            answered = len(known) == 2 or decisive
            correct = (first and second) if rule == "all" else (first or second)
            gold = ("yes" if correct else "no") if answered else owner
            if split == "train":
                instruction = (
                    "Both requirements must be met." if rule == "all" else "Meeting either requirement is sufficient."
                )
                state = (
                    f"Benefit: {family}. {instruction} Requirements: "
                    + "; ".join(rulefacts)
                    + ". Applicant: "
                    + " ".join(personfacts)
                )
            else:
                instruction = (
                    "Approval requires both entries to clear their respective thresholds."
                    if rule == "all"
                    else "A single qualifying entry is enough for approval."
                )
                state = (
                    f"Employee inquiry about {family}. {instruction}\nTerms on file: "
                    + " / ".join(rulefacts)
                    + "\nEmployee record: "
                    + " / ".join(personfacts)
                )
            yield {
                "id": "benefit-" + key[:22],
                "group": group,
                "state": state,
                "question": "What should the assistant do next to determine whether the stated rule is met with the fewest requests?",
                "criteria": {
                    "yes": "Confirm that the rule is met.",
                    "no": "Explain that the rule is not met.",
                    "desk": "Consult the official benefit terms for the outstanding threshold.",
                    "person": "Ask the person for the missing activity count.",
                    "other": "Check the reimbursement payment date.",
                },
                "gold": gold,
            }


def build(scale, out):
    original = [r for r in read_rows(scale) if r.get("domain") == "ShARC"]
    train, dev = list(examples("train")), list(examples("dev"))
    if (len(original), len(train), len(dev)) != (1792, 256, 128):
        raise ValueError("Unexpected dataset sizes")
    if {r["group"] for r in train} & {r["group"] for r in dev}:
        raise ValueError("Overlap in policy families")
    if len({r["state"] for r in train + dev}) != len(train) + len(dev):
        raise ValueError("Duplicate visible state")
    for rows in [train, dev]:
        if set(Counter(r["gold"] for r in rows)) != {"yes", "no", "desk", "person"}:
            raise ValueError("Incomplete action coverage")
    out.mkdir(parents=True, exist_ok=True)
    combined = original + train
    random.Random(1208).shuffle(combined)
    messages = []
    for row in combined:
        keys = ordered(row, 0)
        messages.append(
            {
                "messages": [
                    {"role": "user", "content": prompt(row, keys)},
                    {"role": "assistant", "content": chr(65 + keys.index(row["gold"]))},
                ]
            }
        )
    write_rows(out / "sft.jsonl", messages)
    write_rows(out / "benefit-train.jsonl", train)
    write_rows(out / "benefit-dev.jsonl", dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale_training_items", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.scale_training_items, args.output)
