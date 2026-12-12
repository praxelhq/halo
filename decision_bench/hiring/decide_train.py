"""Mix ShARC training examples with fictional rules, varying which source can resolve each case."""

import argparse
import hashlib
import random
from collections import Counter
from itertools import product
from pathlib import Path

from data import ACTIONS, digest, norm, ordered, prompt, read_rows, write_rows

SCALE_SHA256 = "658828b896dbd3c6193aa349c9808e7048c36b4b8280f7cd88d365397d3a836f"

# The first field is a minimum. The second is a maximum or a required category.
TRAIN = (
    ("service", "parcel exchange", "customer", "items ordered", "days since delivery", ()),
    ("service", "device replacement", "owner", "support visits", "device series", ("Cedar", "Willow")),
    ("service", "priority repair", "subscriber", "completed service checks", "plan", ("Basic", "Studio")),
    ("training", "advanced pottery workshop", "student", "practice hours", "unfinished assignments", ()),
    ("training", "language intensive", "learner", "lessons attended", "course stream", ("spoken", "written")),
    ("training", "instructor placement", "trainee", "observed lessons", "days absent", ()),
    ("hiring", "editor opening", "applicant", "published articles", "notice period in days", ()),
    ("hiring", "museum guide vacancy", "candidate", "tours led", "shift availability", ("evening", "morning")),
    ("membership", "rowing club membership", "rower", "outing hours", "missed sessions", ()),
    ("membership", "library guest pass", "reader", "books returned", "home branch", ("North", "South")),
    ("benefits", "studio access", "employee", "completed projects", "office site", ("Harbor", "Hill")),
    ("benefits", "volunteer day", "staff member", "weeks on the team", "days already used", ()),
)
DEV = (
    ("events", "exhibitor badge", "exhibitor", "previous exhibits", "display format", ("table", "wall")),
    ("transport", "bicycle locker access", "commuter", "journeys logged", "days since last trip", ()),
    ("publishing", "guest column", "writer", "drafts submitted", "column section", ("arts", "travel")),
    ("leisure", "rehearsal room booking", "performer", "rehearsals attended", "group size", ()),
)


def decision(require_both, statuses, source):
    """A request is necessary only if the unknown could change the answer."""
    if require_both and False in statuses:
        return "no"
    if not require_both and True in statuses:
        return "yes"
    if None in statuses:
        return source
    return "yes" if require_both else "no"


def _render(family, both, source, hidden, checks, rng, dev):
    domain, title, role, first, second, categories = family
    minimum, maximum = rng.randint(4, 28), rng.randint(4, 31)
    count = minimum + (rng.randint(0, 4) if checks[0] else -rng.randint(1, 3))
    bound = maximum + (-rng.randint(0, 3) if checks[1] else rng.randint(1, 4))
    first_rule = f"at least {minimum}" if dev else rng.choice((f"minimum {minimum}", f"{minimum} or more"))
    second_rule = f"up to {maximum}" if dev else rng.choice((f"maximum {maximum}", f"no more than {maximum}"))
    if categories:
        target = rng.randrange(2)
        second_rule = categories[target]
        bound = categories[target if checks[1] else 1 - target]
    terms, facts = [], []
    for i, (field, term, fact) in enumerate(((first, first_rule, count), (second, second_rule, bound))):
        if i not in hidden or source == "person":
            terms.append(f"{field}: {term}")
        elif dev or rng.randrange(2):
            terms.append(f"{field}: " + ("see separate circular" if dev else "not specified here"))
        if i not in hidden or source == "desk":
            facts.append(f"{field}: {fact}")
        elif dev or rng.randrange(2):
            facts.append(f"{field}: " + ("not on file" if dev else "not provided"))
    policy = ", ".join(terms) or "See the full terms for this program."
    record = ", ".join(facts) or "I would like to take part."
    if dev:
        logic = "The two checks must pass together." if both else "Passing just one check suffices."
        state = (
            f"Request for {title}. Submitted by the {role}: {record}.\n"
            f"Instructions for checking {first} and {second}: {logic} Recorded conditions: {policy}.\n"
            f"The office reviewed {rng.randint(5, 92)} forms this week."
        )
        question = "Which response resolves this request with as few follow-ups as possible?"
        menu = {
            "yes": "The conditions establish eligibility.",
            "no": "The conditions rule this out.",
            "person": f"Contact the {role} to fill a gap in their record.",
            "desk": "Get the missing requirement from the program administrator.",
        }
    else:
        logic = rng.choice(
            ("Both conditions are required.", "Each condition must be satisfied.")
            if both
            else ("Either condition is enough.", "At least one condition must hold.")
        )
        noise = rng.choice(("The desk is open on Tuesdays.", "The next newsletter is due on Friday."))
        lines = (f"Official terms: {policy}", f"Details from the {role}: {record}")
        state = (
            f"{title.capitalize()}. Check {first} and {second}. {logic}\n"
            + "\n".join(rng.sample(lines, 2))
            + f"\n{noise}"
        )
        question = rng.choice(
            (
                "Does the request meet the rule? Seek further evidence only if needed.",
                "Which action should the assistant take next? Avoid unnecessary questions.",
                f"Can we confirm whether the {role} meets the criteria or must we check a missing detail?",
            )
        )
        menu = {
            "yes": rng.choice(("Confirm that the rule is met.", "Answer yes based on the available facts.")),
            "no": rng.choice(("Explain why the rule is not met.", "Answer no based on the available facts.")),
            "person": f"Ask the {role} to supply the missing information about their situation.",
            "desk": rng.choice(("Look up the missing policy term.", "Ask the organization for its missing rule.")),
        }
    return {"domain": domain, "state": state, "question": question, "criteria": menu}


def examples(split):
    """Each hidden field can be pivotal or irrelevant, for both types of source."""
    families, repeats = {"train": (TRAIN, 2), "dev": (DEV, 1)}[split]
    for family, both, source, pivot, rep in product(
        families, (False, True), ("desk", "person"), (0, 1), range(repeats)
    ):
        group = digest(str((split, family[1], both, source, pivot, rep)))[:20]
        # One open check, an already decisive record, both checks unknown, and a complete record.
        for index, hidden in enumerate(((pivot,), (pivot,), (0, 1), ())):
            key = digest(f"decide-v1/{group}/{index}")
            rng = random.Random(key)
            checks = [bool(rng.randrange(2)), bool(rng.randrange(2))]
            if index < 2:
                checks[1 - pivot] = both if index == 0 else not both
            elif index == 3:
                checks[1 - pivot] = both
                checks[pivot] = bool(pivot ^ rep)
            visible = [None if i in hidden else check for i, check in enumerate(checks)]
            yield {
                "id": "decide-" + key[:22],
                "group": group,
                **_render(family, both, source, hidden, checks, rng, split == "dev"),
                "gold": decision(both, visible, source),
            }


def build(scale, out):
    if hashlib.sha256(scale.read_bytes()).hexdigest() != SCALE_SHA256:
        raise ValueError("Expected the original training-items.jsonl produced by scale.py")
    quotas = Counter()
    rows = []
    for row in read_rows(scale):
        if row.get("domain") == "ShARC" and quotas[row["gold"]] < 320:
            rows.append(row)
            quotas[row["gold"]] += 1
    if quotas != dict.fromkeys(ACTIONS, 320):
        raise ValueError("Missing ShARC training examples")
    train, dev = list(examples("train")), list(examples("dev"))
    rows.extend(train)
    if len({norm(r["state"] + " " + r["question"]) for r in rows + dev}) != len(rows) + len(dev):
        raise ValueError("Duplicate decision input")
    random.Random(1208).shuffle(rows)
    messages = []
    for row in rows:
        keys = ordered(row, 0)
        messages.append(
            {
                "messages": [
                    {"role": "user", "content": prompt(row, keys)},
                    {"role": "assistant", "content": chr(65 + keys.index(row["gold"]))},
                ]
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "sft.jsonl", messages)
    write_rows(out / "synthetic-train.jsonl", train)
    write_rows(out / "decide-dev.jsonl", dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale_training_items", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.scale_training_items, args.output)
