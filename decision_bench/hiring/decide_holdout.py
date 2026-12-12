"""Generate fictional policy decisions with a fixed menu per matched quartet.

The complete, person and desk views describe one application. The decisive view
changes just one visible number in a partial view, settling the outcome despite
the same gap. Only the state, question and shuffled menu go to the model.
"""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from data import digest, write_rows


@dataclass(frozen=True)
class Sector:
    name: str
    person: str
    desk: str
    question: str
    schemes: tuple[tuple[str, str, int, str, int], ...]


# The first measure has a floor, the second a ceiling. Both are inclusive.
SECTORS = (
    Sector(
        "museum loans",
        "borrowing curator",
        "museum registrar",
        "Does the loan qualify for this program?",
        (
            ("Traveling prints", "public opening days", 18, "prints requested", 14),
            ("Textile exchange", "display cases", 6, "weeks on loan", 12),
            ("Ceramics tour", "gallery floor area in square meters", 75, "crates requested", 8),
            ("Local photography", "guided tours planned", 10, "framed works requested", 15),
            ("Archive rotations", "reading room seats", 24, "manuscripts requested", 20),
        ),
    ),
    Sector(
        "freight",
        "shipper",
        "carrier's booking office",
        "Can this consignment use the selected service?",
        (
            ("Consolidated route", "cartons in shipment", 14, "longest side in cm", 95),
            ("Evening collection", "pickup window in minutes", 45, "pallet count", 9),
            ("Depot pooling", "days of advance notice", 7, "total mass in kg", 350),
            ("Island transfer", "delivery window in hours", 6, "package count", 28),
            ("Returnable bins", "empty bins ready", 12, "collection stops", 5),
        ),
    ),
    Sector(
        "conference exhibits",
        "exhibitor",
        "conference organizer",
        "Does the proposal meet the exhibit track's terms?",
        (
            ("Poster gallery", "staffed hours", 8, "poster width in cm", 90),
            ("Prototype room", "public demonstrations", 5, "table length in cm", 160),
            ("Book showcase", "titles offered", 18, "shelves requested", 6),
            ("Science pavilion", "interactive sessions", 7, "chairs requested", 24),
            ("Film corner", "scheduled screenings", 6, "running time in minutes", 35),
        ),
    ),
    Sector(
        "community gardens",
        "plot applicant",
        "garden committee",
        "Is the application eligible under this garden scheme?",
        (
            ("Shared orchard", "volunteer hours pledged", 16, "trees requested", 8),
            ("Pollinator beds", "native species planned", 12, "bed area in square meters", 20),
            ("Seed library", "seed packets contributed", 30, "varieties requested", 10),
            ("Greenhouse rotation", "watering shifts offered", 6, "trays requested", 24),
            ("Harvest kitchen", "workshop hours offered", 9, "storage bins requested", 7),
        ),
    ),
)


def resolve(require_both, limits, amounts):
    """Evaluate every completion of the comparisons left unknown by the visible record."""
    unknown = []
    possible = []
    for index, (limit, amount) in enumerate(zip(limits, amounts, strict=True)):
        if limit is None or amount is None:
            unknown.append("desk" if limit is None else "person")
            possible.append((False, True))
        else:
            possible.append((amount >= limit if index == 0 else amount <= limit,))
    outcomes = {(all(bits) if require_both else any(bits)) for bits in product(*possible)}
    if len(outcomes) == 1:
        return "yes" if True in outcomes else "no"
    if len(unknown) != 1:
        raise ValueError("An unresolved decision needs a unique evidence source")
    return unknown[0]


def _record(sector, scheme, require_both, limits, amounts, style):
    name, first, _, second, _ = scheme
    fields = (first, second)
    mode = (
        ("Both conditions are mandatory.", "Meeting either condition is sufficient."),
        ("Each of the two tests must pass.", "One passing test qualifies the request, even if the other fails."),
        ("Approval requires both checks to pass.", "The program accepts applications passing one or both checks."),
        ("Qualifies exactly when both checks pass.", "A request qualifies unless both checks fail."),
    )[style][int(not require_both)]
    rules, facts = [], []
    for index, field in enumerate(fields):
        relation = ("minimum", "maximum")[index]
        if limits[index] is not None:
            rules.append(f"{field} ({relation} {limits[index]})")
        elif style in (0, 3):
            rules.append(f"{field} ({relation} in the full policy)")
        if amounts[index] is not None:
            facts.append(f"{field} = {amounts[index]}")
        elif style in (0, 3):
            facts.append(f"{field} unreported")
    rule = ", ".join(rules)
    facts_text = ", ".join(facts)
    if style == 0:
        return f"{name}. {mode} Terms on file: {rule}.\nRequest from the {sector.person}: {facts_text}. Sent on 4 May."
    if style == 1:
        return f"{name} request, batch 26. The {sector.person} reports {facts_text}.\nPolicy extract: {rule}. {mode}"
    if style == 2:
        return f"Review queue 14 | {name}\n{mode} Published limits: {rule}.\nApplication details: {facts_text}."
    return f"{name} — intake copy 7.\nFiled by the {sector.person}: {facts_text}.\nTerms: {rule}. {mode}"


def _quartet(sector, scheme, index, sector_index):
    require_both = index % 2 == 0
    style = (index + sector_index) % 4
    missing = (index // 2 + sector_index) % 2
    other = 1 - missing
    limits = [scheme[2] + index % 2, scheme[4] + index % 2]
    # Keep the visible comparison nondecisive in both evidence requests.
    passes = [require_both, require_both]
    passes[missing] = index in (0, 3, 4, 7, 9)
    amounts = [
        limit + (1 if passed else -1) * (1 if i == 0 else -1) * (index % 3 if passed else 1 + index % 3)
        for i, (limit, passed) in enumerate(zip(limits, passes, strict=True))
    ]
    group = digest(f"decide-holdout-v1/{sector.name}/{index}")[:18]
    criteria = {
        "yes": "Confirm that the request qualifies.",
        "no": "Tell the requester the terms are not met.",
        "person": f"Ask the {sector.person} to provide an application detail.",
        "desk": f"Get the applicable policy limit from the {sector.desk}.",
    }
    question = (
        f"{sector.question} The only checks are a minimum for {scheme[1]} and a maximum for {scheme[3]}. "
        "Use only the record. Seek more information only if needed."
    )
    for view in ("complete", "person", "desk", "decisive"):
        visible_limits, visible_amounts = limits.copy(), amounts.copy()
        omitted = view
        if view == "decisive":
            omitted = "person" if (index + index // 2 + sector_index) % 2 else "desk"
            visible_amounts[other] = limits[other] + (-1 if require_both else 1) * (1 if other == 0 else -1)
        if omitted == "person":
            visible_amounts[missing] = None
        elif omitted == "desk":
            visible_limits[missing] = None
        yield {
            "id": "hold-" + digest(f"{group}/{view}")[:20],
            "group": group,
            "menu_id": group,
            "domain": sector.name,
            "view": view,
            "state": _record(sector, scheme, require_both, visible_limits, visible_amounts, style),
            "question": question,
            "criteria": criteria,
            "gold": resolve(require_both, visible_limits, visible_amounts),
        }


def cases():
    for sector_index, sector in enumerate(SECTORS):
        for index in range(10):
            yield from _quartet(sector, sector.schemes[index // 2], index, sector_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, cases())
