"""Rebuild the frozen paired work-location test and its deterministic text comparator."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

from data import write_rows
from decision_policy import MENU
from reviewed import QUESTIONS

SNAPSHOT = Path(__file__).with_suffix(".tsv")
SHA = "ed811716c00f6b65844eb8174a707b7336191c85d79e2a676d505e17dc6366f6"


def cases():
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != SHA:
        raise ValueError("The frozen work-location snapshot changed")
    with SNAPSHOT.open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            key = "worksite-" + row["source"].rsplit("/", 1)[1]
            for view in ("visible", "withheld"):
                yield {
                    "id": key + "-" + view,
                    "group": key,
                    "menu_id": key,
                    "employer": row["employer"],
                    "view": view,
                    "source": row["source"],
                    "state": row[view],
                    "question": QUESTIONS["remote"] + " Use only the supplied excerpt and choose the next action.",
                    "criteria": MENU,
                    "gold": ("yes" if row["workplace"] == "Remote" else "no") if view == "visible" else "employer",
                }


def text_rule(state):
    text = state.lower()
    if re.search(r"no minimum in-office|no required commute|no commuting|optional co-working", text):
        return "yes"
    if re.search(r"not (?:a remote role|eligible for remote)|hybrid|in-person attendance|fully in-office", text):
        return "no"
    if re.search(r"in-office (?:presence|days)|work (?:from|in) (?:the|our) .*office|office .{0,24}days|onsite", text):
        return "no"
    if re.search(
        r"remote[- ]first|all-remote|fully distributed team|remote (?:role|position)|(?:is|work) remot", text
    ):
        return "yes"
    if re.search(r"work from anywhere|natively remote", text):
        return "yes"
    return "employer"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_rows(parser.parse_args().output, cases())
