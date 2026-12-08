"""Bind vacancy traces to the independent review and score the choices reviewers actually labeled."""

import hashlib
import json
from pathlib import Path

from adjudicate import packet_digest
from data import read_rows
from episodes import TERMINAL, cases


class VacancyReview:
    def __init__(self, path: Path):
        blob = path.read_bytes()
        snapshot = json.loads(blob)
        self.sha256 = hashlib.sha256(blob).hexdigest()
        self.cases = {r["id"]: r for r in cases("notices")}
        self.labels = snapshot["labels"]
        self.excluded = snapshot["excluded"]
        if snapshot["requires_adjudication"]:
            raise ValueError("Resolve the recorded disagreements before evaluating any model")
        if (
            snapshot["packet_sha256"] != packet_digest(self.cases)
            or snapshot["total"] != len(self.cases)
            or set(self.labels) & set(self.excluded)
            or self.labels.keys() | self.excluded.keys() != self.cases.keys()
        ):
            raise ValueError("Frozen review differs from the vacancy packet")
        for i, label in self.labels.items():
            actions = {label["first"], *label["alternatives"]}
            if (
                label["terminal"] not in TERMINAL
                or not actions <= self.cases[i]["criteria"].keys()
                or not label["citation"]
            ):
                raise ValueError(f"Invalid frozen label for {i}")
        if any(label["terminal"] != "unresolved" or not label["notes"] for label in self.excluded.values()):
            raise ValueError("Each excluded case needs a documented unresolved outcome")

    def receipts(self, path):
        completed = {}
        errors = 0
        for row in read_rows(path):
            i = row["id"]
            if i not in self.labels or row.get("review_sha256") != self.sha256:
                raise ValueError("Result file contains a different review or an ineligible case")
            if row.get("error"):
                errors += 1
                continue
            if i in completed:
                raise ValueError(f"Duplicate successful episode for {i}")
            turns = row["turns"]
            available = self.cases[i]["criteria"].copy()
            if not 1 <= len(turns) <= 3:
                raise ValueError(f"Invalid number of turns for {i}")
            for step, turn in enumerate(turns, start=1):
                action = turn.get("choice")
                if action not in available or turn.get("error"):
                    raise ValueError(f"Invalid decision in {i}")
                description = available.pop(action)
                if action in TERMINAL:
                    if step != len(turns):
                        raise ValueError(f"Decision after a terminal answer in {i}")
                elif (
                    turn.get("observation") != self.cases[i]["responses"][action]
                    or turn.get("request") != description
                    or (step == len(turns) and step < 3)
                ):
                    raise ValueError(f"Incomplete or altered evidence in {i}")
            completed[i] = row
        return completed, errors

    def score(self, path):
        completed, errors = self.receipts(path)
        preferred = accepted = final = both = 0
        for i, row in completed.items():
            label = self.labels[i]
            first, last = row["turns"][0]["choice"], row["turns"][-1]["choice"]
            acceptable = first in {label["first"], *label["alternatives"]}
            terminal = last == label["terminal"]
            preferred += first == label["first"]
            accepted += acceptable
            final += terminal
            both += acceptable and terminal
        return {
            "review_sha256": self.sha256,
            "original_cases": len(self.cases),
            "excluded": len(self.excluded),
            "expected": len(self.labels),
            "returned": len(completed),
            "provider_errors": errors,
            "preferred_first_action": preferred,
            "acceptable_first_action": accepted,
            "final_answer_agreement": final,
            "acceptable_first_and_correct_final": both,
        }
