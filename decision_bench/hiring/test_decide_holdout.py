"""Audit frozen policy answers independently, from only the text available to the models."""

import hashlib
import re
from collections import Counter, defaultdict
from itertools import product

from data import ordered, write_rows
from decide_holdout import cases


def _visible_answer(state, question):
    fields = re.search(r"a minimum for (.+?) and a maximum for (.+?)\.", question).groups()
    conjunction = (
        "Both conditions are mandatory.",
        "Each of the two tests must pass.",
        "Approval requires both checks to pass.",
        "Qualifies exactly when both checks pass.",
    )
    disjunction = (
        "Meeting either condition is sufficient.",
        "One passing test qualifies the request, even if the other fails.",
        "The program accepts applications passing one or both checks.",
        "A request qualifies unless both checks fail.",
    )
    assert sum(phrase in state for phrase in conjunction + disjunction) == 1
    needs_both = any(phrase in state for phrase in conjunction)
    numbers = []
    gap = []
    for field, bound in zip(fields, ("minimum", "maximum"), strict=True):
        for source, pattern in (("person", r" = (\d+)"), ("desk", rf" \({bound} (\d+)\)")):
            matches = re.findall(re.escape(field) + pattern, state)
            if matches:
                assert len(matches) == 1 and 1 < int(matches[0]) < 1000
                numbers.append([int(matches[0])])
            else:
                gap.append(source)
                # Either extreme is possible for every absent policy or application value.
                numbers.append([1, 1000])
    assert len(gap) <= 1
    answers = set()
    for first, minimum, second, maximum in product(*numbers):
        passes = int(first >= minimum) + int(second <= maximum)
        answers.add("yes" if passes >= (2 if needs_both else 1) else "no")
    return (gap[0] if len(answers) == 2 else answers.pop()), gap


def test_published_content_and_distribution(tmp_path):
    rows = list(cases())
    assert len(rows) == len({row["state"] for row in rows}) == len({row["id"] for row in rows}) == 160
    domains = {"museum loans", "freight", "conference exhibits", "community gardens"}
    actions = {"yes", "no", "desk", "person"}
    assert Counter((row["domain"], row["gold"]) for row in rows) == dict.fromkeys(product(domains, actions), 10)
    path = tmp_path / "holdout.jsonl"
    write_rows(path, rows)
    expected = "967efdcf0fe30164d2aee1e1b6c4c001ed9129dbcfeab725fb0cb7c65df11826"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


def test_answer_from_visible_record_and_matched_comparisons():
    groups = defaultdict(dict)
    for row in cases():
        groups[row["group"]][row["view"]] = row
    assert len(groups) == 40
    for quartet in groups.values():
        assert set(quartet) == {"complete", "person", "desk", "decisive"}
        assert len({tuple(ordered(row, 0)) for row in quartet.values()}) == 1
        for view, row in quartet.items():
            assert row["criteria"] == quartet["complete"]["criteria"]
            assert row["question"] == quartet["complete"]["question"]
            answer, gap = _visible_answer(row["state"], row["question"])
            assert answer == row["gold"] and answer in row["criteria"]
            if view in ("person", "desk"):
                assert gap == [view] and answer == view
            elif view == "complete":
                assert not gap
            else:
                assert len(gap) == 1 and answer in ("yes", "no")
                before = quartet[gap[0]]["state"]
                after = row["state"]
                assert re.sub(r"\d+", "#", before) == re.sub(r"\d+", "#", after)
                differences = zip(re.findall(r"\d+", before), re.findall(r"\d+", after), strict=True)
                assert sum(a != b for a, b in differences) == 1
