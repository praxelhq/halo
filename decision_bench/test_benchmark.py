"""Regression checks for choice rotation, train/test separation and the unit of analysis."""

from collections import Counter

import pytest
from cases import items, ordered, training_rows
from report import stats


def test_training_and_evaluation_have_disjoint_evidence_and_questions():
    splits = [{(row["state"], row["question"]) for row in items(name)} for name in ("train", "test", "transfer")]
    assert [len(split) for split in splits] == [144, 48, 90]
    assert sum(map(len, splits)) == len(set.union(*splits))
    assert len(training_rows()) == 432
    assert sorted(Counter(row["gold"] for row in items("transfer")).values()) == [30, 30, 30]


def test_confirmation_uses_distinct_balanced_premises():
    first = list(items("transfer"))
    second = list(items("confirm"))
    assert len({r["state"] for r in first + second}) == 390
    assert len({r["id"] for r in first + second}) == 390
    assert sorted(Counter(r["gold"] for r in second).values()) == [100, 100, 100]


def test_rotation_preserves_option_meaning_and_separates_accuracy_from_stability():
    case = next(items("test"))
    keys = list(case["criteria"])
    rotations = [ordered(case, i) for i in range(3)]
    assert all(set(order) == set(keys) for order in rotations)
    assert {order.index(case["gold"]) for order in rotations} == {0, 1, 2}

    wrong = next(k for k in keys if k != case["gold"])
    rows = {}
    for i, choice in enumerate([case["gold"], case["gold"], wrong]):
        rows[case["id"], i] = {"choice": choice, "probs": {k: float(k == choice) for k in keys}, "seconds": 1}
    summary = stats(rows, [case], 3)
    assert (summary["correct"], summary["n"], summary["stable"], summary["stable_n"]) == (1, 1, 0, 1)

    rows[case["id"], 0]["probs"] = {"bogus": 1}
    with pytest.raises(ValueError, match="Malformed evidence"):
        stats(rows, [case], 3)
