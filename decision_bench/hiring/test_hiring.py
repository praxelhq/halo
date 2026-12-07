import csv
from collections import Counter
from pathlib import Path

from data import ACTIONS, project
from episodes import cases, execute, export_review


def test_sharc_projects_only_visible_information():
    record = {
        "utterance_id": "x",
        "tree_id": "t",
        "source_url": "src",
        "snippet": "Rule",
        "scenario": "Facts",
        "question": "Question?",
        "history": [],
        "evidence": ["SECRET"],
        "answer": "Missing gold question?",
    }
    r = project(record)
    assert r["gold"] == "inquire" and r["criteria"] == ACTIONS
    assert "SECRET" not in r["state"] and "Missing gold" not in r["state"]


def test_case_balance_and_unambiguous_environment():
    for source, n in [("notices", 20), ("praxy", 12)]:
        rows = list(cases(source))
        assert len(rows) == len({r["id"] for r in rows}) == 3 * n
        assert Counter(r["mode"] for r in rows) == dict.fromkeys(["applicant", "document", "answer"], n)
        assert len({r["group"] for r in rows}) == n
        for r in rows:
            sequence = iter([r["gold"], r["terminal"]])

            def oracle(view, sequence=sequence):
                assert set(view) == {"id", "group", "state", "criteria", "question"}
                return {"choice": next(sequence)}

            result = execute(r, oracle)
            assert result["first_correct"] and result["supported_answer"] and not result["unnecessary_questions"]
            if r["mode"] != "answer":
                guessed = execute(r, lambda view, label=r["terminal"]: {"choice": label})
                assert guessed["answer_correct"] and guessed["premature_answer"] and not guessed["supported_answer"]


def test_review_labels_hidden(tmp_path: Path):
    path = tmp_path / "blind.csv"
    export_review(path)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 60
    assert not any(r["preferred_first_action"] or r["evidence_page_or_passage"] for r in rows)
