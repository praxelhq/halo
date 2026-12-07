import csv
import json
from collections import Counter
from pathlib import Path

import pytest
from ask import decide
from data import ACTIONS, project, read_rows, write_rows
from episodes import cases, execute, export_review
from hosted import choice_question
from nyc_report import request_if_missing
from rewards import combine, groups


def test_named_choice_questions_keep_their_own_menus_and_validate_before_inference():
    request = json.loads(Path(__file__).with_name("example-request.json").read_text())
    calls = []

    class Model:
        def decide(self, state, instructions, menu):
            calls.append((state, instructions))
            choices = list(menu)
            return {"choice": choices[0], "probs": {k: float(k == choices[0]) for k in choices}}

    response = decide(Model(), request)
    for name, answer in response["answers"].items():
        assert answer["probabilities"].keys() == request["questions"][name]["criteria"].keys()
    assert len(calls) == 2
    request["questions"]["sponsorship"]["criteria"] = {}
    with pytest.raises(ValueError, match="between two and 26"):
        decide(Model(), request)
    assert len(calls) == 2


def test_comparator_encoding_preserves_semantic_order_and_descriptions():
    row = {"id": "posting", "question": "What next?", "criteria": {"yes": "Supported", "ask": "Need employer details"}}
    for rotation in (0, 1):
        aliases, encoded = choice_question(row, rotation)
        names, native = choice_question(row, rotation, named=True)
        assert list(aliases.values()) == list(names)
        assert native["decision"]["criteria"] == {k: row["criteria"][k] for k in names}
        assert encoded["decision"]["criteria"] == {k: f"{v}: {row['criteria'][v]}" for k, v in aliases.items()}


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


def test_a_missing_pay_fact_can_be_irrelevant_to_the_answer():
    rows = list(cases("nyc"))
    partial = [r for r in rows if r["mode"] == "partial"]
    assert len(rows) == 384 and len(partial) == 96 and len({r["agency"] for r in rows}) == 32
    assert sum(r["partial_decisive"] for r in partial) == 48
    for r in partial:
        direct = execute(r, lambda view: {"choice": "no"})
        assert direct["supported_answer"] == r["partial_decisive"]
        acquired = execute(r, request_if_missing)
        assert acquired["supported_answer"]
        assert acquired["first_correct"] != r["partial_decisive"]


def test_rewards_require_every_scored_choice(tmp_path):
    control, verdicts, combined = (tmp_path / f for f in ["control.jsonl", "verdicts.jsonl", "combined.jsonl"])
    row = next(groups())
    write_rows(control, [row])
    judged = {**row, "rewards": [0.5] * len(row["completions"])}
    write_rows(verdicts, [judged])
    combine(control, verdicts, combined)
    assert read_rows(combined)[0]["rewards"] == [(x + 0.5) / 2 for x in row["rewards"]]
    write_rows(verdicts, [{**judged, "completions": judged["completions"][:-1]}])
    with pytest.raises(ValueError, match="coverage"):
        combine(control, verdicts, combined)
    write_rows(verdicts, [judged, judged])
    with pytest.raises(ValueError, match="identical groups"):
        combine(control, verdicts, combined)
