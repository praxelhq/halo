import csv
import json

import adjudicate
import play
import pytest
import vacancy_eval
from data import read_rows, write_rows


def test_reviews_control_benchmark_scoring_and_resume(tmp_path, monkeypatch):
    examples = [
        {
            "id": i,
            "group": "fictional",
            "state": "A fictitious record",
            "question": "Is the sample condition met?",
            "source": "fixture",
            "criteria": {"yes": "Yes", "no": "No", "open": "Read record", "ask": "Request fact"},
            "responses": {"open": "A fixture rule", "ask": "A fixture fact"},
            "gold": "no",
            "terminal": "no",
        }
        for i in ("agreed", "disputed", "ambiguous")
    ]
    for module in (adjudicate, vacancy_eval, play):
        monkeypatch.setattr(module, "cases", lambda _source: iter(examples))

    def export(name, rows):
        path = tmp_path / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return path

    rows = [
        {
            "id": c["id"],
            "state": c["state"],
            "question": c["question"],
            "source": c["source"],
            "actions": json.dumps(c["criteria"]),
            "followup_responses_for_final_answer": json.dumps(c["responses"]),
            "preferred_first_action": "open",
            "acceptable_alternatives": "ask",
            "final_answer_after_observations": "unresolved" if c["id"] == "ambiguous" else "yes",
            "evidence_page_or_passage": "fixture passage",
            "notes": "",
        }
        for c in examples
    ]
    a = export("review-a.csv", rows)
    b = export("review-b.csv", [rows[0], {**rows[1], "preferred_first_action": "ask"}, rows[2]])
    labels = tmp_path / "frozen.json"
    pending = adjudicate.compare(a, b)
    labels.write_text(json.dumps(pending))
    with pytest.raises(ValueError, match="disagreements"):
        vacancy_eval.VacancyReview(labels)
    resolutions = export("resolved.csv", [{**r, "notes": "Documented fixture decision"} for r in rows[1:]])
    frozen = adjudicate.compare(a, b, resolutions=resolutions)
    assert frozen["first_action_agreements"] == 2 and frozen["terminal_agreements"] == 3
    labels.write_text(json.dumps(frozen))
    review = vacancy_eval.VacancyReview(labels)
    calls = []

    def choose(visible):
        assert set(visible) == {"id", "group", "state", "criteria", "question"}
        calls.append(visible["id"])
        return {"choice": "ask" if "ask" in visible["criteria"] else "yes"}

    out = tmp_path / "receipts.jsonl"
    play.run("notices", choose, out, review)
    play.run("notices", choose, out, review)
    assert calls == ["agreed", "agreed", "disputed", "disputed"]
    assert review.score(out) == {
        "review_sha256": review.sha256,
        "original_cases": 3,
        "excluded": 1,
        "expected": 2,
        "returned": 2,
        "provider_errors": 0,
        "preferred_first_action": 0,
        "acceptable_first_action": 2,
        "final_answer_agreement": 2,
        "acceptable_first_and_correct_final": 2,
    }
    original = read_rows(out)
    assert all("first_correct" not in r for r in original)
    write_rows(out, [*original, original[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        review.score(out)
    write_rows(out, original)
    labels.write_text(json.dumps(frozen, indent=2))
    with pytest.raises(ValueError, match="different review"):
        play.run("notices", choose, out, vacancy_eval.VacancyReview(labels))
    original[0]["turns"][0]["observation"] = "altered"
    write_rows(out, original)
    with pytest.raises(ValueError, match="altered evidence"):
        review.score(out)
    with pytest.raises(ValueError, match="requires its frozen"):
        play.run("notices", choose, out)
    altered = export("edited.csv", [{**rows[0], "question": "A different question"}, *rows[1:]])
    with pytest.raises(ValueError, match="differ from the original"):
        adjudicate.compare(altered, b)
