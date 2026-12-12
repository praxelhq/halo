"""Synthetic fixtures for the grouped policy evaluation."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import decide_report
import pytest
from data import write_rows


@pytest.fixture
def run(tmp_path):
    holdout = tmp_path / "decide-test.jsonl"
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    rows = [
        {
            "id": f"{group}-{view}",
            "domain": f"d{group // 10}",
            "group": f"g{group}",
            "view": view,
            "state": f"Test {group} {view}",
            "question": "What next?",
            "criteria": {"yes": "Yes", "no": "No", "desk": "Ask official", "person": "Ask person"},
            "gold": gold,
        }
        for group in range(40)
        for view, gold in (("complete", "yes"), ("person", "person"), ("desk", "desk"), ("decisive", "no"))
    ]
    write_rows(holdout, rows)
    correct = [{"id": r["id"], "choice": r["gold"]} for r in rows]
    write_rows(predictions / "decide.jsonl", reversed(correct))
    write_rows(predictions / "scale.jsonl", correct)
    write_rows(predictions / "base.jsonl", [{**r, "choice": "no"} for r in correct])
    return holdout, predictions, rows, correct


def test_cli_and_provider_failures(run, tmp_path):
    holdout, predictions, _, receipts = run
    receipts[0]["choice"] = "desk"
    receipts[1]["choice"] = "yes"
    receipts[2]["choice"] = "person"
    receipts[3]["choice"] = "yes"
    receipts[4] = {"id": receipts[4]["id"], "error": "HTTP 503"}
    write_rows(predictions / "jev.jsonl", receipts)
    dest = tmp_path / "summary.json"
    subprocess.run([sys.executable, Path(decide_report.__file__), holdout, predictions, dest], check=True)
    summary = json.loads(dest.read_text())
    assert summary["holdout_sha256"] == hashlib.sha256(holdout.read_bytes()).hexdigest()
    assert summary["missing_comparators"] == ["gemini", "native", "openai", "perplexity"]
    assert summary["models"]["decide"]["overall"]["correct"] == 160
    assert summary["models"]["decide"]["vs_base"] == {"pp": 75, "bootstrap_95_pp": [75, 75]}
    jev = summary["models"]["jev"]
    assert jev["overall"] == {
        "correct": 155,
        "n": 160,
        "answerable": 80,
        "requires_followup": 80,
        "unnecessary_followups": 1,
        "unsupported_guesses": 1,
        "wrong_source": 1,
        "incorrect_answers": 1,
        "provider_errors": 1,
    }
    assert jev["groups_correct"] == 38
    assert jev["by_domain"]["d0"]["correct"] == 35
    assert jev["by_view"]["complete"]["provider_errors"] == 1
    assert jev["by_view"]["person"]["unsupported_guesses"] == 1
    assert jev["vs_decide"]["pp"] == -3.125


def test_bootstrap_stratifies_groups_and_ignores_file_order(run):
    holdout, predictions, rows, receipts = run
    flipped = {"yes": "no", "no": "yes", "person": "desk", "desk": "person"}
    # Losing every case of one domain fixes the gap on every stratified draw.
    for receipt in receipts[:40]:
        receipt["choice"] = flipped[receipt["choice"]]
    write_rows(predictions / "base.jsonl", receipts)
    # Losing five entire groups in one domain gives a nonzero interval on the group lattice.
    for i, receipt in enumerate(receipts[20:40], 20):
        receipt["choice"] = rows[i]["gold"]
    write_rows(predictions / "scale.jsonl", receipts)
    models = decide_report.report(holdout, predictions)["models"]
    assert models["decide"]["vs_base"] == {"pp": 25, "bootstrap_95_pp": [25, 25]}
    delta = models["scale"]["vs_decide"]
    assert delta["pp"] == -12.5
    assert delta["bootstrap_95_pp"] == [-20, -5]
    write_rows(holdout, reversed(rows))
    write_rows(predictions / "scale.jsonl", reversed(receipts))
    assert decide_report.report(holdout, predictions)["models"]["scale"]["vs_decide"] == delta


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"id": "unknown"}, "Case IDs differ"),
        ({"id": "0-person"}, "Duplicate id"),
        ({"id": None}, "nonempty string"),
        ({"group": "wrong"}, "Wrong group"),
        ({"choice": []}, "Invalid choice"),
        ({"choice": None}, "Invalid choice"),
        ({"choice": "ask"}, "Invalid choice"),
        ({"error": "timeout"}, "only an error"),
        ({"choice": None, "error": ""}, "only an error"),
    ],
)
def test_invalid_receipts(run, change, match):
    holdout, predictions, _, receipts = run
    receipts[0].update(change)
    write_rows(predictions / "base.jsonl", receipts)
    with pytest.raises(ValueError, match=match):
        decide_report.report(holdout, predictions)


def test_missing_models_and_rows(run):
    holdout, predictions, _, receipts = run
    path = predictions / "scale.jsonl"
    path.unlink()
    with pytest.raises(ValueError, match="Missing model"):
        decide_report.report(holdout, predictions)
    write_rows(path, receipts[:-1])
    with pytest.raises(ValueError, match="Case IDs differ"):
        decide_report.report(holdout, predictions)


@pytest.mark.parametrize(
    "change",
    [{"domain": "new"}, {"gold": "person"}, {"view": "decisive"}, {"criteria": {}}, {"question": " "}],
)
def test_invalid_holdout(run, change):
    holdout, predictions, rows, _ = run
    rows[0].update(change)
    write_rows(holdout, rows)
    with pytest.raises(ValueError):
        decide_report.report(holdout, predictions)
