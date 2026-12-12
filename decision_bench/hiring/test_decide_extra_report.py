"""Check paired BoolQ scoring with synthetic questions and synthetic receipts."""

import json
import subprocess
import sys
from pathlib import Path

import decide_extra_report
import pytest
from data import write_rows
from decide_external import INDICES, cases


@pytest.fixture
def sample(tmp_path):
    records = {
        key: {"question": f"Is block {key} open", "passage": f"Schedule for {key}", "answer": i % 2 == 0}
        for i, key in enumerate(INDICES)
    }
    holdout = tmp_path / "holdout.jsonl"
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    rows = list(cases(records))
    receipts = [{"id": row["id"], "group": row["group"], "choice": row["gold"]} for row in rows]
    write_rows(holdout, rows)
    write_rows(predictions / "base.jsonl", [{**r, "choice": "desk"} for r in receipts])
    write_rows(predictions / "scale.jsonl", receipts)
    write_rows(predictions / "decide.jsonl", reversed(receipts))
    return holdout, predictions, rows, receipts


def test_pair_success_and_failures(sample, tmp_path):
    holdout, predictions, _, receipts = sample
    receipts[0]["choice"] = "desk"
    receipts[1]["choice"] = "no"
    receipts[2]["choice"] = "yes"
    for i in (4, 7):
        receipts[i].update(choice=None, error="timeout")
    write_rows(predictions / "jev.jsonl", receipts)
    output = tmp_path / "report.json"
    subprocess.run([sys.executable, Path(decide_extra_report.__file__), holdout, predictions, output], check=True)
    summary = json.loads(output.read_text())
    assert (summary["pairs"], summary["cases"]) == (100, 200)
    assert summary["missing_comparators"] == ["gemini", "native", "openai", "perplexity"]
    models = summary["models"]
    assert models["base"]["correct"] == 100 and models["base"]["pairs_correct"] == 0
    assert models["decide"]["vs_base"] == {"pp": 100, "bootstrap_95_pp": [100, 100]}
    model = models["jev"]
    assert model["pairs_correct"] == 96
    assert model["correct"] == 195 and model["full_correct"] == 97 and model["unrelated_correct"] == 98
    assert model["unsupported_guesses"] == model["unnecessary_followups"] == 1
    assert model["provider_errors"] == 2
    assert model["full_provider_errors"] == model["unrelated_provider_errors"] == 1
    assert model["vs_base"]["pp"] == 96
    low, high = model["vs_base"]["bootstrap_95_pp"]
    assert low < 96 < high
    write_rows(predictions / "jev.jsonl", reversed(receipts))
    assert decide_extra_report.report(holdout, predictions)["models"]["jev"]["vs_base"] == model["vs_base"]


def test_same_individual_accuracy_can_have_different_pair_success(sample):
    holdout, predictions, _, receipts = sample
    for row in receipts[:100]:
        row["choice"] = "yes" if row["choice"] == "desk" else "desk"
    write_rows(predictions / "scale.jsonl", receipts)
    models = decide_extra_report.report(holdout, predictions)["models"]
    assert models["base"]["correct"] == models["scale"]["correct"] == 100
    assert models["scale"]["vs_base"]["pp"] == 50


@pytest.mark.parametrize(
    "change",
    [{"state": "wrong"}, {"question": "wrong"}, {"gold": "yes"}, {"view": "full"}, {"passage_row": INDICES[0]}],
)
def test_invalid_control(sample, change):
    holdout, predictions, rows, _ = sample
    rows[1].update(change)
    write_rows(holdout, rows)
    with pytest.raises(ValueError):
        decide_extra_report.report(holdout, predictions)


def test_incomplete_or_wrong_receipts(sample):
    holdout, predictions, _, receipts = sample
    path = predictions / "decide.jsonl"
    path.unlink()
    with pytest.raises(ValueError, match="Missing model"):
        decide_extra_report.report(holdout, predictions)
    write_rows(path, receipts[:-1])
    with pytest.raises(ValueError, match="Case IDs differ"):
        decide_extra_report.report(holdout, predictions)
    receipts[0]["choice"] = "person"
    write_rows(path, receipts)
    with pytest.raises(ValueError, match="Invalid choice"):
        decide_extra_report.report(holdout, predictions)
