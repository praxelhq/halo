import json

import pytest
from data import write_rows
from decide_demo import LABELS, build
from decide_holdout import cases
from decide_records import SEEDS, _hash, development, transfer
from decide_report import report


def test_development_preserves_seed_and_refuses_partial_runs(tmp_path):
    data = tmp_path / "decide-v1"
    data.mkdir()
    (data / "sft.jsonl").write_text("training data")
    write_rows(data / "decide-dev.jsonl", [{"id": "a", "gold": "yes"}])
    write_rows(tmp_path / "sharc-dev.jsonl", [{"id": "b", "gold": "yes"}])
    for seed in SEEDS:
        folder = tmp_path / f"fit-{seed}"
        (folder / "adapter").mkdir(parents=True)
        (folder / "adapter/trainer_state.json").write_text('{"global_step": 125, "epoch": 1.0}')
        (folder / "adapter/adapter_model.safetensors").write_text(str(seed))
        (folder / "training-data.sha256").write_text(_hash(data / "sft.jsonl"))
        for name in ("base", "original", "trained"):
            predicted = "yes" if name == "trained" and seed != 1703 else "no"
            write_rows(
                folder / f"{name}.jsonl",
                [
                    {"id": "a", "suite": "decide-dev", "choice": predicted},
                    {"id": "b", "suite": "sharc-dev", "choice": "yes"},
                ],
            )
    result = development(tmp_path, tmp_path, tmp_path)
    assert result["advance"] and result["designated_seed"] == 1701
    (tmp_path / "fit-1701/trained.jsonl").write_text((tmp_path / "fit-1701/original.jsonl").read_text())
    assert not development(tmp_path, tmp_path, tmp_path)["advance"]
    (tmp_path / "fit-1701/base.jsonl").write_text("")
    with pytest.raises(ValueError, match="Missing or duplicate"):
        development(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="development decision"):
        transfer(tmp_path, tmp_path, tmp_path)


def test_replay_uses_matching_measurements(tmp_path):
    source = tmp_path / "cases.jsonl"
    write_rows(source, cases())
    receipts = tmp_path / "decide-test"
    receipts.mkdir()
    for model in LABELS:
        write_rows(receipts / f"{model}.jsonl", [{"id": r["id"], "choice": "desk"} for r in cases()])
    summary = report(source, receipts)
    summary["openrouter"] = {"calls": 640}
    (tmp_path / "decide-test.json").write_text(json.dumps(summary))
    target = tmp_path / "decisions.js"
    build(source, tmp_path, target)
    rows = json.loads(target.read_text().removeprefix("window.DECISIONS = ").strip().removesuffix(";"))["cases"]
    assert len(rows) == 160 and all(row["predictions"] == dict.fromkeys(LABELS, "desk") for row in rows)
    write_rows(receipts / "scale.jsonl", [{"id": r["id"], "choice": "yes"} for r in cases()])
    with pytest.raises(ValueError, match="changed"):
        build(source, tmp_path, target)
