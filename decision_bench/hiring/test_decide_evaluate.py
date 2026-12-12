import json
import sys
from pathlib import Path
from types import SimpleNamespace

import ask
import pytest
from data import ordered, read_rows
from decide_evaluate import evaluate, materials


def test_local_evaluation_replays_menu_and_never_sends_labels(tmp_path):
    (path,) = materials(tmp_path, external=False)
    items = read_rows(path)
    recorded = []

    class Fixture:
        def decide(self, state, question, menu):
            recorded.append((state, question, list(menu)))
            return {"choice": "desk"}

    out = tmp_path / "predictions.jsonl"
    summary = evaluate(Fixture(), path, out)
    assert recorded == [(row["state"], row["question"], ordered(row, 0)) for row in items]
    assert summary == {"correct": 40, "n": 160, "complete_groups": 0, "groups": 40}
    assert [r["id"] for r in read_rows(out)] == [r["id"] for r in items]


def test_decide_profile_loads_designated_adapter_and_replays_source_question(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Unknown decision profile"):
        ask.load_model("unknown")

    def download(repo, revision, allow_patterns):
        assert (repo, revision) == (ask.ADAPTER, ask.DECIDE_REV)
        assert allow_patterns == [
            "variants/decide-1701/" + n for n in ("adapter_config.json", "adapter_model.safetensors")
        ]
        return tmp_path

    monkeypatch.setitem(sys.modules, "decide", SimpleNamespace(GlimmerChoices=lambda base, path: (base, path)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    assert ask.load_model("decide", "checkpoint") == ("checkpoint", tmp_path / "variants/decide-1701")
    request = json.loads(Path(__file__).with_name("example-decide-request.json").read_text())
    question = ask.questions(request, "decide")["loan"]
    row = read_rows(materials(tmp_path, external=False)[0])[1]
    assert (request["state"], question["instructions"]) == (row["state"], row["question"])
    assert list(question["criteria"].items()) == [(k, row["criteria"][k]) for k in ordered(row, 0)]
