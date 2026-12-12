"""Exercise the public Decide retraining command without network access or a GPU."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import decide_retrain
import pytest


@pytest.fixture
def replay(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    paths = ("scale/training-items.jsonl", "sharc-dev.jsonl")
    for name in paths:
        (cache / name).parent.mkdir(exist_ok=True)
        (cache / name).write_text(name)

    def download(repo, name, *, repo_type, revision):
        assert repo == "praxelhq/halo-hiring-evidence-data"
        assert revision == "b5585ec402f167c942d1148696d46380261aac12"
        assert repo_type == "dataset"
        assert name in paths
        return cache / name

    def generate(source, training):
        assert source.read_text() == paths[0]
        training.mkdir()
        for name in ("sft.jsonl", "decide-dev.jsonl"):
            (training / name).write_text(f"decide-v1/{name}")

    checks = {name: hashlib.sha256(name.encode()).hexdigest() for name in decide_retrain.INPUTS}
    command = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(decide_retrain, "build", generate)
    monkeypatch.setattr(decide_retrain, "INPUTS", checks)
    monkeypatch.setattr(decide_retrain.subprocess, "run", command)
    return tmp_path.resolve() / "result", command


@pytest.mark.parametrize("seed", decide_retrain.SEEDS)
def test_replay_registered_study(replay, seed):
    output, command = replay
    decide_retrain.main([str(output), "--seed", str(seed)])
    training = output / "data/decide-v1"
    command.assert_called_once_with(
        [
            sys.executable,
            Path(__file__).resolve().with_name("study.py"),
            "train",
            output,
            training,
            str(seed),
            training / "decide-dev.jsonl",
            output / "data/sharc-dev.jsonl",
        ],
        check=True,
    )


@pytest.mark.parametrize("name", ("decide-v1/sft.jsonl", "decide-v1/decide-dev.jsonl", "sharc-dev.jsonl"))
def test_replay_refuses_input_drift(replay, name):
    output, command = replay
    decide_retrain.INPUTS[name] = "0" * 64
    with pytest.raises(ValueError, match="Checksum failed for " + name):
        decide_retrain.main([str(output)])
    command.assert_not_called()


def test_replay_refuses_stale_adapter_and_unregistered_seed(replay):
    output, command = replay
    (output / "adapter").mkdir(parents=True)
    with pytest.raises(ValueError, match="previous fit"):
        decide_retrain.main([str(output)])
    with pytest.raises(SystemExit) as error:
        decide_retrain.main([str(output), "--seed", "1"])
    assert error.value.code == 2
    command.assert_not_called()
