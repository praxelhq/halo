"""Reproduce the controlled and transfer benchmarks and train the adapter in the Halo image."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ROOT = Path(__file__).resolve().parents[1]
RECIPE = "examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml"


def reproduce(dst, seed=604, commit=None):
    src = ROOT
    base = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=os.getenv("HF_HUB_CACHE"),
        local_files_only=os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "TRUE", "YES"},
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"],
    )
    dst = Path(dst).resolve()
    os.environ["PYTHONPATH"] = os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])
    dst.mkdir(parents=True, exist_ok=True)
    template = src / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    evaluate = [sys.executable, str(src / "decision_bench/evaluate_glimmer.py"), base, str(template)]
    checkpoints = dst / "adapter"
    times = dst / "times.json"
    summary = json.loads(times.read_text()) if times.is_file() else {}

    def step(name, cmd):
        start = time.monotonic()
        try:
            subprocess.run([str(x) for x in cmd], check=True, cwd=src)
        finally:
            summary[name] = round(time.monotonic() - start, 3)
            times.write_text(json.dumps(summary))
            if commit is not None:
                commit()

    def valid_result(file):
        if not file.is_file():
            return False
        try:
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            keys = {(row["id"], row["rotation"]) for row in rows if "probs" in row}
        except (ValueError, KeyError):
            return False
        return len(rows) == 234 and len(keys) == 234

    if not valid_result(dst / "base.jsonl"):
        step("base_evaluation", evaluate + [dst / "base.jsonl"])
    step("build_data", [sys.executable, src / "decision_bench/cases.py", dst / "data"])
    config = yaml.safe_load((src / RECIPE).read_text())
    config.update(
        model_name_or_path=base,
        dataset=[str(dst / "data" / "training.jsonl")],
        chat_template=str(template),
        output_dir=str(dst / "training"),
        use_peft=True,
        lora_r=16,
        lora_alpha=32,
        learning_rate=0.00012,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=1.0,
        max_length=384,
        warmup_steps=4,
        test_size=0.025,
        eval_strategy="no",
        save_strategy="epoch",
        report_to="none",
        logging_steps=5,
        dataloader_num_workers=0,
        seed=seed,
        data_seed=604,
        bf16=True,
    )
    cfg = dst / "pilot.yaml"
    if cfg.is_file() and yaml.safe_load(cfg.read_text()) != config:
        raise ValueError(f"Run configuration changed. Use a fresh output directory: {dst}")
    cfg.write_text(yaml.safe_dump(config, sort_keys=False))
    if not checkpoints.exists():
        step("halo_sft", [sys.executable, src / "scripts/training/sft.py", cfg])
        saved = list((dst / "training").glob("checkpoint-*/adapter_model.safetensors"))
        if len(saved) != 1 or not saved[0].with_name("adapter_config.json").is_file():
            raise RuntimeError("Expected one complete PEFT checkpoint at the end of the epoch.")
        saved[0].parent.rename(checkpoints)
        if commit is not None:
            commit()
    if not all((checkpoints / name).is_file() for name in ["adapter_config.json", "adapter_model.safetensors"]):
        raise RuntimeError(f"Incomplete adapter in {checkpoints}")
    if not valid_result(dst / "trained.jsonl"):
        step("trained_evaluation", evaluate + [dst / "trained.jsonl", "--adapter", checkpoints])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=604)
    arguments = parser.parse_args()
    reproduce(arguments.output, arguments.seed)
