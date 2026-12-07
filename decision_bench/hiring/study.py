"""Train a Muse Glimmer adapter with Halo or score a common decision menu from its checkpoint."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from data import ordered, read_rows
from huggingface_hub import snapshot_download
from reproduce import MODEL, REVISION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def score(checkpoint, adapter, datasets, out):
    from decide import GlimmerChoices  # noqa: PLC0415 -- loaded only inside the GPU image

    decider = GlimmerChoices(checkpoint, adapter)
    with out.open("w", buffering=1) as f:
        for path in datasets:
            for row in read_rows(path):
                keys = ordered(row, 0)
                pred = decider.decide(row["state"], row["question"], {k: row["criteria"][k] for k in keys})
                f.write(json.dumps({"id": row["id"], "group": row["group"], "suite": path.stem, **pred}) + "\n")


def run(out, data, seed, datasets):
    base = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=os.getenv("HF_HUB_CACHE"),
        local_files_only=os.getenv("HF_HUB_OFFLINE") == "1",
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"],
    )
    out.mkdir(parents=True, exist_ok=True)
    template = ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    cfg = yaml.safe_load((HERE / "glimmer-hiring.yaml").read_text())
    cfg.update(
        model_name_or_path=base,
        dataset=[str(data / "sft.jsonl")],
        output_dir=str(out / "fit"),
        seed=seed,
        data_seed=seed,
        chat_template=str(template),
    )
    recipe = out / "train.yaml"
    fingerprint = hashlib.sha256((data / "sft.jsonl").read_bytes()).hexdigest()
    fingerprint_path = out / "training-data.sha256"
    if recipe.exists() and yaml.safe_load(recipe.read_text()) != cfg:
        raise ValueError("Use a new output directory for a different recipe.")
    if fingerprint_path.exists() and fingerprint_path.read_text() != fingerprint:
        raise ValueError("The training data changed. Use a new output directory.")
    recipe.write_text(yaml.safe_dump(cfg))
    fingerprint_path.write_text(fingerprint)
    if not (out / "adapter" / "adapter_model.safetensors").exists():
        trainer_env = os.environ.copy()
        trainer_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), trainer_env.get("PYTHONPATH"))))
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/training/sft.py"), str(recipe)], cwd=ROOT, env=trainer_env, check=True
        )
        saved = list((out / "fit").glob("checkpoint-*/adapter_model.safetensors"))
        if len(saved) != 1:
            raise RuntimeError("Expected exactly one saved epoch")
        adapter = saved[0].parent
        config_path = adapter / "adapter_config.json"
        config = json.loads(config_path.read_text())
        config.update(base_model_name_or_path=MODEL, revision=REVISION)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        adapter.rename(out / "adapter")
    for label, options in [("base", []), ("trained", ["--adapter", str(out / "adapter")])]:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "score",
                base,
                str(out / f"{label}.jsonl"),
                *map(str, datasets),
                *options,
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    train = subs.add_parser("train")
    train.add_argument("output", type=Path)
    train.add_argument("data", type=Path)
    train.add_argument("seed", type=int)
    train.add_argument("datasets", type=Path, nargs="+")
    ev = subs.add_parser("score")
    ev.add_argument("checkpoint")
    ev.add_argument("output", type=Path)
    ev.add_argument("datasets", type=Path, nargs="+")
    ev.add_argument("--adapter")
    a = p.parse_args()
    if a.mode == "train":
        run(a.output, a.data, a.seed, a.datasets)
    else:
        score(a.checkpoint, a.adapter, a.datasets, a.output)
