"""Train the matched offline-GRPO control or White Circle treatment on one B200."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from study import HERE, MODEL, REVISION, ROOT


def train(data, out, seed):
    base = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=os.getenv("HF_HUB_CACHE"),
        local_files_only=os.getenv("HF_HUB_OFFLINE") == "1",
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"],
    )
    lora = yaml.safe_load((HERE.parent / "glimmer-lora.yaml").read_text())
    cfg = {
        k: lora[k]
        for k in (
            "use_peft",
            "lora_r",
            "lora_alpha",
            "lora_target_modules",
            "bf16",
            "report_to",
            "gradient_checkpointing_kwargs",
            "force_chat_template",
        )
    }
    cfg.update(
        model_name_or_path=base,
        model_revision=REVISION,
        use_liger_kernel=False,
        dataset=[str(data)],
        test_size=0.03,
        loss_type="dapo",
        initial_min_log_prob=-0.5,
        min_log_prob=-3.0,
        kl_beta=0.0,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=0.00001,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        num_train_epochs=1.0,
        weight_decay=0.01,
        max_prompt_length=512,
        max_completion_length=24,
        eval_strategy="no",
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=1,
        logging_steps=2,
        logging_first_step=True,
        generate_eval_examples=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        dataloader_drop_last=True,
        output_dir=str(out / "fit"),
        chat_template=str(ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
        seed=seed,
        data_seed=seed,
    )
    out.mkdir(parents=True, exist_ok=True)
    config = out / "grpo.yaml"
    if config.exists() and yaml.safe_load(config.read_text()) != cfg:
        raise RuntimeError("A different experiment already uses this directory.")
    config.write_text(yaml.safe_dump(cfg))
    if (out / "adapter" / "adapter_model.safetensors").is_file():
        return
    subprocess.run([sys.executable, str(ROOT / "scripts/training/grpo/offline.py"), str(config)], cwd=ROOT, check=True)
    found = list((out / "fit").glob("checkpoint-*/adapter_model.safetensors"))
    if len(found) != 1:
        raise RuntimeError("Expected a saved PEFT checkpoint")
    path = found[0].parent / "adapter_config.json"
    metadata = json.loads(path.read_text())
    metadata.update(base_model_name_or_path=MODEL, revision=REVISION)
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    path.parent.rename(out / "adapter")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1701)
    args = p.parse_args()
    train(args.data, args.out, args.seed)
