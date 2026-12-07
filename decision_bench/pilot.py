"""Run a pinned baseline, a single Halo SFT job, and a paired evaluation on one GPU."""

from pathlib import Path

import modal

from decision_bench.transfer import cached_sample

ROOT = Path(__file__).resolve().parents[1]
MOUNT = "/mnt/decision"
app = modal.App("halo-glimmer-pilot")
volume = modal.Volume.from_name("halo-glimmer-decision-dec2026")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/halo-entry:/workspace",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": MOUNT,
            "HF_HUB_CACHE": MOUNT + "/hub",
            "WANDB_MODE": "disabled",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
            "HALO_WANLI_FILE": "/halo-data/wanli90.jsonl",
        }
    )
)
for directory in ["halo", "scripts", "jinja-templates", "decision_bench"]:
    image = image.add_local_dir(ROOT / directory, "/halo-entry/" + directory, ignore=["**/__pycache__/**", "**/*.pyc"])
recipe = "examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml"
image = image.add_local_file(ROOT / recipe, "/halo-entry/" + recipe)
image = image.add_local_file(cached_sample(), "/halo-data/wanli90.jsonl")


@app.function(image=image, gpu="B200", cpu=6, memory=32768, timeout=1400, volumes={MOUNT: volume}, retries=0)
def run(pilot_name, seed):
    from decision_bench.reproduce import reproduce  # noqa: PLC0415 -- mounted in the Halo image

    return reproduce(Path(MOUNT) / "experiments" / pilot_name, seed, volume.commit)


@app.local_entrypoint()
def main(pilot_name: str = "pilot-v1", seed: int = 604):
    print(run.remote(pilot_name, seed))  # noqa: T201
