"""Run the public-data study in the pinned Halo image using the team's existing Modal credit."""

import os
import subprocess
import sys
from pathlib import Path

from decision_bench.pilot import MOUNT, app, image, volume

prepared = Path(os.environ.get("HALO_HIRING_DATA", str(Path.home() / ".cache/halo-decisions/hiring-v1")))
hiring_image = image.add_local_dir(prepared, "/halo-data/hiring", ignore=["**/.*"])


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=2100, volumes={MOUNT: volume}, retries=0)
def fit(seed: int, curriculum: str = "sharc"):
    data = Path("/halo-data/hiring")
    if curriculum not in {"sharc", "mixed"}:
        raise ValueError("Unknown curriculum")
    output = Path(MOUNT) / "experiments" / f"hiring-{curriculum}-v1-{seed}"
    training_data = data if curriculum == "sharc" else data / "mixed"
    try:
        subprocess.run(
            [
                sys.executable,
                "/halo-entry/decision_bench/hiring/study.py",
                "train",
                str(output),
                str(training_data),
                str(seed),
                str(data / "sharc-dev.jsonl"),
                str(data / "sharc-test.jsonl"),
                "/halo-data/wanli90.jsonl",
            ],
            check=True,
        )
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1100, volumes={MOUNT: volume}, retries=0)
def transfer(seed: int, curriculum: str = "sharc", baseline: bool = False):
    from huggingface_hub import snapshot_download  # noqa: PLC0415 -- loaded only inside the GPU image

    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415 -- loaded only inside the GPU image

    base = snapshot_download(MODEL, revision=REVISION, cache_dir=MOUNT + "/hub", local_files_only=True)
    study = Path(MOUNT) / "experiments" / f"hiring-{curriculum}-v1-{seed}"
    label = "base" if baseline else "trained"
    adapter = [] if baseline else ["--adapter", str(study / "adapter")]
    if not baseline and not (study / "adapter" / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("The specified adapter is not ready")
    out = study / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    root = "/halo-entry/decision_bench/hiring/"
    subprocess.run(
        [
            sys.executable,
            root + "study.py",
            "score",
            base,
            str(out / (label + "-fixture.jsonl")),
            "/halo-data/hiring/jev-fixture.jsonl",
            *adapter,
        ],
        check=True,
    )
    volume.commit()
    subprocess.run([sys.executable, root + "play.py", "praxy", str(out), "--checkpoint", base, *adapter], check=True)
    volume.commit()
