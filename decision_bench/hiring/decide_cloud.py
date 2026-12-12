"""Run the registered Muse Decide development fits and held-out comparisons in Halo."""

import hashlib
import subprocess
import sys
from pathlib import Path

from decision_bench.hiring.remote import MOUNT, app, hiring_image, volume

SEEDS = (1701, 1702, 1703)
ROOT = Path(MOUNT) / "experiments"
DATA = Path("/halo-data/hiring")
SCRIPTS = Path("/halo-entry/decision_bench/hiring")
INPUTS = {
    "decide-v1/sft.jsonl": "e97e104c7f0020cfdaf98f29c9c12f1d05e58ea2b32d93d47391959da2dcc0f7",
    "decide-v1/decide-dev.jsonl": "e2203177979444a61973b949fadd9431d43f1c41e31057fb955c33dab867ee8b",
    "sharc-dev.jsonl": "6e21f513da3d4ad1759f22d64b8592d867eabf2588b02aca1032b8a1ec3e85dc",
}


def _checkpoint(native=False):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.cache_model import METAENCODER, METAENCODER_REVISION, MODEL, REVISION  # noqa: PLC0415

    model, revision = (METAENCODER, METAENCODER_REVISION) if native else (MODEL, REVISION)
    return snapshot_download(model, revision=revision, cache_dir=MOUNT + "/hub", local_files_only=True)


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1500, volumes={MOUNT: volume}, retries=0)
def fit_decide(seed: int = 1701):
    if seed not in SEEDS:
        raise ValueError("Unexpected training seed")
    for path, fingerprint in INPUTS.items():
        if hashlib.sha256((DATA / path).read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f"Unexpected input for {path}")
    out = ROOT / f"hiring-decide-v1-{seed}"
    original = ROOT / f"hiring-scale-v1-{seed}" / "adapter"
    suites = [DATA / "decide-v1/decide-dev.jsonl", DATA / "sharc-dev.jsonl"]
    study = [sys.executable, SCRIPTS / "study.py"]
    try:
        subprocess.run([*study, "train", out, DATA / "decide-v1", str(seed), *suites], check=True)
        volume.commit()
        subprocess.run(
            [*study, "score", _checkpoint(), out / "original.jsonl", *suites, "--adapter", original], check=True
        )
    finally:
        volume.commit()


EVALUATIONS = {
    "decide-test": "967efdcf0fe30164d2aee1e1b6c4c001ed9129dbcfeab725fb0cb7c65df11826",
    "decide-external": "d97f98db22e2962c414e08bbb1368194fee5bbe7eb77cb1b400e8dd53ccb8c38",
}


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1500, volumes={MOUNT: volume}, retries=0)
def transfer_decide(model: str):
    """Collect one raw decision per case, in the menu order frozen for its group."""
    if model not in {"base", "scale", "native", "decide", "decide-1702", "decide-1703"}:
        raise ValueError("Unknown transfer comparator")
    data = DATA / "decide-v1"
    files = []
    for suite, expected in EVALUATIONS.items():
        source = data / (suite + ".jsonl")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected {suite} hash")
        files.append(source)
    out = ROOT / "decide-transfer-v1" / model
    out.mkdir(parents=True, exist_ok=True)
    if model == "native":
        sys.path.insert(0, str(SCRIPTS))
        from native import evaluate  # noqa: PLC0415

        for suite in EVALUATIONS:
            evaluate(Path(_checkpoint(native=True)), data, out, suite_only=suite)
            volume.commit()
        return
    options = []
    if model != "base":
        family, _, seed = model.partition("-")
        adapter = ROOT / f"hiring-{family}-v1-{seed or '1701'}" / "adapter"
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(adapter)
        options = ["--adapter", str(adapter)]
    if model == "decide":
        files.extend(DATA / f"{name}.jsonl" for name in ("sharc-test", "confirm", "reviewed", "worksite"))
        files.append(DATA.parent / "wanli90.jsonl")
    subprocess.run(
        [sys.executable, SCRIPTS / "study.py", "score", _checkpoint(), out / "combined.jsonl", *files, *options],
        check=True,
    )
    volume.commit()
