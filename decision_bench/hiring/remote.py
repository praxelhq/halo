"""Run the public-data study in the pinned Halo image using the team's existing Modal credit."""

import os
import subprocess
import sys
from pathlib import Path

from decision_bench.pilot import MOUNT, app, image, volume

prepared = Path(os.environ.get("HALO_HIRING_DATA", str(Path.home() / ".cache/halo-decisions/hiring-v1")))
hiring_image = image.add_local_dir(prepared, "/halo-data/hiring", ignore=["**/.*"])


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=2100, volumes={MOUNT: volume}, retries=0)
def workplace(seed: int = 1701, score_worksite: bool = False):
    if seed not in {1701, 1702, 1703}:
        raise ValueError("Use one of the registered workplace seeds")
    data = Path("/halo-data/hiring")
    out = Path(MOUNT) / f"experiments/hiring-workplace-v1-{seed}"
    suites = [data / "sharc-test.jsonl", data / "benefit/benefit-dev.jsonl"]
    if score_worksite:
        suites.append(data / "worksite.jsonl")
    try:
        subprocess.run(
            [
                sys.executable,
                "/halo-entry/decision_bench/hiring/study.py",
                "train",
                str(out),
                str(data / "workplace-v1"),
                str(seed),
                *map(str, suites),
            ],
            check=True,
        )
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=2100, volumes={MOUNT: volume}, retries=0)
def benefit(seed: int, control_order: bool = False):
    """Fit the paired-condition challenger, then score the seed-matched prior adapter on both development sets."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    if seed not in {1701, 1702, 1703}:
        raise ValueError("Expected a prespecified training seed")
    data = Path("/halo-data/hiring")
    root = Path(MOUNT) / "experiments"
    curriculum = "benefit-control" if control_order else "benefit"
    out = root / f"hiring-{curriculum}-v1-{seed}"
    script = "/halo-entry/decision_bench/hiring/study.py"
    suites = [str(data / "benefit/benefit-dev.jsonl"), str(data / "sharc-dev.jsonl")]
    try:
        subprocess.run(
            [sys.executable, script, "train", str(out), str(data / curriculum), str(seed), *suites], check=True
        )
        if control_order:
            return
        checkpoint = snapshot_download(MODEL, revision=REVISION, cache_dir=MOUNT + "/hub", local_files_only=True)
        previous = root / f"hiring-scale-v1-{seed}" / "adapter"
        subprocess.run(
            [
                sys.executable,
                script,
                "score",
                checkpoint,
                str(out / "previous.jsonl"),
                *suites,
                "--adapter",
                str(previous),
            ],
            check=True,
        )
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=2100, volumes={MOUNT: volume}, retries=0)
def fit(seed: int, curriculum: str = "sharc"):
    data = Path("/halo-data/hiring")
    if curriculum not in {"sharc", "mixed", "scale"}:
        raise ValueError("Unknown curriculum")
    output = Path(MOUNT) / "experiments" / f"hiring-{curriculum}-v1-{seed}"
    training_data = data if curriculum == "sharc" else data / curriculum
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


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1800, volumes={MOUNT: volume}, retries=0)
def reinforcement(seed: int = 1701, reward: str = "outcome"):
    if reward not in {"outcome", "whitecircle"}:
        raise ValueError("Unknown reward")
    study = Path(MOUNT) / "experiments" / f"hiring-{reward}-v1-{seed}"
    data = Path("/halo-data/hiring") / f"{reward}-groups.jsonl"
    try:
        subprocess.run(
            [
                sys.executable,
                "/halo-entry/decision_bench/hiring/offline.py",
                str(data),
                str(study),
                "--seed",
                str(seed),
            ],
            check=True,
        )
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1300, volumes={MOUNT: volume}, retries=0)
def release(seed: int, curriculum: str, dataset: str = "confirm", mode: str = "both"):
    import time  # noqa: PLC0415

    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    base = snapshot_download(MODEL, revision=REVISION, cache_dir=MOUNT + "/hub", local_files_only=True)
    study = Path(MOUNT) / "experiments" / f"hiring-{curriculum}-v1-{seed}"
    out = study / ("confirm" if dataset == "confirm" else "replay-" + dataset)
    start = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            "/halo-data/hiring/evaluate.pyz",
            "--data-dir",
            "/halo-data/hiring",
            "--checkpoint",
            base,
            "--adapter",
            str(study / "adapter"),
            "--mode",
            mode,
            "--dataset",
            dataset,
            "--output",
            str(out),
        ],
        cwd="/tmp",
        check=True,
    )
    (out / "elapsed-seconds.txt").write_text(str(round(time.monotonic() - start, 2)))
    volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1700, volumes={MOUNT: volume}, retries=0)
def native():
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.cache_model import METAENCODER, METAENCODER_REVISION  # noqa: PLC0415

    base = snapshot_download(
        METAENCODER, revision=METAENCODER_REVISION, cache_dir=MOUNT + "/hub", local_files_only=True
    )
    try:
        subprocess.run(
            [
                sys.executable,
                "/halo-entry/decision_bench/hiring/native.py",
                base,
                "/halo-data/hiring",
                MOUNT + "/experiments/hiring-metaencoder",
            ],
            check=True,
        )
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=900, volumes={MOUNT: volume}, retries=0)
def generalization(curriculum: str, seed: int = 1701):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    base = snapshot_download(MODEL, revision=REVISION, cache_dir=MOUNT + "/hub", local_files_only=True)
    study = Path(MOUNT) / "experiments" / f"hiring-{curriculum}-v1-{seed}"
    subprocess.run(
        [
            sys.executable,
            "/halo-entry/decision_bench/hiring/study.py",
            "score",
            base,
            str(study / "probe.jsonl"),
            "/halo-data/hiring/sharc-test.jsonl",
            "/halo-data/hiring/confirm.jsonl",
            "/halo-data/wanli90.jsonl",
            "--adapter",
            str(study / "adapter"),
        ],
        check=True,
    )
    volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=2700, volumes={MOUNT: volume}, retries=0)
def manifest_points(seed: int):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    if seed not in {1701, 1702, 1703}:
        raise ValueError("Expected a reported seed")
    root = Path(MOUNT) / "experiments"
    out = root / f"hiring-scale-v1-{seed}" / "point-replays"
    out.mkdir(parents=True, exist_ok=True)
    base = snapshot_download(MODEL, revision=REVISION, cache_dir=MOUNT + "/hub", local_files_only=True)
    for label in ["base", "trained"]:
        argv = [
            sys.executable,
            "/halo-entry/decision_bench/hiring/replay_points.py",
            base,
            "/halo-data/hiring",
            str(out / (label + ".json")),
        ]
        if seed == 1701:
            argv.append("--selected")
        if label == "trained":
            argv += ["--adapter", str(out.parent / "adapter")]
        subprocess.run(argv, check=True)
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1200, volumes={MOUNT: volume}, retries=0)
def reviewed(model: str, named: bool = False, suite: str = "reviewed", rotate: bool = False):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.cache_model import METAENCODER, METAENCODER_REVISION  # noqa: PLC0415
    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    if model not in {"base", "scale", "benefit", "native", "outcome", "whitecircle", "workplace"}:
        raise ValueError("Unknown study model")
    if suite not in {"reviewed", "federal", "worksite"}:
        raise ValueError("Unknown job posting suite")
    if named and model != "native":
        raise ValueError("Named API keys apply to the native decision endpoint")
    source, revision = (METAENCODER, METAENCODER_REVISION) if model == "native" else (MODEL, REVISION)
    ckpt = snapshot_download(source, revision=revision, cache_dir=MOUNT + "/hub", local_files_only=True)
    experiments = Path(MOUNT) / "experiments"
    dest = experiments / (f"hiring-{suite}-named-v1" if named else f"hiring-{suite}-v1") / model
    dest.mkdir(parents=True, exist_ok=True)
    root = "/halo-entry/decision_bench/hiring/"
    if model == "native":
        argv = [root + "native.py", ckpt, "/halo-data/hiring", str(dest), "--suite-only", suite]
        if named:
            argv.append("--named")
        if rotate:
            argv.append("--rotate")
    else:
        cases = f"/halo-data/hiring/{suite}.jsonl"
        if rotate:
            argv = [root + "order.py", str(dest / "rotations"), cases, "--checkpoint", ckpt]
        else:
            argv = [root + "study.py", "score", ckpt, str(dest / f"{suite}.jsonl"), cases]
        if model != "base":
            argv += ["--adapter", str(experiments / f"hiring-{model}-v1-1701" / "adapter")]
    try:
        subprocess.run([sys.executable, *argv], check=True)
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1600, volumes={MOUNT: volume}, retries=0)
def city(model: str):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.cache_model import METAENCODER, METAENCODER_REVISION  # noqa: PLC0415
    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    if model not in {"base", "scale", "benefit", "outcome", "whitecircle", "native"}:
        raise ValueError("Unknown designated checkpoint")
    source, revision = (METAENCODER, METAENCODER_REVISION) if model == "native" else (MODEL, REVISION)
    ckpt = snapshot_download(source, revision=revision, cache_dir=MOUNT + "/hub", local_files_only=True)
    output = Path(MOUNT) / "experiments" / "hiring-nyc-v1" / model
    root = "/halo-entry/decision_bench/hiring/"
    if model == "native":
        argv = [root + "native.py", ckpt, "/halo-data/hiring", str(output), "--episodes-only", "nyc"]
    else:
        argv = [root + "play.py", "nyc", str(output), "--checkpoint", ckpt]
        if model != "base":
            argv += ["--adapter", str(Path(MOUNT) / "experiments" / f"hiring-{model}-v1-1701" / "adapter")]
    try:
        subprocess.run([sys.executable, *argv], check=True)
    finally:
        volume.commit()


@app.function(image=hiring_image, gpu="B200", cpu=6, memory=32768, timeout=1300, volumes={MOUNT: volume}, retries=0)
def order(baseline: bool = False):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from decision_bench.reproduce import MODEL, REVISION  # noqa: PLC0415

    ckpt = snapshot_download(MODEL, revision=REVISION, cache_dir=MOUNT + "/hub", local_files_only=True)
    study = Path(MOUNT) / "experiments/hiring-scale-v1-1701"
    argv = [
        sys.executable,
        "/halo-entry/decision_bench/hiring/order.py",
        str(study / "rotations"),
        "/halo-data/hiring/sharc-test.jsonl",
        "/halo-data/hiring/confirm.jsonl",
        "--checkpoint",
        ckpt,
    ]
    if not baseline:
        argv += ["--adapter", str(study / "adapter")]
    try:
        subprocess.run(argv, check=True)
    finally:
        volume.commit()
