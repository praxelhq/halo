"""Rebuild and train a registered Muse Decide adapter in the Halo Blackwell image."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from decide_train import build

DATASET = "praxelhq/halo-hiring-evidence-data"
REVISION = "b5585ec402f167c942d1148696d46380261aac12"
SEEDS = (1701, 1702, 1703)
INPUTS = {
    "decide-v1/sft.jsonl": "e97e104c7f0020cfdaf98f29c9c12f1d05e58ea2b32d93d47391959da2dcc0f7",
    "decide-v1/decide-dev.jsonl": "e2203177979444a61973b949fadd9431d43f1c41e31057fb955c33dab867ee8b",
    "sharc-dev.jsonl": "6e21f513da3d4ad1759f22d64b8592d867eabf2588b02aca1032b8a1ec3e85dc",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=1701)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if (output / "adapter").exists() or (output / "fit").exists():
        raise ValueError("A previous fit exists. Use a fresh output directory to train from scratch.")

    from huggingface_hub import hf_hub_download  # noqa: PLC0415 -- Hub is available in the training image

    data = output / "data"
    training = data / "decide-v1"
    for name in ("scale/training-items.jsonl", "sharc-dev.jsonl"):
        source = hf_hub_download(DATASET, name, repo_type="dataset", revision=REVISION)
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, data / name)
    # build checks the original scale input before selecting any training rows.
    build(data / "scale/training-items.jsonl", training)
    for name, expected in INPUTS.items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum failed for {name}")
    study = Path(__file__).resolve().with_name("study.py")
    subprocess.run(
        [
            sys.executable,
            study,
            "train",
            output,
            training,
            str(args.seed),
            training / "decide-dev.jsonl",
            data / "sharc-dev.jsonl",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
