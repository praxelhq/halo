"""Recreate a measured supervised adapter from the checksum-pinned training dataset."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

DATA = "praxelhq/halo-hiring-evidence-data"
REV = "d1a8d7a55423980c765133fb82006a71c62e8b89"
BENEFIT_REV = "edb69ea8b88cb57fb310a65f5264e9b751e87fc2"
BENEFIT_CHECKSUMS = {
    "benefit/sft.jsonl": "f4d2b0b6488e7f17ea69efeecf637183815698b3072192c8f6f5c2f72001981b",
    "benefit-control/sft.jsonl": "bd7b8dce3e2ed044dc3dbff7b803450ef85507bc41e2ab58957d7de32aefb70e",
    "benefit/benefit-dev.jsonl": "8c130ddaa6cb9c084aaad84f2e7775ebf8f8a91f50ccc7381f8ccb0f6843fabc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curriculum", choices=["sharc", "mixed", "scale", "benefit", "benefit-control"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    output = args.output.resolve()
    data = output / "data"
    train = "sft.jsonl" if args.curriculum == "sharc" else args.curriculum + "/sft.jsonl"
    benefit = args.curriculum in {"benefit", "benefit-control"}
    revision = BENEFIT_REV if benefit else REV
    evaluation = ["benefit/benefit-dev.jsonl", "sharc-dev.jsonl"] if benefit else ["sharc-dev.jsonl", "sharc-test.jsonl"]

    def fetch(file):
        cached = hf_hub_download(DATA, file, revision=revision, repo_type="dataset")
        destination = data / file
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, destination)
        return destination

    checks = json.loads(fetch("checksums.json").read_text())
    if benefit:
        checks.update(BENEFIT_CHECKSUMS)
    for file in [train, *evaluation]:
        if hashlib.sha256(fetch(file).read_bytes()).hexdigest() != checks[file]:
            raise ValueError(f"Checksum failed for {file}")
    script = Path(__file__).with_name("study.py")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "train",
            str(output),
            str((data / train).parent),
            str(args.seed),
            *(str(data / file) for file in evaluation),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
