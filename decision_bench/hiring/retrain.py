"""Recreate a measured supervised adapter from the checksum-pinned training dataset."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

DATA = "praxelhq/halo-hiring-evidence-data"
REV = "d1a8d7a55423980c765133fb82006a71c62e8b89"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curriculum", choices=["sharc", "mixed", "scale"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    output = args.output.resolve()
    data = output / "data"
    train = "sft.jsonl" if args.curriculum == "sharc" else args.curriculum + "/sft.jsonl"

    def fetch(file):
        return Path(hf_hub_download(DATA, file, revision=REV, repo_type="dataset", local_dir=data))

    checks = json.loads(fetch("checksums.json").read_text())
    for file in [train, "sharc-dev.jsonl", "sharc-test.jsonl"]:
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
            str(data / "sharc-dev.jsonl"),
            str(data / "sharc-test.jsonl"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
