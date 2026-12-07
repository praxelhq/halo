"""Score the base and a named adapter on a pinned, public decision dataset."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DATA = "praxelhq/halo-hiring-evidence-data"
DATA_REV = "60e429625caafa5e39f05514ec2a6e9d90ad1e17"
ADAPTER = "praxelhq/halo-muse-hiring-decisions"


def main():
    from cases import ordered  # noqa: PLC0415 -- modules shipped alongside the zip entry point
    from decide import GlimmerChoices  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local copy of the pinned base model")
    parser.add_argument("--adapter", help="Local PEFT directory")
    parser.add_argument("--adapter-revision", help="Exact revision on the Hugging Face model repo")
    parser.add_argument("--mode", choices=["base", "trained", "both"], default="both")
    parser.add_argument(
        "--submission", type=Path, help="Evaluate the checkpoint declared in a Halo submission manifest"
    )
    parser.add_argument("--dataset", choices=["sharc-test", "sharc-dev", "confirm"], default="sharc-test")
    parser.add_argument("--data-dir", type=Path, help="Previously verified local copy of the dataset")
    parser.add_argument("--output", type=Path, help="Directory for per-item predictions")
    args = parser.parse_args()
    if args.submission:
        import yaml  # noqa: PLC0415 -- provided by Halo

        manifest = yaml.safe_load(args.submission.read_text())
        if manifest["finetune"]["checkpoint"]:
            if manifest["finetune"]["checkpoint"].rstrip("/").split("huggingface.co/")[-1] != ADAPTER:
                raise ValueError("Unexpected adapter in the submission")
            args.mode = "trained"
            args.adapter_revision = manifest["extra"]["adapter_revision"]
        else:
            args.mode = "base"
    if args.mode != "base" and not (args.adapter or args.adapter_revision):
        parser.error("Supply --adapter or a pinned --adapter-revision")
    name = args.dataset + ".jsonl"

    def data_file(filename):
        if args.data_dir is not None:
            return args.data_dir / filename
        return Path(hf_hub_download(DATA, filename, repo_type="dataset", revision=DATA_REV))

    checks = json.loads(data_file("checksums.json").read_text())
    raw = data_file(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checks[name]:
        raise ValueError("Evaluation file checksum mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Evaluation IDs must be unique")
    offline = os.getenv("HF_HUB_OFFLINE") == "1"
    base = args.checkpoint or snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=os.getenv("HF_HUB_CACHE"),
        local_files_only=offline,
        allow_patterns=None if offline else ["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"],
    )
    with tempfile.TemporaryDirectory() as temporary:
        template = Path(temporary) / "glimmer.jinja"
        if zipfile.is_zipfile(sys.argv[0]):
            with zipfile.ZipFile(sys.argv[0]) as package:
                template.write_bytes(package.read("glimmer.jinja"))
        else:
            template = (
                Path(__file__).resolve().parents[2]
                / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
            )
        chooser = GlimmerChoices(base, template=template)
        report = {}
        for label in ["base", "trained"] if args.mode == "both" else [args.mode]:
            if label == "trained":
                location = args.adapter or snapshot_download(
                    ADAPTER,
                    revision=args.adapter_revision,
                    local_files_only=offline,
                    allow_patterns=None if offline else ["adapter_model.safetensors", "adapter_config.json"],
                )
                chooser.model = PeftModel.from_pretrained(chooser.model, location).eval()
            records = []
            for r in rows:
                keys = ordered(r, 0)
                pred = chooser.decide(r["state"], r["question"], {k: r["criteria"][k] for k in keys})
                records.append({"id": r["id"], "group": r["group"], "choice": pred["choice"], "probs": pred["probs"]})
            report[label] = {
                "correct": sum(v["choice"] == r["gold"] for v, r in zip(records, rows, strict=True)),
                "n": len(rows),
            }
            if args.output:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / (label + ".jsonl")).write_text("".join(json.dumps(v) + "\n" for v in records))
        print(json.dumps({"dataset": args.dataset, "dataset_sha256": checks[name], "results": report}))  # noqa: T201


if __name__ == "__main__":
    main()
