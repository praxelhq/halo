"""Score fictional action groups in the Halo image. Results contain no credentials."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def evaluate(environment, root, control, dest, pilot):
    root = root.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    setup = [
        sys.executable,
        str(root / "scripts/before_training/create_whitecircle_policies.py"),
        "--environment-id",
        environment,
        "--region",
        "us",
        "--policies",
        str(root / "decision_bench/hiring/policies.json"),
    ]
    config = dest / "scorer.yaml"
    if not config.exists():
        preview = subprocess.check_output([*setup, "--dry-run"], text=True)
        if "drop (detach from condition) (0)" not in preview or "replace (remove + recreate) (0)" not in preview:
            raise RuntimeError("Existing policy configuration requires review: " + preview)
        result = subprocess.check_output(setup, text=True)
        rewards = (
            yaml.safe_load("rewards:" + result.split("\nrewards:", 1)[-1])
            if "\nrewards:" in result
            else yaml.safe_load(result)
        )
        rewards["rewards"][0].update(on_error="invalid", region="us")
        config.write_text(yaml.safe_dump(rewards))
    groups = [json.loads(line) for line in control.read_text().splitlines()]
    groups = groups[:1] if pilot else groups[1:]
    for i in range(0, len(groups), 16):
        part = groups[i : i + 16]
        target = dest / ("pilot.jsonl" if pilot else f"batch-{i:03}.jsonl")
        if target.exists() and len(target.read_text().splitlines()) == len(part):
            continue
        src, partial = target.with_suffix(".input"), target.with_suffix(".partial")
        src.write_text("".join(json.dumps(row) + "\n" for row in part))
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts/before_training/score_offline_grpo.py"),
                str(config),
                "--input",
                str(src),
                "--output",
                str(partial),
            ],
            check=True,
        )
        scored = [json.loads(line) for line in partial.read_text().splitlines()]
        if len(scored) != len(part) or any(
            a["id"] != b["id"] or a["completions"] != b["completions"] or len(b["rewards"]) != len(a["completions"])
            for a, b in zip(part, scored, strict=True)
        ):
            raise ValueError(f"Incomplete scoring batch {i}. Inspect the service response before retrying.")
        partial.replace(target)
        print(f"Verified {target.name}: {len(scored)} groups.", flush=True)  # noqa: T201
    if not pilot:
        files = [dest / "pilot.jsonl", *sorted(dest.glob("batch-*.jsonl"))]
        (dest / "verdicts.jsonl").write_text("".join(f.read_text() for f in files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("environment")
    p.add_argument("root", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    evaluate(args.environment, args.root, args.control, args.dest, args.pilot)
