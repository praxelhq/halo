"""Score every fixed choice menu with one forward pass per ordering."""

import argparse
import json
import time

from cases import items, ordered
from decide import GlimmerChoices


def evaluate(checkpoint, template_path, adapter, destination):
    model = GlimmerChoices(checkpoint, adapter, template_path)
    sample = next(items("train"))
    model.decide(sample["state"], sample["question"], sample["criteria"])
    with open(destination, "w", buffering=1) as f:
        for row in [*items("test"), *items("transfer")]:
            for rotation in range(1 if row["domain"] == "WANLI" else 3):
                keys = ordered(row, rotation)
                t = time.monotonic()
                prediction = model.decide(row["state"], row["question"], {key: row["criteria"][key] for key in keys})
                result = {
                    "id": row["id"],
                    "group": row["group"],
                    "rotation": rotation,
                    "order": keys,
                    **prediction,
                    "model": "trained-glimmer" if adapter else "base-glimmer",
                    "seconds": round(time.monotonic() - t, 5),
                }
                f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("template")
    p.add_argument("destination")
    p.add_argument("--adapter")
    a = p.parse_args()
    evaluate(a.checkpoint, a.template, a.adapter, a.destination)
