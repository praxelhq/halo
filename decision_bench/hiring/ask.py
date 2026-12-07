"""Score named text choice questions against a shared state with the selected hiring adapter."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = "meta-models/Muse-Glimmer-30B"
BASE_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER = "praxelhq/halo-muse-hiring-decisions"
ADAPTER_REV = "c249f0cc34a83ce2a7130149a2dfadb3ae357dbe"


def questions(request):
    if not isinstance(request, dict) or not isinstance(request.get("state"), str) or not request["state"].strip():
        raise ValueError("Supply a nonempty text state.")
    items = request.get("questions")
    if not isinstance(items, dict) or not items:
        raise ValueError("Supply at least one named choice question.")
    for name, item in items.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(item, dict) or item.get("type") != "choice":
            raise ValueError("Each question needs a name and type 'choice'.")
        menu = item.get("criteria")
        if not isinstance(menu, dict) or not 2 <= len(menu) <= 26:
            raise ValueError(f"{name} needs between two and 26 choices.")
        if any(not isinstance(x, str) or not x.strip() for x in [item.get("instructions"), *menu, *menu.values()]):
            raise ValueError(f"{name} needs nonempty instructions, choice keys and descriptions.")
    return items


def decide(model, request):
    answers = {}
    for name, item in questions(request).items():
        result = model.decide(request["state"], item["instructions"], item["criteria"])
        answers[name] = {"choice": result["choice"], "probabilities": result["probs"]}
    return {"answers": answers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Local pinned Muse checkpoint")
    parser.add_argument("--adapter", type=Path, help="Local selected hiring adapter")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    questions(request)
    from decide import GlimmerChoices  # noqa: E402, PLC0415
    from huggingface_hub import snapshot_download  # noqa: E402, PLC0415

    checkpoint = args.checkpoint or snapshot_download(BASE, revision=BASE_REV)
    adapter = args.adapter or snapshot_download(ADAPTER, revision=ADAPTER_REV)
    model = GlimmerChoices(checkpoint, adapter)
    print(json.dumps(decide(model, request)))  # noqa: T201
