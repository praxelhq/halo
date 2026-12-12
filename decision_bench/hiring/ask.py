"""Score named text choice questions against shared evidence with a pinned Muse adapter."""

import argparse
import json
import sys
from pathlib import Path

from decision_policy import BENEFIT_MULTIPLIER, MENU, employer_scores

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = "meta-models/Muse-Glimmer-30B"
BASE_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER = "praxelhq/halo-muse-hiring-decisions"
ADAPTER_REV = "c249f0cc34a83ce2a7130149a2dfadb3ae357dbe"
BENEFIT_REV = "0d60a2f5ba3f9ceb4c916fbd54aa46c35a93553e"
DECIDE_REV = "aba4d35f9200d39b209b5cd221d2915298acd14f"
PROFILES = {
    "primary": (ADAPTER_REV, ""),
    "posting-clarification": (BENEFIT_REV, "variants/benefit-1701/"),
    "decide": (DECIDE_REV, "variants/decide-1701/"),
}


def questions(request, profile="primary"):
    if profile not in PROFILES:
        raise ValueError("Unknown decision profile")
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
        if profile == "posting-clarification" and menu != MENU:
            raise ValueError(f"{name} requires the four published job-term actions and descriptions.")
    return items


def decide(model, request, profile="primary"):
    answers = {}
    for name, item in questions(request, profile).items():
        result = model.decide(request["state"], item["instructions"], item["criteria"])
        answers[name] = {"choice": result["choice"], "probabilities": result["probs"]}
        if profile == "posting-clarification":
            scores = employer_scores(result["probs"], BENEFIT_MULTIPLIER)
            total = sum(scores.values())
            answers[name] = {
                "choice": max(scores, key=scores.get),
                "probabilities": {k: value / total for k, value in scores.items()},
                "raw_choice": result["choice"],
                "raw_probabilities": result["probs"],
            }
    return {"answers": answers}


def load_model(profile, checkpoint=None, adapter=None):
    if profile not in PROFILES:
        raise ValueError("Unknown decision profile")

    from decide import GlimmerChoices  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    checkpoint = checkpoint or snapshot_download(BASE, revision=BASE_REV)
    if adapter is None:
        revision, subdir = PROFILES[profile]
        files = [subdir + name for name in ("adapter_config.json", "adapter_model.safetensors")]
        adapter = Path(snapshot_download(ADAPTER, revision=revision, allow_patterns=files)) / subdir
    return GlimmerChoices(checkpoint, adapter)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Local pinned Muse checkpoint")
    parser.add_argument("--adapter", type=Path, help="Local selected hiring adapter")
    parser.add_argument("--profile", choices=PROFILES, default="primary")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    questions(request, args.profile)
    model = load_model(args.profile, args.checkpoint, args.adapter)
    print(json.dumps(decide(model, request, args.profile)))  # noqa: T201
