"""Render a static replay from measured model choices and their source-linked evidence."""

import argparse
import json
from pathlib import Path

from data import read_rows
from episodes import cases, praxy_records

NAMES = {
    "base": "Base Muse Glimmer",
    "trained": "Trained Muse Glimmer",
    "typesafe_jev-1.14": "TypeSafe Jev",
    "google_gemini-decision-1": "Gemini Decision",
    "openai_gpt-6-luna-decisions": "OpenAI Decisions",
    "perplexity_pplx-decider-v1.3_free": "Perplexity Decider",
}


def build(runs, summary, curriculum, dest):
    stats = json.loads(summary.read_text())
    choice = curriculum + "-1701"
    paths = {
        "base": runs / "sharc-1701/transfer/base.jsonl",
        "trained": runs / choice / "transfer/trained.jsonl",
        **{p.stem: p for p in (runs / "praxy-hosted").glob("*.jsonl")},
    }
    data = {name: {r["id"]: r for r in read_rows(path)} for name, path in paths.items()}
    states = []
    for case in cases("praxy"):
        _, rule, applicant = case["state"].split("\n")
        details = {}
        for name, recorded in data.items():
            r = recorded[case["id"]]
            trace = [
                {"action": case["criteria"][x["choice"]], "observation": case["responses"].get(x["choice"])}
                for x in r["turns"]
            ]
            outcome = (
                "Supported final answer"
                if r["supported_answer"]
                else "Correct answer with missing evidence"
                if r["answer_correct"]
                else "Incorrect final answer"
                if r["turns"][-1]["choice"] in {"yes", "no"}
                else "No final answer within three actions"
            )
            details[name] = {"turns": trace, "outcome": outcome}
        states.append(
            {
                "group": case["group"],
                "mode": case["mode"],
                "source": case["source"],
                "rule": rule,
                "applicant": applicant,
                "models": details,
            }
        )
    comparison = []
    for name, display in NAMES.items():
        if name in ("base", "trained"):
            prefix = "sharc-1701" if name == "base" else choice
            rule_score = stats["sft"][prefix][name]["sharc-test"]["correct"]
            screen_score = stats["fixture"][prefix + "/" + name + "-fixture"]["jev-fixture"]["correct"]
            episode = stats["praxy"][prefix + "/" + name]
        else:
            rule_score = stats["hosted"][name]["sharc-test"]["correct"]
            screen_score = stats["hosted"][name]["jev-fixture"]["correct"]
            episode = stats["praxy"][name]
        comparison.append([display, rule_score, screen_score, episode["first_correct"], episode["supported_answer"]])
    b, t = comparison[:2]
    note = {
        "result-note": "Counts of correct decisions. All models receive the same case and action menu."
        " The displayed Meta adapter uses seed 1701.",
        "tradeoff": f"The adapter answered {t[1]}/160 rule questions correctly. Its supported answers on "
        f"the Praxy episodes were {t[4]}/36, compared with {b[4]}/36 for the base model.",
        "method-note": f"The {curriculum} curriculum uses Halo supervised post-training with rank-16 LoRA. "
        "We compare a frozen base checkpoint with three separately trained adapters and select the "
        "curriculum using development accuracy.",
        "platforms": "Modal ran training and evaluation on a B200 per job. OpenRouter served four hosted decision "
        "models on the same prompts. Hugging Face hosts the adapter, dataset and evaluator. "
        "The interactive replay uses the recorded choices and runs without an inference service.",
    }
    obj = {
        "jobs": [{"group": r["vacancy"], "role": r["role"]} for r in praxy_records()],
        "models": NAMES,
        "cases": states,
        "results": comparison,
        "notes": note,
    }
    dest.write_text("const study = " + json.dumps(obj, ensure_ascii=False) + ";\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("curriculum")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.runs, a.summary, a.curriculum, a.output)
