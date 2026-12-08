"""Render a static replay from measured model choices and their source-linked evidence."""

import argparse
import json
from pathlib import Path

from data import read_rows
from decision_policy import action
from episodes import cases, praxy_records
from worksite import cases as worksite_cases
from worksite import text_rule

NAMES = {
    "base": "Base Muse Glimmer",
    "trained": "Trained Muse Glimmer",
    "typesafe_jev-1.14": "TypeSafe Jev",
    "google_gemini-decision-1": "Gemini Decision",
    "openai_gpt-6-luna-decisions": "OpenAI Decisions",
    "perplexity_pplx-decider-v1.3_free": "Perplexity Decider",
}


def workplace_replay(root):
    examples = {
        "worksite-a2371f65-5777-47b7-9f4e-bcb260ce70a4": "Vanta · Solutions Engineer",
        "worksite-7e8b02ec-cf23-41de-87c7-3910459f34a2": "Vanta · Account Executive",
    }
    ledgers = {
        "Workplace Muse": (root / "worksite/workplace/worksite.jsonl", 1),
        "Base Muse, calibrated": (root / "worksite/base/worksite.jsonl", 8),
        "TypeSafe Jev": (root / "worksite-hosted/typesafe_jev-1.14.jsonl", 1),
    }
    choices = {
        label: {r["id"]: action(r, weight) for r in read_rows(path) if r.get("probs")}
        for label, (path, weight) in ledgers.items()
    }
    examples_by_id = {key: {"label": title} for key, title in examples.items()}
    for row in worksite_cases():
        if row["group"] in examples:
            decisions = {label: preds[row["id"]] for label, preds in choices.items()}
            decisions["Text rule"] = text_rule(row["state"])
            examples_by_id[row["group"]][row["view"]] = {
                "excerpt": row["state"],
                "expected": row["gold"],
                "decisions": decisions,
                "source": row["source"],
            }
    return list(examples_by_id.values())


def build(runs, summary, curriculum, dest, nyc_summary):
    stats = json.loads(summary.read_text())
    choice = curriculum + "-1701"
    result_dir = nyc_summary.parent.parent
    challenger = json.loads((result_dir / "benefit-study.json").read_text())["follow_up"]
    paths = {
        "base": runs / "sharc-1701/transfer/base.jsonl",
        "trained": runs / choice / "transfer/trained.jsonl",
        **{p.stem: p for p in (runs / "praxy-hosted").glob("*.jsonl")},
    }
    models = NAMES.copy()
    models["benefit"] = "Muse · partial evidence curriculum"
    paths["benefit"] = runs / "benefit-1701/transfer/trained.jsonl"
    for key, title in [("outcome", "Muse · outcome reward"), ("whitecircle", "Muse · outcome and policy reward")]:
        label = key + "-1701"
        if label in stats.get("reinforcement", {}) and label + "/trained" in stats["praxy"]:
            models[key] = title
            paths[key] = runs / label / "transfer/trained.jsonl"
    if all(k in stats.get("native", {}) for k in ["sharc-test", "confirm", "jev-fixture", "episodes"]):
        models["native"] = "MetaEncoder v1"
        paths["native"] = runs / "metaencoder/episodes.jsonl"
    data = {name: {r["id"]: r for r in read_rows(path)} for name, path in paths.items()}
    states = []
    for case in cases("praxy"):
        _, rule, applicant = case["state"].split("\n")
        details = {}
        for name, recorded in data.items():
            r = recorded[case["id"]]
            trace = [
                {"action": case["criteria"][x["choice"]], "observation": x.get("observation")} for x in r["turns"]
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
    for name, display in models.items():
        if name in ("base", "trained"):
            prefix = "sharc-1701" if name == "base" else choice
            rule_score = stats["sft"][prefix][name]["sharc-test"]["correct"]
            screen_score = stats["fixture"][prefix + "/" + name + "-fixture"]["jev-fixture"]["correct"]
            episode = stats["praxy"][prefix + "/" + name]
            conf = stats["confirmation"][choice + "/" + name]["confirm"]["correct"]
        elif name == "benefit":
            probe = challenger["fixed"]
            rule_score, conf, screen_score = (probe[key]["correct"] for key in ["sharc-test", "confirm", "fixture"])
            episode = challenger["praxy"]
        elif name in {"outcome", "whitecircle"}:
            key = name + "-1701"
            probe = stats["reinforcement"][key]
            rule_score, conf = (probe[k]["correct"] for k in ["sharc-test", "confirm"])
            screen_score = stats["fixture"][key + "/trained-fixture"]["jev-fixture"]["correct"]
            episode = stats["praxy"][key + "/trained"]
        elif name == "native":
            native = stats["native"]
            rule_score, screen_score, conf = (native[k]["correct"] for k in ["sharc-test", "jev-fixture", "confirm"])
            episode = native["episodes"]
        else:
            rule_score = stats["hosted"][name]["sharc-test"]["correct"]
            screen_score = stats["hosted"][name]["jev-fixture"]["correct"]
            episode = stats["praxy"][name]
            conf = stats["confirmation"][name]["confirm"]["correct"]
        comparison.append(
            [display, rule_score, conf, screen_score, episode["first_correct"], episode["supported_answer"]]
        )
    b, t = comparison[:2]
    usage = json.loads((result_dir / "openrouter-usage.json").read_text())
    reviewed = json.loads((result_dir / "reviewed/summary.json").read_text())
    selected = reviewed["scale"]["test"]
    calibrated = json.loads((result_dir / "reviewed/clarification.json").read_text())["benefit"]["test_calibrated"]
    federal = json.loads((result_dir / "federal/summary.json").read_text())
    order = json.loads((result_dir / "federal/menu-order.json").read_text())
    note = {
        "reviewed-note": f"The adapter answered {selected['correct']}/63 questions correctly, compared with "
        f"{reviewed['base']['test']['correct']} for base Muse, {reviewed['typesafe_jev-1.14']['test']['correct']} for "
        f"Jev and {reviewed['google_gemini-decision-1']['test']['correct']} for Gemini. On "
        f"{selected['unsupported_verdicts']} of the {selected['missing']} unspecified terms, the adapter gave an "
        "unsupported yes or no. In a follow-up on the same test, the challenger with a threshold fitted on separate "
        f"development postings scored {calibrated['correct']}/63 and made {calibrated['unsupported_yes_or_no']} "
        f"unsupported guesses. It asked {calibrated['unnecessary_employer_queries']} unnecessary employer questions. "
        "On a fresh test using federal job announcements, the same challenger both answered the visible term and "
        f"asked for the withheld term on {federal['benefit']['calibrated']['complete_pairs']}/48 postings. "
        f"Jev got both actions right on {federal['typesafe_jev-1.14']['calibrated']['complete_pairs']}/48. "
        f"Across four menu orders, the challenger got {order['benefit']['pairs_correct_in_every_order']}/48 pairs "
        f"right every time and Jev got {order['typesafe_jev-1.14']['pairs_correct_in_every_order']}/48. "
        f"A rule written for the three standardized fields got {federal['field-rule']['original']['complete_pairs']}/48 in the original test.",
        "result-note": "Counts of correct decisions. All models receive the same case and action menu."
        " The displayed Meta adapter uses seed 1701.",
        "tradeoff": f"The adapter answered {t[1]}/160 rule questions correctly. Its supported answers on "
        f"the Praxy episodes were {t[5]}/36, compared with {b[5]}/36 for the base model. "
        f"On 320 frozen questions about different rules it scored {t[2]}, compared with {b[2]} for base Muse.",
        "method-note": "We trained rank-16 adapters on one B200 at a time. The selected curriculum has 1,792 ShARC "
        "examples and 256 fictional hiring examples. Across seeds 1701, 1702 and 1703 it scored 52, 51 and 53 on "
        "64 development questions. We chose the curriculum on mean development accuracy and designated seed 1701 "
        "for release in advance. Across the three seeds, balanced test scores were 127, 133 and 126. "
        "On the 90-item WANLI inference check they were 64, 65 and 69, against 66 for base Muse.",
        "platforms": "Modal ran the nine initial supervised training jobs on one B200 each, then hosted the matched "
        "training controls, reward experiments and evaluation. White Circle scored 640 proposed actions across "
        "128 fictional states to supply policy rewards. OpenRouter served four hosted decision "
        f"APIs for {usage['calls']:,} calls costing ${float(usage['usd']):.6f} across the experiments. "
        "Hugging Face hosts the adapter, dataset and evaluator. "
        "The interactive replay uses the recorded choices and runs without an inference service.",
    }
    if "whitecircle" in models:
        control, policy = (
            stats["reinforcement"][arm + "-1701"]["confirm"]["correct"] for arm in ["outcome", "whitecircle"]
        )
        note["policy-note"] = (
            f"White Circle scored 640 actions across 128 fictional training states. Adding its policy rewards to "
            f"outcome rewards raised frozen-rule accuracy from {control}/320 to {policy}/320 in one seed. "
            "Both arms reached supported answers on 32 of the 36 Praxy cases. On the new NYC cases, the "
            "policy-trained model reached 304 supported answers and the outcome-only model reached 318."
        )
    nyc = json.loads(nyc_summary.read_text())
    nyc["benefit"] = challenger["nyc"]
    city_models = {**models, "request-if-missing": "Hand-written rule"}
    city_comparison = []
    for model, display in city_models.items():
        scored = nyc["scale" if model == "trained" else model]
        city_comparison.append(
            [
                display,
                scored["overall"]["first_correct"],
                scored["overall"]["supported_answer"],
                scored["partial-unresolved"]["supported_answer"],
            ]
        )
    obj = {
        "jobs": [{"group": r["vacancy"], "role": r["role"]} for r in praxy_records()],
        "models": models,
        "cases": states,
        "workplace": workplace_replay(result_dir),
        "results": comparison,
        "nyc": city_comparison,
        "notes": note,
    }
    dest.write_text("const study = " + json.dumps(obj, ensure_ascii=False) + ";\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("curriculum")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--nyc-summary", type=Path, default=Path(__file__).resolve().parents[1] / "results/hiring/nyc/summary.json"
    )
    a = p.parse_args()
    build(a.runs, a.summary, a.curriculum, a.output, a.nyc_summary)
