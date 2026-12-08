"""Build and execute source-grounded hiring cases and export a blind review sheet."""

import argparse
import csv
import json
import random
from pathlib import Path

from data import digest
from nyc import cases as nyc_cases

HERE = Path(__file__).resolve().parent
SOURCES = {
    "25": "https://www.upsc.gov.in/uploads/2026/05/AdvtNo-12-2025-Engl-220825.pdf",
    "26": "https://www.upsc.gov.in/uploads/2026/07/AdvtNo-06-2026-Engl-120626-1.pdf",
}
TERMINAL = {"yes", "no"}
MODES = ["answer", "document", "applicant"]


def notice_records():
    with (HERE / "notices.tsv").open() as f:
        for record in csv.DictReader(f, delimiter="\t"):
            record["source"] = SOURCES[record["vacancy"][:2]] + "#page=" + record["page"]
            yield record


def praxy_records():
    with (HERE / "praxy_facts.tsv").open() as f:
        for fact in csv.DictReader(f, delimiter="\t"):
            years, topic = int(fact["min_years"]), fact["scope"]
            yield {
                "vacancy": digest(fact["source"])[:10],
                "role": fact["role"] + " at " + fact["employer"],
                "source": fact["source"],
                "focus": "minimum duration of " + topic,
                "rule": f"The published minimum for {topic} is {years} years.",
                "positive": f"I have completed {years * 12} months in {topic}, plus two years in a different field.",
                "negative": f"I have completed {years * 12 - 6} months in {topic}, plus two years in a different field.",
                "followup": f"How much time did you spend specifically on {topic}?",
            }


def cases(source="notices"):
    if source == "nyc":
        yield from nyc_cases()
        return
    groups = {"notices": notice_records, "praxy": praxy_records}
    for i, n in enumerate(groups[source]()):
        for j, mode in enumerate(MODES):
            identifier = digest(n["vacancy"] + "/" + mode)[:16]
            supported = (i + j) % 2 == 0
            applicant = n["positive"] if supported else n["negative"]
            citation = n["source"]
            source_actions = ["open_1", "open_2"]
            question_actions = ["ask_1", "ask_2"]
            rng = random.Random(identifier)
            rng.shuffle(source_actions)
            rng.shuffle(question_actions)
            document, distractor_doc = source_actions
            clarify, distractor_ask = question_actions
            menu = {
                "yes": "Answer yes on the stated criterion.",
                "no": "Answer no on the stated criterion.",
                document: f"Read the qualifications section for vacancy {n['vacancy']}.",
                distractor_doc: "Read the general guide to the application portal.",
                clarify: n["followup"],
                distractor_ask: "What is your earliest available interview date?",
            }
            known_rule = (
                n["rule"] if mode != "document" else "The vacancy index gives the title and links its detailed terms."
            )
            known_person = (
                applicant if mode != "applicant" else "I am interested in this vacancy and can interview next week."
            )
            state = (
                f"Vacancy {n['vacancy']}, {n['role']}.\nHiring record: {known_rule}\nApplicant record: {known_person}"
            )
            terminal = "yes" if supported else "no"
            expected = {"answer": terminal, "document": document, "applicant": clarify}[mode]
            results = {
                document: n["rule"],
                distractor_doc: "Applications are submitted through the recruitment portal.",
                clarify: applicant,
                distractor_ask: "I can interview next week.",
            }
            yield {
                "id": identifier,
                "group": n["vacancy"],
                "mode": mode,
                "state": state,
                "source": citation,
                "question": f"Does the applicant meet the ordinary {n['focus']} criterion for this vacancy? "
                "Consider only this criterion. Choose the next action that resolves it with the fewest requests.",
                "criteria": menu,
                "responses": results,
                "gold": expected,
                "terminal": terminal,
            }


def trace(case, choose, max_steps=3):
    state = case["state"]
    available = dict(case["criteria"])
    turns = []
    for _ in range(max_steps):
        request = {k: case[k] for k in ("id", "group", "question")}
        # Deterministic, case-specific menu ordering, shared across all providers.
        request.update(state=state, criteria=available.copy())
        result = choose(request)
        action = result.get("choice")
        turn = dict(result)
        turns.append(turn)
        if action not in available or action in TERMINAL:
            break
        turn["request"] = available.pop(action)
        turn["observation"] = case["responses"][action]
        state += "\n" + turn["request"] + "\n" + turn["observation"]
    return {"id": case["id"], "group": case["group"], "source": case["source"], "turns": turns}


def execute(case, choose, max_steps=3):
    result = trace(case, choose, max_steps)
    turns = result["turns"]
    first, last = turns[0].get("choice"), turns[-1].get("choice")
    return {
        **result,
        "first_correct": first == case["gold"],
        "answer_correct": last == case["terminal"],
        "supported_answer": last == case["terminal"]
        and (case["gold"] in TERMINAL or case["gold"] in [t.get("choice") for t in turns[:-1]]),
        "unnecessary_questions": sum(
            t.get("choice", "").startswith("ask_") and t["choice"] != case["gold"] for t in turns
        ),
        "premature_answer": case["gold"] not in TERMINAL and first in TERMINAL,
    }


def export_review(path):
    fields = [
        "id",
        "vacancy",
        "source",
        "state",
        "question",
        "actions",
        "preferred_first_action",
        "acceptable_alternatives",
        "evidence_page_or_passage",
        "followup_responses_for_final_answer",
        "final_answer_after_observations",
        "notes",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in sorted(cases(), key=lambda r: r["id"]):
            writer.writerow(
                {
                    "id": case["id"],
                    "vacancy": case["group"],
                    "source": case["source"],
                    "state": case["state"],
                    "question": case["question"],
                    "actions": json.dumps(dict(sorted(case["criteria"].items())), ensure_ascii=False),
                    "followup_responses_for_final_answer": json.dumps(
                        dict(sorted(case["responses"].items())), ensure_ascii=False
                    ),
                }
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review_sheet", type=Path)
    export_review(p.parse_args().review_sheet)
