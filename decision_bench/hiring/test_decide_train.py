"""Check the labels against the text actually shown to the model."""

import hashlib
import re
from collections import Counter
from itertools import product

import decide_train
import pytest
from data import ACTIONS, ordered, prompt, read_rows, write_rows


def _from_text(state):
    if state.startswith("Request for "):
        facts, terms, _ = state.splitlines()
        terms = terms.partition("Recorded conditions: ")[2]
    else:
        terms = next(line for line in state.splitlines() if line.startswith("Official terms:"))
        facts = next(line for line in state.splitlines() if line.startswith("Details from"))
    both = any(s in state for s in ("Both conditions", "Each condition", "pass together"))
    family = next(f for f in decide_train.TRAIN + decide_train.DEV if f[1] in state.lower())
    values, gaps = [], set()
    for i, field in enumerate(family[3:5]):
        pattern = re.escape(field) + r": ([^,.\n]+)"
        term, fact = re.search(pattern, terms), re.search(pattern, facts)
        if term is None or term[1] in {"see separate circular", "not specified here"}:
            gaps.add("desk")
            values.append((False, True))
        elif fact is None or fact[1] in {"not on file", "not provided"}:
            gaps.add("person")
            values.append((False, True))
        elif i == 1 and family[5]:
            assert fact[1] in family[5] and term[1] in family[5]
            values.append((term[1] == fact[1],))
        else:
            limit = int(re.search(r"\d+", term[1])[0])
            values.append((int(fact[1]) >= limit if i == 0 else int(fact[1]) <= limit,))
    answers = {(all if both else any)(completion) for completion in product(*values)}
    if len(answers) == 1:
        return "yes" if answers.pop() else "no"
    assert len(gaps) == 1
    return gaps.pop()


def test_fictional_data_has_unique_inputs_and_one_supported_action():
    train, dev = (list(decide_train.examples(split)) for split in ("train", "dev"))
    for field in ("domain", "id", "group", "state", "question"):
        assert {r[field] for r in train}.isdisjoint(r[field] for r in dev)
    for rows, quota in ((train, 192), (dev, 32)):
        assert Counter(r["gold"] for r in rows) == dict.fromkeys(("yes", "no", "person", "desk"), quota)
        assert len({r["state"] for r in rows}) == len(rows)
        for row in rows:
            assert row["gold"] == _from_text(row["state"])


def test_build_checks_input_and_preserves_choice_order(tmp_path, monkeypatch):
    source = tmp_path / "scale.jsonl"
    records = [
        {
            "id": f"{label}-{i}",
            "domain": "ShARC",
            "state": f"Rule {i} for {label}",
            "question": "Does this qualify?",
            "gold": label,
            "criteria": ACTIONS,
        }
        for label in ACTIONS
        for i in range(321)
    ]
    write_rows(source, records + [{"domain": "unrelated"}])
    with pytest.raises(ValueError, match="scale.py"):
        decide_train.build(source, tmp_path)
    monkeypatch.setattr(decide_train, "SCALE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    decide_train.build(source, tmp_path)
    train = read_rows(tmp_path / "synthetic-train.jsonl")
    assert train == list(decide_train.examples("train"))
    assert read_rows(tmp_path / "decide-dev.jsonl") == list(decide_train.examples("dev"))
    expected = {}
    for row in [r for r in records if not r["id"].endswith("-320")] + train:
        keys = ordered(row, 0)
        expected[prompt(row, keys)] = "ABCD"[keys.index(row["gold"])]
    output = read_rows(tmp_path / "sft.jsonl")
    assert len(output) == len(expected) == 2048
    for item in output:
        question, answer = item["messages"]
        assert question["role"] == "user"
        assert answer == {"role": "assistant", "content": expected.pop(question["content"])}
    assert not expected
