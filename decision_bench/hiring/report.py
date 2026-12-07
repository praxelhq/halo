"""Write per-model measurements, complete denominators, and a paired rule-level bootstrap interval."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from data import read_rows
from episodes import cases
from score import interactive, summarize


def paired(base, trained, gold):
    a = {r["id"]: r["choice"] for r in read_rows(base)}
    b = {r["id"]: r["choice"] for r in read_rows(trained)}
    return paired_choices(a, b, gold)


def paired_choices(a, b, gold):
    by_group = defaultdict(list)
    for row in gold:
        i, g = row["id"], row["gold"]
        by_group[row["group"]].append(int(b[i] == g) - int(a[i] == g))
    pairs = [(sum(v), len(v)) for v in by_group.values()]
    rng = random.Random(1208)
    draws = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        draws.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return {
        "difference_pp": round(100 * sum(x for x, _ in pairs) / len(gold), 2),
        "bootstrap_95_pp": [round(draws[49], 2), round(draws[1949], 2)],
        "rule_groups": len(pairs),
    }


def report(root, data, wanli, dest):
    suites = {
        name: read_rows(data / (name + ".jsonl")) for name in ["sharc-dev", "sharc-test", "jev-fixture", "confirm"]
    }
    suites["wanli90"] = read_rows(wanli)
    expected = [r["id"] for r in cases("praxy")]
    out = {"sft": {}, "hosted": {}, "praxy": {}, "fixture": {}, "confirmation": {}}
    for model in sorted(root.glob("*-17*")):
        path = model / "trained.jsonl"
        if model.name.rsplit("-", 1)[0] not in {"sharc", "mixed", "scale"}:
            continue
        if not path.is_file() or not (model / "base.jsonl").is_file():
            continue
        selected = {k: suites[k] for k in ["sharc-dev", "sharc-test", "wanli90"]}
        out["sft"][model.name] = {k: summarize(model / (k + ".jsonl"), selected) for k in ["base", "trained"]}
        out["sft"][model.name]["paired_test"] = paired(model / "base.jsonl", path, suites["sharc-test"])
    for p in sorted((root / "hosted").glob("*.jsonl")):
        out["hosted"][p.stem] = summarize(p, {k: suites[k] for k in ["sharc-test", "jev-fixture"]})
    for p in sorted((root / "praxy-hosted").glob("*.jsonl")):
        out["praxy"][p.stem] = interactive(p, expected)
    for p in sorted(root.glob("*-17*/transfer/*.jsonl")):
        label = p.parent.parent.name + "/" + p.stem
        if p.stem.endswith("fixture"):
            out["fixture"][label] = summarize(p, {"jev-fixture": suites["jev-fixture"]})
        elif p.stem in {"base", "trained"}:
            out["praxy"][label] = interactive(p, expected)
    for p in sorted((root / "confirm-hosted").glob("*.jsonl")) + sorted(root.glob("*-17*/confirm/*.jsonl")):
        label = p.stem if p.parent.name == "confirm-hosted" else p.parent.parent.name + "/" + p.stem
        out["confirmation"][label] = summarize(p, {"confirm": suites["confirm"]})
    for model in sorted(root.glob("*-17*")):
        probe = model / "probe.jsonl"
        if probe.is_file() and model.name.rsplit("-", 1)[0] in {"outcome", "whitecircle"}:
            selected = {k: suites[k] for k in ["sharc-test", "confirm", "wanli90"]}
            out.setdefault("reinforcement", {})[model.name] = summarize(probe, selected)
        conf = model / "confirm/trained.jsonl"
        base = root / "scale-1701/confirm/base.jsonl"
        if conf.is_file() and base.is_file():
            out.setdefault("confirmation_paired", {})[model.name] = paired(base, conf, suites["confirm"])
    native = root / "metaencoder"
    if native.is_dir():
        out["native"] = {
            k: summarize(native / (k + ".jsonl"), {k: suites[k]})[k]
            for k in ["sharc-test", "jev-fixture", "confirm"]
            if (native / (k + ".jsonl")).is_file()
        }
        if (native / "episodes.jsonl").is_file():
            out["native"]["episodes"] = interactive(native / "episodes.jsonl", expected)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("datasets", type=Path)
    p.add_argument("wanli", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report(a.runs, a.datasets, a.wanli, a.output)
