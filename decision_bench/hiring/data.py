"""Rebuild the openly licensed ShARC decision sample from the authors' published splits."""

import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import ordered, prompt

URL = "https://sharc-data.github.io/data/sharc1-official.zip"
SHA = "72dca3f4f3ba73b1d796b40e952a80d53cd2011ef90b2168b8bcaa818f5edd1e"
ACTIONS = {
    "yes": "The rule and known facts support an affirmative answer.",
    "no": "The rule and known facts support a negative answer.",
    "inquire": "The rule applies, but a specific fact is missing. Ask for clarification.",
    "irrelevant": "The supplied rule does not address the question.",
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def project(record):
    history = "\n".join(f"{h['follow_up_question']} {h['follow_up_answer']}" for h in record["history"])
    answer = record["answer"].strip()
    gold = answer.lower() if answer.lower() in ("yes", "no", "irrelevant") else "inquire"
    return {
        "id": "sharc-" + record["utterance_id"],
        "group": record["tree_id"],
        "source": record["source_url"],
        "domain": "ShARC",
        "state": f"Rule:\n{record['snippet']}\nApplicant's known facts: {record['scenario']}\nConversation so far:\n{history}",
        "question": record["question"],
        "criteria": ACTIONS,
        "gold": gold,
    }


def build(out, archive=None):
    cache = Path(archive or os.getenv("HALO_SHARC_ZIP", Path.home() / ".cache/halo-decisions/sharc-official.zip"))
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=40) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != SHA:
            raise ValueError("Unexpected ShARC download")
        cache.write_bytes(blob)
    blob = cache.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("ShARC source checksum changed")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        splits = {s: json.loads(z.read(f"sharc1-official/json/sharc_{s}.json")) for s in ("train", "dev", "test")}
    # Exclude documents shared across official partitions, even when their tree IDs differ.
    docsets = {s: {norm(r["snippet"]) for r in rows} for s, rows in splits.items()}
    for split, quota in (("train", 128), ("dev", 16), ("test", 40)):
        other_docs = set().union(*(docs for s, docs in docsets.items() if s != split))
        counts, trees, items = Counter(), Counter(), []
        for rec in sorted(splits[split], key=lambda r: digest("halo-sharc/v1/" + r["utterance_id"])):
            item = project(rec)
            doc, label = norm(rec["snippet"]), item["gold"]
            if doc in other_docs or counts[label] >= quota or trees[item["group"]] >= (4 if split == "train" else 2):
                continue
            if split == "train" and len(item["state"]) + len(item["question"]) > 2300:
                continue
            items.append(item)
            counts[label] += 1
            trees[item["group"]] += 1
        if set(counts.values()) != {quota} or len(counts) != 4:
            raise RuntimeError(f"Sample could not be filled: {split}, {counts}")
        write_rows(out / f"sharc-{split}.jsonl", items)
        if split == "train":
            messages = []
            for item in items:
                keys = ordered(item, 0)
                messages.append(
                    {
                        "messages": [
                            {"role": "user", "content": prompt(item, keys)},
                            {"role": "assistant", "content": chr(65 + keys.index(item["gold"]))},
                        ]
                    }
                )
            random.Random(1208).shuffle(messages)
            write_rows(out / "sft.jsonl", messages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive")
    args = parser.parse_args()
    build(args.output, args.archive)
