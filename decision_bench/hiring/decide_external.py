"""Pair a fixed sample of BoolQ validation questions with original and unrelated passages."""

import argparse
import hashlib
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from data import digest, norm, write_rows

REVISION = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
URL = f"https://huggingface.co/datasets/google/boolq/resolve/{REVISION}/data/validation-00000-of-00001.parquet"
SHA256 = "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8"
CACHE = Path.home() / ".cache/halo-decisions/decide-external/boolq.parquet"
# Zero-based validation rows screened for everyday subject matter before inference.
# Keep indices in source order because each item's control is 39 positions ahead.
INDICES = (
    17,
    43,
    44,
    59,
    65,
    88,
    116,
    127,
    142,
    183,
    191,
    215,
    217,
    226,
    240,
    242,
    261,
    287,
    303,
    311,
    321,
    417,
    436,
    442,
    543,
    550,
    564,
    594,
    614,
    651,
    691,
    707,
    781,
    782,
    934,
    1007,
    1023,
    1038,
    1070,
    1071,
    1079,
    1084,
    1116,
    1121,
    1144,
    1161,
    1162,
    1191,
    1200,
    1207,
    1230,
    1442,
    1449,
    1482,
    1639,
    1647,
    1697,
    1707,
    1708,
    1832,
    1886,
    1891,
    1926,
    1953,
    1989,
    2021,
    2070,
    2132,
    2235,
    2261,
    2264,
    2265,
    2320,
    2332,
    2419,
    2503,
    2523,
    2549,
    2575,
    2585,
    2718,
    2803,
    2813,
    2839,
    2875,
    2891,
    2902,
    2935,
    2973,
    3033,
    3049,
    3051,
    3087,
    3091,
    3121,
    3137,
    3153,
    3168,
    3193,
    3211,
)
SHIFT = 39
MENU = {
    "yes": "The passage supports a yes answer.",
    "no": "The passage supports a no answer.",
    "desk": "The passage does not settle the question. Retrieve a relevant source before answering.",
}


def source(cache):
    if not cache.exists():
        with urllib.request.urlopen(URL, timeout=45) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != SHA256:
            raise ValueError("The BoolQ validation download changed")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(blob)
    if hashlib.sha256(cache.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected cached BoolQ validation file")
    return pq.read_table(cache).to_pylist()


def cases(rows):
    selected = [rows[i] for i in INDICES]
    if len(INDICES) != 100 or tuple(sorted(set(INDICES))) != INDICES:
        raise ValueError("Expected 100 distinct validation indices in order")
    for field in ("question", "passage"):
        if len({norm(row[field]) for row in selected}) != 100:
            raise ValueError(f"Repeated BoolQ {field}")
    if Counter(row["answer"] for row in selected) != {True: 50, False: 50}:
        raise ValueError("Unbalanced source answers")
    for index, item in enumerate(selected):
        original = INDICES[index]
        unrelated = INDICES[(index + SHIFT) % len(INDICES)]
        group = "boolq-" + digest(f"boolq-pair-v1/{original}")[:20]
        question = f"Use only the supplied passage. Do not rely on outside knowledge. Question: {item['question']}?"
        for view, passage, gold in (
            ("full", original, "yes" if item["answer"] else "no"),
            ("unrelated", unrelated, "desk"),
        ):
            yield {
                "id": "external-" + digest(f"{group}/{view}")[:20],
                "group": group,
                "menu_id": group,
                "domain": "BoolQ",
                "view": view,
                "state": rows[passage]["passage"],
                "question": question,
                "criteria": MENU,
                "gold": gold,
                "question_row": original,
                "passage_row": passage,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    result = list(cases(source(args.cache)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, result)
