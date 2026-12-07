"""Build a deterministic transfer test from the official WANLI test split.

Source: Liu et al., WANLI (EMNLP 2022), CC BY 4.0.
https://huggingface.co/datasets/alisawuffles/WANLI
We select and reformat 90 examples and retain their original labels and identifiers.
"""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "61c95318fd71c55b6ba355d76253254615f387ec"
URL = f"https://huggingface.co/datasets/alisawuffles/WANLI/resolve/{REVISION}/test.jsonl"
DIGEST = "5f4363dac1c5401af0b8f6efc5a9d9f9b0d3a22d7b7a74e12c133b98a9da651a"
CRITERIA = {
    "entailment": "The claim follows from the passage.",
    "contradiction": "The claim is incompatible with the passage.",
    "neutral": "Neither the claim nor its negation follows from the passage.",
}


def cached_sample():
    out = Path(os.environ.get("HALO_WANLI_FILE", Path.home() / ".cache/halo-decisions/wanli90.jsonl"))
    if out.is_file():
        if hashlib.sha256(out.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(f"Cached WANLI sample failed the checksum at {out}")
        return out
    with urlopen(URL, timeout=30) as response:
        original = [json.loads(line) for line in response if line.strip()]

    def rank(row):
        return hashlib.sha256(("halo-transfer-v1/" + str(row["id"])).encode()).digest()

    counts = Counter()
    seen = set()
    result = []
    for row in sorted(original, key=rank):
        gold = row["gold"]
        if counts[gold] >= 30 or row["premise"] in seen:
            continue
        seen.add(row["premise"])
        counts[gold] += 1
        item = {
            "id": f"wanli-{row['id']}",
            "group": str(row["id"]),
            "domain": "WANLI",
            "state": row["premise"],
            "question": f"How does the passage relate to this claim: {row['hypothesis']}",
            "criteria": CRITERIA,
            "gold": gold,
        }
        result.append(item)
        if len(result) == 90:
            break
    assert counts == Counter(dict.fromkeys(CRITERIA, 30))
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result).encode()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("WANLI selection differs from the pinned sample")
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as temporary:
        temporary.write(data)
    Path(temporary.name).replace(out)
    return out


if __name__ == "__main__":
    print(cached_sample())  # noqa: T201
