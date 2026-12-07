"""Build a deterministic transfer test from the official WANLI test split.

Source: Liu et al., WANLI (EMNLP 2022), CC BY 4.0.
https://huggingface.co/datasets/alisawuffles/WANLI
We select and reformat examples and retain their original labels and identifiers.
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
CONFIRM_DIGEST = "7836e754333a733b57f1924a7efe6b45f85ef1cc605a382e024bb42c2b360b7d"
CRITERIA = {
    "entailment": "The claim follows from the passage.",
    "contradiction": "The claim is incompatible with the passage.",
    "neutral": "Neither the claim nor its negation follows from the passage.",
}


def cached_sample(confirm=False):
    digest = CONFIRM_DIGEST if confirm else DIGEST
    per_class = 100 if confirm else 30
    prefix = "halo-confirm-v1/" if confirm else "halo-transfer-v1/"
    variable = "HALO_WANLI_CONFIRM_FILE" if confirm else "HALO_WANLI_FILE"
    out = Path(os.environ.get(variable, Path.home() / f".cache/halo-decisions/wanli{3 * per_class}.jsonl"))
    if out.is_file():
        if hashlib.sha256(out.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Cached WANLI sample failed the checksum at {out}")
        return out
    with urlopen(URL, timeout=30) as response:
        original = [json.loads(line) for line in response if line.strip()]

    def rank(row):
        return hashlib.sha256((prefix + str(row["id"])).encode()).digest()

    counts = Counter()
    seen = {json.loads(line)["state"] for line in cached_sample().read_text().splitlines()} if confirm else set()
    result = []
    for row in sorted(original, key=rank):
        gold = row["gold"]
        if counts[gold] >= per_class or row["premise"] in seen:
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
        if len(result) == 3 * per_class:
            break
    assert counts == Counter(dict.fromkeys(CRITERIA, per_class))
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result).encode()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"WANLI sample checksum: {hashlib.sha256(data).hexdigest()}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as temporary:
        temporary.write(data)
    Path(temporary.name).replace(out)
    return out


if __name__ == "__main__":
    print(cached_sample())  # noqa: T201
