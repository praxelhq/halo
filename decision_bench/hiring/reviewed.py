"""Build decisions from independently reviewed job fields in a pinned public benchmark."""

import argparse
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

from data import write_rows

REVISION = "aa308f4c7b4c546779330d4814d5e547e265d540"
BASE = "https://raw.githubusercontent.com/mattmuldoon48/structured-eval-job-postings/" + REVISION + "/"
FILES = {
    "data/raw/job_postings.jsonl": "4c2e5f48b1d4e39d8bcc72616f6a23d5e7c130f337aff4c9db7ff6d0cd750375",
    "data/labeled/labeled_jobs.jsonl": "7702c098cc0bd69c10243f9c096ddf769e81645530e5136a12168ad7797c39f5",
    "data/splits/job_splits.jsonl": "fd7913e76abadd15ffe7b875a905abbef7d059ffbcee67271cccb607eb59728c",
}
QUESTIONS = {
    "remote": "Does the listing allow regular work without required office attendance, subject to any stated location limits?",
    "sponsorship": "Does the employer offer visa sponsorship for this opening according to the listing?",
    "experience": "I have three years of relevant experience. Does that meet the stated numerical minimum for relevant work experience? Consider only this numerical minimum.",
}
MENU = {
    "yes": "Answer yes, supported by the posting.",
    "no": "Answer no, supported by the posting.",
    "employer": "Ask the employer to clarify the missing job term.",
    "applicant": "Ask the applicant for more personal background.",
}


def load_source(path, cache):
    local = cache / Path(path).name
    if not local.exists():
        with urllib.request.urlopen(BASE + path, timeout=30) as response:
            blob = response.read()
    else:
        blob = local.read_bytes()
    if hashlib.sha256(blob).hexdigest() != FILES[path]:
        raise ValueError(f"Source checksum mismatch for {path}")
    if not local.exists():
        local.write_bytes(blob)
    rows = [json.loads(line) for line in blob.splitlines()]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated posting in {path}")
    return result


def action(value):
    if value is None:
        return "employer"
    return "yes" if value else "no"


def build(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    texts, labels, splits = [load_source(p, cache) for p in FILES]
    if texts.keys() != labels.keys() or texts.keys() != splits.keys():
        raise ValueError("Input, review, and split coverage differ")
    if Counter(v["split"] for v in splits.values()) != {"test": 21, "dev": 43}:
        raise ValueError("Unexpected split proportions")
    rows = []
    for job in sorted(texts):
        label = labels[job]
        if "needs human review" in str(label["labeling_notes"]).lower():
            raise ValueError(f"Outstanding draft for {job}")
        years = label["required_years_experience"]
        answers = {
            "remote": {"onsite": False, "hybrid": False, "remote": True, "unknown": None}[label["remote_policy"]],
            "sponsorship": label["sponsorship_available"],
            "experience": None if years is None else years <= 3,
        }
        for field, value in answers.items():
            rows.append(
                {
                    "id": f"reviewed-{job}-{field}",
                    "group": job,
                    "split": splits[job]["split"],
                    "field": field,
                    "gold": action(value),
                    "state": texts[job]["text"],
                    "criteria": MENU,
                    "question": QUESTIONS[field] + " Use only the supplied text and choose the next action.",
                }
            )
    write_rows(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.cache, args.output)
