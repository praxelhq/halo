"""Adapt the 45 synthetic cases in Moritz Kremb's MIT-licensed Shortlist demo."""

import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

from data import write_rows

REV = "4e15266819dbe3238bde58d5da20add6f2d50350"
URL = f"https://codeload.github.com/moritzkremb/jev-recruiting-screener/tar.gz/{REV}"
SHA = "cee947138a7380c011946d1606aee97582b9476f370b6352e0089acd00fee695"
CHOICES = {
    "shortlist": "Evidence supports advancing to a screen for this role.",
    "maybe": "A human should resolve mixed evidence or a material gap.",
    "reject": "The application falls short of this role's stated requirements.",
}


def build(path, output):
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as r:
            path.write_bytes(r.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("The source archive differs from the pinned release")
    with tarfile.open(path) as archive:
        prefix = "jev-recruiting-screener-" + REV + "/"

        def load(name):
            return json.load(archive.extractfile(prefix + name))

        config, gold = load("shortlist/default_roles.json"), load("data/gold.json")
        roles = {r["id"]: r for r in config["roles"]}
        items = []
        for case_id, label in sorted(gold.items()):
            applicant = load(f"data/candidates/{case_id}.json")
            role = roles[applicant["applied_role"]]
            role_fields = {k: v for k, v in role.items() if k not in {"id", "hiring_manager", "recruiter", "team"}}
            evidence = {k: v for k, v in applicant.items() if k not in {"id", "profile", "applied_role"}}
            text = json.dumps(evidence, ensure_ascii=False)
            for name in applicant["profile"]["name"].split():
                text = re.sub(r"\b" + re.escape(name) + r"\b", "[applicant]", text, flags=re.I)
            items.append(
                {
                    "id": "fixture-" + case_id,
                    "domain": "Jev fixture",
                    "group": role["id"],
                    "state": "Employer does not sponsor visas.\nRole: "
                    + json.dumps(role_fields, ensure_ascii=False)
                    + "\nSynthetic application: "
                    + text,
                    "criteria": CHOICES,
                    "gold": label["decision"],
                    "question": "Which first-pass screening disposition fits the role and the supplied evidence?",
                }
            )
    if len(items) != 45:
        raise ValueError("Unexpected sample size")
    write_rows(output, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.output)
