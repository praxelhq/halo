"""Build a deterministic evaluator usable from both the organizer checkout and the submission."""

import argparse
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def bundle(output):
    files = {
        "__main__.py": HERE / "release_eval.py",
        "cases.py": HERE.parent / "cases.py",
        "decide.py": HERE.parent / "decide.py",
        "transfer.py": HERE.parent / "transfer.py",
        "glimmer.jinja": ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 1, 0, 0, 0))
            archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print(bundle(p.parse_args().output))  # noqa: T201
