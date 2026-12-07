"""Run the same caller-defined choices via OpenRouter's native Decisions API."""

import argparse
import concurrent.futures
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from cases import items, ordered

MODELS = [
    "typesafe/jev-1.14",
    "google/gemini-decision-1",
    "perplexity/pplx-decider-v1.3:free",
    "openai/gpt-6-luna-decisions",
]
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"


def choice_question(row, rotation, *, named=False):
    order = ordered(row, rotation)
    if named:
        keys = {key: key for key in order}
        criteria = {key: row["criteria"][key] for key in order}
        return keys, {"decision": {"type": "choice", "instructions": row["question"], "criteria": criteria}}
    letters = {chr(65 + i): k for i, k in enumerate(order)}
    criteria = {code: f"{key}: {row['criteria'][key]}" for code, key in letters.items()}
    return letters, {"decision": {"type": "choice", "instructions": row["question"], "criteria": criteria}}


def one(token, model, row, rotation, *, named=False):
    letters, questions = choice_question(row, rotation, named=named)
    request = {
        "model": model,
        "state": row["state"],
        "questions": questions,
    }
    start = time.monotonic()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    result = {"id": row["id"], "group": row["group"], "rotation": rotation, "model": model, "order": list(letters.values())}
    for attempt in range(3):
        try:
            req = urllib.request.Request(ENDPOINT, headers=headers, data=json.dumps(request).encode())
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = json.load(resp)
            answer = body["answers"]["decision"]
            p = answer["probabilities"]
            if (
                set(p) != set(letters)
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in p.values())
                or abs(sum(p.values()) - 1) > 0.01
            ):
                raise ValueError("invalid probability distribution")
            result.update(
                probs={letters[k]: v for k, v in p.items()},
                choice=letters[answer["choice"]],
                served=body["model"],
                provider=body.get("provider"),
                usage=body.get("usage"),
                receipt=body.get("id"),
            )
            break
        except urllib.error.HTTPError as exc:
            status = exc.code
            if status not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                result["error"] = f"HTTP {status}"
                break
            try:
                delay = float(exc.headers.get("Retry-After", 3))
            except (TypeError, ValueError):
                delay = 3
            time.sleep(min(45, max(1, delay)))
        except (TimeoutError, urllib.error.URLError) as exc:
            if attempt == 2:
                result["error"] = type(exc).__name__
            else:
                time.sleep(2**attempt)
        except (KeyError, ValueError, TypeError) as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)[:70]
            break
    result["seconds"] = round(time.monotonic() - start, 4)
    result["attempts"] = attempt + 1
    return result


def run_model(model, token, output, suite):
    path = output / (model.replace("/", "_").replace(":", "_") + ".jsonl")
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            if "probs" in entry:
                done.add((entry["id"], entry["rotation"]))
    failures = 0
    with path.open("a", buffering=1) as result_file:
        for row in items(suite):
            for rotation in range(3 if suite == "test" else 1):
                if (row["id"], rotation) in done:
                    continue
                result = one(token, model, row, rotation)
                result_file.write(json.dumps(result) + "\n")
                failures = failures + 1 if "error" in result else 0
                if failures >= 4:
                    print(model, "paused after four consecutive errors", result["error"], flush=True)  # noqa: T201
                    return
    print(model, "finished", flush=True)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--suite", choices=["test", "transfer", "confirm"], default="test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    token = os.environ["OPENROUTER_API_KEY"]
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=15) as resp:
        key = json.load(resp)["data"]
    if key.get("limit") is None or key["limit"] > 2:
        raise SystemExit("Use a benchmark key capped at $2 or less.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        runs = [pool.submit(run_model, m, token, args.output, args.suite) for m in (args.model or MODELS)]
        for run in runs:
            run.result()
