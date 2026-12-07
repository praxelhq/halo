"""Launch the optional White Circle scorer with a temporary Modal secret sourced from the caller."""

import os
import sys

import modal

from decision_bench.hiring.remote import MOUNT, app, hiring_image, volume


def main():
    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    command = [
        "python",
        "/halo-entry/decision_bench/hiring/policy_run.py",
        env_id,
        "/halo-entry",
        "/halo-data/hiring/outcome-groups.jsonl",
        MOUNT + "/experiments/hiring-whitecircle-verdicts",
    ]
    with app.run():
        job = modal.Sandbox.create(
            *command,
            *sys.argv[1:],
            app=app,
            image=hiring_image,
            timeout=3600,
            cpu=2,
            memory=8192,
            volumes={MOUNT: volume},
            secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": os.environ["WHITECIRCLE_API_KEY"]})],
        )
        print(job.object_id, flush=True)  # noqa: T201
        for line in job.stdout:
            print(line, end="", flush=True)  # noqa: T201
        for line in job.stderr:
            print(line, end="", file=sys.stderr)  # noqa: T201
        job.wait()
        if job.returncode != 0:
            raise SystemExit(job.returncode or 1)


if __name__ == "__main__":
    main()
