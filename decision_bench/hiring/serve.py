"""Serve one loaded Muse adapter on the local Decisions HTTP endpoint."""

import argparse
import json
from pathlib import Path
from wsgiref.simple_server import make_server

from ask import PROFILES, decide, load_model, questions


def application(model, profile):
    def handle(env, start_response):
        def respond(status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            start_response(status, [("Content-Type", "application/json"), ("Content-Length", str(len(body)))])
            return [body]

        if env["PATH_INFO"] != "/api/alpha/decisions":
            return respond("404 Not Found", {"error": "Unknown endpoint"})
        if env["REQUEST_METHOD"] != "POST":
            return respond("405 Method Not Allowed", {"error": "Use POST"})
        if env.get("CONTENT_TYPE", "").split(";", 1)[0].strip().lower() != "application/json":
            return respond("415 Unsupported Media Type", {"error": "Use application/json"})
        try:
            size = int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= 262144:
                return respond(
                    "413 Content Too Large" if size > 262144 else "400 Bad Request",
                    {"error": "Supply a JSON body of at most 256 KiB"},
                )
            request = json.loads(env["wsgi.input"].read(size))
            questions(request, profile)
        except (ValueError, RecursionError) as exc:
            return respond("400 Bad Request", {"error": str(exc)})
        return respond("200 OK", decide(model, request, profile))

    return handle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--profile", choices=PROFILES, default="primary")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--adapter", type=Path)
    args = p.parse_args()
    model = load_model(args.profile, args.checkpoint, args.adapter)
    with make_server("127.0.0.1", args.port, application(model, args.profile)) as server:
        print(f"Serving {args.profile} at http://127.0.0.1:{server.server_port}/api/alpha/decisions", flush=True)  # noqa: T201
        server.serve_forever()
