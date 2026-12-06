"""Tests for `e2e.py`'s concurrent requests · plain asserts, no test runner needed.

    python dev_tools/eval/test_e2e.py

! Sending several questions at once must change how fast a run is, ✗ what it scores:
the replies come back in the order of the set, at any number in flight, and a refusal
(503, the engine's backpressure) is retried rather than counted as a failed question.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
# `run.py`, which e2e imports for its label resolution, refuses to load without a
# vocabulary; nothing here reads one, the engine stand-in answers over HTTP.
os.environ.setdefault("BM25_VOCAB", "unused-by-this-test")
from e2e import HttpServer, replies  # noqa: E402

FAILED: list[str] = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILED.append(name)


class Engine(BaseHTTPRequestHandler):
    """A stand-in engine: answers a question with ids derived from it, after a random
    delay, and refuses the first request for each question once, as a full queue does."""

    refused: set[str] = set()
    in_flight = 0
    peak = 0
    lock = threading.Lock()

    def log_message(self, *_):
        pass

    def do_POST(self):  # noqa: N802
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        query = msg["params"].get("arguments", {}).get("query", "")
        with Engine.lock:
            first = query and query not in Engine.refused
            Engine.refused.add(query)
            Engine.in_flight += 1
            Engine.peak = max(Engine.peak, Engine.in_flight)
        try:
            if first:
                self.send_response(503)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            time.sleep(random.uniform(0, 0.02))
            text = json.dumps({"results": [{"id": f"{query}-{i}"} for i in range(3)]})
            body = json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                               "result": {"content": [{"text": text}]}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        finally:
            with Engine.lock:
                Engine.in_flight -= 1


def main() -> int:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    srv = HttpServer(f"http://127.0.0.1:{httpd.server_address[1]}")
    cases = [{"query": f"q{i:03d}"} for i in range(60)]

    one = replies(srv, cases, 1)
    Engine.refused.clear()
    Engine.peak = 0
    many = replies(srv, cases, 6)
    check("replies at 6 in flight equal the replies at 1, in the set's order", many == one)
    check("each reply is its own question's", all(
        r["results"][0]["id"].startswith(q["query"]) for q, r in zip(cases, many, strict=True)))
    check("more than one question was in flight", Engine.peak > 1, f"peak {Engine.peak}")
    check("a refusal is retried, ✗ a failed question", len(many) == len(cases))
    httpd.shutdown()
    print(f"{len(FAILED)} failed" if FAILED else "all passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
