"""A fake OpenAI-compatible LLM server for --dry-run, so the whole pipeline can be
tested without spending GPU credits.

It imitates one serverless worker with `concurrent` request slots:
  - extra requests queue for a free slot (like Jarvislabs' --concurrent)
  - each running stream slows a little as the batch grows (like real batching),
    so total throughput rises with concurrency but with diminishing returns.
Numbers from the mock are NOT real benchmarks.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional


def make_handler(concurrent: int, base_itl_s: float, ttft_s: float, slowdown: float,
                 rate_limit_after: Optional[int] = None, reject_ignore_eos: bool = False):
    slots = threading.Semaphore(concurrent)
    active = {"n": 0, "seen": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test output quiet
            pass

        def do_POST(self):
            if not self.path.endswith("/chat/completions"):
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            max_tokens = int(body.get("max_tokens") or 16)
            with lock:
                active["seen"] += 1
                limited = rate_limit_after is not None and active["seen"] > rate_limit_after
            if limited:  # like a rate-limited pay-per-token API
                self._reject(429, "rate limited", {"Retry-After": "2"})
                return
            if reject_ignore_eos and "ignore_eos" in body:  # like an API that only takes standard OpenAI fields
                self._reject(400, "unknown field: ignore_eos")
                return
            if not body.get("ignore_eos"):
                max_tokens = max(1, max_tokens // 2)  # without ignore_eos the model may stop early
            with slots:  # wait for a free slot on the "worker"
                with lock:
                    active["n"] += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    time.sleep(ttft_s)
                    for i in range(max_tokens):
                        with lock:
                            batch = active["n"]
                        time.sleep(base_itl_s * (1 + slowdown * (batch - 1)))
                        chunk = {"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    words = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
                    usage = {"choices": [], "usage": {"completion_tokens": max_tokens, "prompt_tokens": words}}
                    self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
                    self.wfile.flush()
                finally:
                    with lock:
                        active["n"] -= 1
            self.close_connection = True

        def _reject(self, status: int, message: str, headers: Optional[dict] = None):
            data = json.dumps({"error": {"message": message}}).encode()
            self.send_response(status)
            for k, v in {"Content-Type": "application/json", "Content-Length": str(len(data)),
                         "Connection": "close", **(headers or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

    return Handler


class MockServer:
    def __init__(self, concurrent: int = 1, base_itl_s: float = 0.004, ttft_s: float = 0.02,
                 slowdown: float = 0.04, rate_limit_after: Optional[int] = None, reject_ignore_eos: bool = False):
        handler = make_handler(concurrent, base_itl_s, ttft_s, slowdown, rate_limit_after, reject_ignore_eos)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
