# -*- coding: utf-8 -*-
"""Stdlib HTTP + SSE vitrine (no aiohttp)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from .core import Hub

STATIC = Path(__file__).resolve().parent / "static"


def _json(handler: BaseHTTPRequestHandler, code: int, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(hub: "Hub"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter
            if self.path.startswith("/api/"):
                return
            super().log_message(fmt, *args)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html", "text/html; charset=utf-8")
            if path == "/api/state":
                return _json(self, 200, hub.public_state)
            if path == "/api/stream":
                return self._sse()
            if path == "/api/saxs/thumb":
                return self._saxs_thumb()
            if path.startswith("/static/"):
                name = path.split("/")[-1]
                f = STATIC / name
                ctype = "application/javascript" if name.endswith(".js") else "text/css"
                return self._file(f, ctype)
            _json(self, 404, {"error": "not found", "path": path})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/cmd":
                return _json(self, 404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                req = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                return _json(self, 400, {"error": "bad json"})
            cmd = str(req.get("cmd") or "")
            try:
                if cmd == "valves_close":
                    fut = hub.submit(hub.cmd_valves_close(req.get("role")))
                    result = fut.result(timeout=30)
                    return _json(self, 200, {"ok": True, "result": result})
                if cmd == "budget_set":
                    result = hub.cmd_budget_set(req.get("budget_ml") or req.get("budget") or {})
                    return _json(self, 200, {"ok": True, "result": result})
                if cmd == "ping":
                    return _json(self, 200, {"ok": True, "state": hub.public_state})
                return _json(self, 400, {"error": f"unknown cmd {cmd!r}"})
            except Exception as e:
                return _json(self, 500, {"ok": False, "error": str(e)})

        def _file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                return _json(self, 404, {"error": f"missing {path.name}"})
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if "html" in content_type:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _saxs_thumb(self) -> None:
            png, mtime = hub.get_saxs_thumb_png()
            if not png:
                return _json(self, 404, {"error": "no saxs thumb yet"})
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Cache-Control", "no-cache")
            if mtime:
                self.send_header("Last-Modified", time.strftime(
                    "%a, %d %b %Y %H:%M:%S GMT", time.gmtime(mtime)
                ))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(png)

        def _sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            last = None
            try:
                while True:
                    st = hub.public_state
                    blob = json.dumps(st, ensure_ascii=False)
                    if blob != last:
                        last = blob
                        self.wfile.write(f"data: {blob}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    time.sleep(0.4)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

    return Handler


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Browser refresh/tab close often aborts mid-read on Windows — not a Hub fault."""

    def handle_error(self, request, client_address):
        import sys

        exc = sys.exc_info()[1]
        if isinstance(
            exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)
        ):
            return
        super().handle_error(request, client_address)


def serve_in_thread(hub: "Hub", *, host: str, port: int) -> threading.Thread:
    STATIC.mkdir(parents=True, exist_ok=True)
    handler = make_handler(hub)
    server = _QuietThreadingHTTPServer((host, port), handler)

    def run():
        print(f"[hub-http] listening {host}:{port}")
        try:
            server.serve_forever(poll_interval=0.5)
        finally:
            server.server_close()

    # stash for shutdown
    hub._http_server = server  # type: ignore[attr-defined]
    th = threading.Thread(target=run, name="hub-http", daemon=True)
    th.start()
    return th
