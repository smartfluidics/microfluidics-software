# -*- coding: utf-8 -*-
"""UI-only demo (no COM/Ocean): python -m hub.demo"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

STATIC = Path(__file__).resolve().parent / "static"


class DemoState:
    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.time()

    def public_state(self) -> dict:
        t = time.time() - self.t0
        wl = [300 + i * 1.5 for i in range(350)]
        y = [0.2 + 0.6 * math.exp(-((w - 405) ** 2) / (2 * 25**2)) + 0.05 * math.sin(t / 3 + w / 40) for w in wl]
        i = max(range(len(y)), key=lambda k: y[k])
        with self.lock:
            return {
                "ok": True,
                "ts": time.time(),
                "message": "demo (no hardware)",
                "heads": {
                    "A": {
                        "role": "A",
                        "connected": True,
                        "com": "COM12",
                        "error": None,
                        "pumps": [
                            {"i": 0, "name": "Ag", "motor": "OFF", "valve": "WORK", "vnow": 1200.0, "vtgt": 5000.0, "speed": 0.0},
                            {"i": 1, "name": "ASC", "motor": "ON", "valve": "FILL", "vnow": 800.0, "vtgt": 4000.0, "speed": 40.0},
                        ],
                    },
                    "B": {
                        "role": "B",
                        "connected": True,
                        "com": "COM13",
                        "error": None,
                        "pumps": [
                            {"i": 4, "name": "PVP", "motor": "OFF", "valve": "WORK", "vnow": 2000.0, "vtgt": 2000.0, "speed": 0.0},
                        ],
                    },
                },
                "spectrum": {
                    "wl": [round(w, 1) for w in wl[::2]],
                    "y": [round(v, 4) for v in y[::2]],
                    "kind": "demo",
                    "lmax": round(wl[i], 1),
                    "amax": round(y[i], 4),
                    "ts": time.time(),
                },
                "supervisor": {"A": {"calls": 1}, "B": {"calls": 1}},
            }


def main() -> None:
    st = DemoState()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                data = (STATIC / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path == "/api/state":
                body = json.dumps(st.public_state()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        blob = json.dumps(st.public_state())
                        self.wfile.write(f"data: {blob}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.5)
                except Exception:
                    return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            body = b'{"ok":true,"result":{"demo":"ok"}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 8765), H)
    print("[hub-demo] http://127.0.0.1:8765/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("bye")


if __name__ == "__main__":
    main()
