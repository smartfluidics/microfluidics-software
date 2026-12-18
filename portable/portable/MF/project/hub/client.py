# -*- coding: utf-8 -*-
"""Thin client for Jupyter: talk to Hub instead of opening Tk status."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import webbrowser
from typing import Any


class HubClient:
    def __init__(self, base: str = "http://127.0.0.1:8765"):
        self.base = base.rstrip("/")

    def state(self) -> dict[str, Any]:
        with urllib.request.urlopen(self.base + "/api/state", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def cmd(self, cmd: str, **kwargs) -> dict[str, Any]:
        body = json.dumps({"cmd": cmd, **kwargs}).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/api/cmd",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def open_vitrine(self) -> None:
        webbrowser.open(self.base + "/")

    def ping(self) -> bool:
        try:
            st = self.state()
            return bool(st.get("ok"))
        except Exception:
            return False


def open_vitrine(base: str = "http://127.0.0.1:8765") -> HubClient:
    c = HubClient(base)
    c.open_vitrine()
    return c
