# -*- coding: utf-8 -*-
"""Backends for already-connected MF (via _ModbusLink) / Ocean."""

from __future__ import annotations

import asyncio
from typing import Any, Callable


class LiveLinkBackend:
    """
    Drive one MF head through its ``_link`` only.

    ``open`` / ``close`` never take ``MF._modbus_lock`` so reconnect is safe
    even when a caller already holds that lock (link I/O path).
    """

    def __init__(self, mf: Any, name: str, saved_com: str):
        self.mf = mf
        self.name = name
        self.saved_com = saved_com
        self._orig: dict[str, Callable] = {}

    def bind_originals(self, originals: dict[str, Callable]) -> None:
        self._orig = dict(originals)

    @property
    def link(self) -> Any:
        return self.mf._link

    async def open(self) -> None:
        link = self.link
        if getattr(link, "connected", False):
            self.mf.com = self.saved_com
            return
        await link.open(self.saved_com)
        self.mf.com = self.saved_com
        # Clear stale RX after reopen.
        flush = getattr(link, "flush_rx", None)
        if callable(flush):
            try:
                flush()
            except Exception:
                pass

    async def close(self) -> None:
        link = self.link
        try:
            await link.close()
        finally:
            try:
                self.mf.com = "none"
            except Exception:
                pass

    async def ping(self) -> Any:
        # Lightweight holding-register read if available; else status text.
        if "read_holding_registers" in self._orig:
            return await self._orig["read_holding_registers"](address=0, count=2, device_id=1)
        return {"ok": True, "com": self.saved_com}

    async def execute(self, op: str, **kwargs: Any) -> Any:
        fn = self._orig.get(op)
        if fn is None:
            raise ValueError(f"LiveLinkBackend {self.name}: unbound op {op!r}")
        return await fn(**kwargs)


class LiveOceanBackend:
    def __init__(self, ocean: Any, name: str = "ocean"):
        self.ocean = ocean
        self.name = name
        self._orig: dict[str, Callable] = {}

    def bind_originals(self, originals: dict[str, Callable]) -> None:
        self._orig = dict(originals)

    async def open(self) -> None:
        open_fn = getattr(self.ocean, "open", None) or getattr(self.ocean, "connect", None)
        if open_fn is None:
            return
        res = open_fn()
        if asyncio.iscoroutine(res):
            await res

    async def close(self) -> None:
        close_fn = getattr(self.ocean, "close", None)
        if close_fn is None:
            return
        res = close_fn()
        if asyncio.iscoroutine(res):
            await res

    async def ping(self) -> Any:
        return {"ok": True, "name": self.name}

    async def execute(self, op: str, **kwargs: Any) -> Any:
        if op == "acquire":
            fn = self._orig.get("acquire")
            if fn is None:
                raise ValueError("LiveOceanBackend: no acquire/on_acquire bound")
            ctx = kwargs.get("ctx")
            if ctx is not None:
                res = fn(ctx)
            else:
                allow = ("path", "file", "n_scans", "mode", "duration_sec", "out_path")
                filtered = {k: v for k, v in kwargs.items() if k in allow}
                res = fn(**filtered) if filtered else fn({})
            if asyncio.iscoroutine(res):
                return await res
            return res
        if op in ("snap", "preview"):
            fn = self._orig.get(op) or self._orig.get("snap") or self._orig.get("preview")
            if fn is None:
                raise ValueError(f"LiveOceanBackend: no callable for {op}")
            res = fn()
            if asyncio.iscoroutine(res):
                return await res
            return res
        raise ValueError(f"LiveOceanBackend: unsupported op {op!r}")
