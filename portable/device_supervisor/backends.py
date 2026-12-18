# -*- coding: utf-8 -*-
"""Mock backends for tests (live wire lives in supervised_stack/supervised/)."""

from __future__ import annotations

import asyncio
from typing import Any

from .errors import DeviceBusyError, TransientDeviceError


class MockModbusBackend:
    """Fake MF head. ``fail_transient_n`` = N silent failures then OK."""

    def __init__(self, name: str = "A"):
        self.name = name
        self.opened = False
        self.open_count = 0
        self.ops: list[tuple[str, dict]] = []
        self.fail_next: str | None = None
        self.fail_transient_n = 0
        self.positions = {i: 0.0 for i in range(8)}
        self.valves = {i: 0 for i in range(8)}

    async def open(self) -> None:
        await asyncio.sleep(0)
        self.open_count += 1
        self.opened = True

    async def close(self) -> None:
        await asyncio.sleep(0)
        self.opened = False

    async def ping(self) -> dict:
        if not self.opened:
            raise TransientDeviceError(f"{self.name}: not open")
        return {"ok": True, "name": self.name, "positions": dict(self.positions)}

    async def execute(self, op: str, **kwargs: Any) -> Any:
        if not self.opened:
            raise TransientDeviceError(f"{self.name}: not open")
        if self.fail_transient_n > 0:
            self.fail_transient_n -= 1
            raise TransientDeviceError(f"{self.name}: no response (simulated)")
        if self.fail_next and op == self.fail_next:
            self.fail_next = None
            raise TransientDeviceError(f"{self.name}: no response on {op}")

        self.ops.append((op, dict(kwargs)))

        if op == "write_registers":
            return {"ok": True, "address": kwargs.get("address"), "values": kwargs.get("values")}
        if op == "write_coils":
            for p in kwargs.get("pumps") or []:
                self.valves[int(p)] = int(kwargs.get("state", 0))
            return {"ok": True, "valves": dict(self.valves)}
        if op == "read_positions":
            return dict(self.positions)
        if op == "status":
            return {"name": self.name, "opened": self.opened, "valves": dict(self.valves)}
        if op == "hold":
            await asyncio.sleep(float(kwargs.get("seconds", 0.05)))
            return {"held": True}
        raise ValueError(f"unknown op: {op!r}")


class MockOceanBackend:
    """Fake Ocean USB; ``busy_n`` counts DeviceBusyError before success."""

    def __init__(self, name: str = "ocean"):
        self.name = name
        self.opened = False
        self.open_count = 0
        self.busy_n = 0
        self.acquires = 0
        self.ops: list[str] = []

    async def open(self) -> None:
        await asyncio.sleep(0)
        self.open_count += 1
        self.opened = True

    async def close(self) -> None:
        await asyncio.sleep(0)
        self.opened = False

    async def ping(self) -> dict:
        if not self.opened:
            raise TransientDeviceError("ocean: not open")
        return {"ok": True, "busy_n": self.busy_n}

    async def execute(self, op: str, **kwargs: Any) -> Any:
        if not self.opened:
            raise TransientDeviceError("ocean: not open")
        if self.busy_n > 0:
            self.busy_n -= 1
            raise DeviceBusyError("FLAMEX:? Data transfer → busy (simulated)")
        self.ops.append(op)
        if op == "acquire":
            self.acquires += 1
            return {"frames": int(kwargs.get("n_scans", 1)), "path": kwargs.get("path")}
        if op == "snap":
            return {"ok": True}
        if op == "status":
            return {"opened": self.opened, "acquires": self.acquires}
        raise ValueError(f"unknown op: {op!r}")
