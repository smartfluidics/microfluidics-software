# -*- coding: utf-8 -*-
"""High-level Devices facade for notebooks and tests."""

from __future__ import annotations

from typing import Any

from .backends import MockModbusBackend, MockOceanBackend
from .policy import RetryPolicy
from .supervisor import DeviceSupervisor


class Devices:
    def __init__(self, supervisor: DeviceSupervisor):
        self.supervisor = supervisor
        self.backends: dict[str, Any] = {}

    @classmethod
    def mock_lab(cls, *, policy: RetryPolicy | None = None) -> "Devices":
        pol = policy or RetryPolicy(max_attempts=3, settle_s=0.01)
        sup = DeviceSupervisor(default_policy=pol)
        devices = cls(sup)
        for cid, backend in (
            ("A", MockModbusBackend("A")),
            ("B", MockModbusBackend("B")),
            ("ocean", MockOceanBackend("ocean")),
        ):
            devices.backends[cid] = backend
            sup.add(cid, backend)
        return devices

    async def open(self) -> None:
        await self.supervisor.open_all()

    async def close(self) -> None:
        await self.supervisor.close_all()

    async def call(self, channel_id: str, op: str, **kwargs: Any) -> Any:
        return await self.supervisor.call(channel_id, op, **kwargs)

    async def ping(self, channel_id: str) -> Any:
        return await self.supervisor.ping(channel_id)

    async def map_parallel(self, requests) -> list[Any]:
        return await self.supervisor.map_parallel(requests)

    def stats(self) -> dict[str, dict]:
        return self.supervisor.stats()

    async def __aenter__(self) -> "Devices":
        await self.open()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()
