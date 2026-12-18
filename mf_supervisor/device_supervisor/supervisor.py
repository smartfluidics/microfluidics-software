# -*- coding: utf-8 -*-
"""Registry of device channels + parallel dispatch across different ids."""

from __future__ import annotations

import asyncio
from typing import Any, Iterable

from .channel import DeviceBackend, DeviceChannel
from .errors import DeviceError
from .policy import RetryPolicy


class DeviceSupervisor:
    def __init__(self, default_policy: RetryPolicy | None = None):
        self.default_policy = default_policy or RetryPolicy()
        self._channels: dict[str, DeviceChannel] = {}

    def add(
        self,
        channel_id: str,
        backend: DeviceBackend,
        policy: RetryPolicy | None = None,
    ) -> DeviceChannel:
        if channel_id in self._channels:
            raise DeviceError(f"channel already registered: {channel_id!r}")
        ch = DeviceChannel(channel_id, backend, policy or self.default_policy)
        self._channels[channel_id] = ch
        return ch

    def get(self, channel_id: str) -> DeviceChannel:
        try:
            return self._channels[channel_id]
        except KeyError as e:
            raise DeviceError(f"unknown channel: {channel_id!r}") from e

    def has(self, channel_id: str) -> bool:
        return channel_id in self._channels

    @property
    def channel_ids(self) -> list[str]:
        return list(self._channels.keys())

    async def open_all(self) -> None:
        await asyncio.gather(*(ch.ensure_open() for ch in self._channels.values()))

    async def close_all(self) -> None:
        # Close sequentially to avoid USB hub storms on dual CDC heads.
        for ch in self._channels.values():
            await ch.close()

    async def call(self, channel_id: str, op: str, **kwargs: Any) -> Any:
        return await self.get(channel_id).call(op, **kwargs)

    async def ping(self, channel_id: str) -> Any:
        return await self.call(channel_id, "ping")

    async def map_parallel(
        self,
        requests: Iterable[tuple[str, str, dict]],
    ) -> list[Any]:
        """
        Run several (channel_id, op, kwargs) concurrently.

        Same channel appearing twice is still serialized by that channel's lock;
        different channels (A∥B∥ocean) run in true parallel.
        """
        reqs = list(requests)

        async def _one(cid: str, op: str, kw: dict) -> Any:
            return await self.call(cid, op, **(kw or {}))

        return list(await asyncio.gather(*(_one(c, o, kw) for c, o, kw in reqs)))

    def stats(self) -> dict[str, dict]:
        return {cid: dict(ch.stats) for cid, ch in self._channels.items()}
