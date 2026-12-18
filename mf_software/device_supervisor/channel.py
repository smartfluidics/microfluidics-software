# -*- coding: utf-8 -*-
"""One physical device channel: exclusive queue + reconnect/retry policy."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

from .errors import PermanentDeviceError
from .policy import RetryPolicy
from .transient import is_transient


@runtime_checkable
class DeviceBackend(Protocol):
    name: str

    async def open(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> Any: ...
    async def execute(self, op: str, **kwargs: Any) -> Any: ...


class DeviceChannel:
    def __init__(
        self,
        channel_id: str,
        backend: DeviceBackend,
        policy: RetryPolicy | None = None,
    ):
        self.channel_id = channel_id
        self.backend = backend
        self.policy = policy or RetryPolicy()
        self._lock = asyncio.Lock()
        self._opened = False
        self.stats = {
            "calls": 0,
            "retries": 0,
            "reconnects": 0,
            "failures": 0,
        }

    @property
    def opened(self) -> bool:
        return self._opened

    async def ensure_open(self) -> None:
        async with self._lock:
            await self._ensure_open_unlocked()

    async def _ensure_open_unlocked(self) -> None:
        if self._opened:
            return
        await self.backend.open()
        self._opened = True

    async def close(self) -> None:
        async with self._lock:
            if not self._opened:
                return
            try:
                await self.backend.close()
            finally:
                self._opened = False

    async def _reconnect_unlocked(self) -> None:
        try:
            await self.backend.close()
        except Exception:
            pass
        self._opened = False
        settle = float(self.policy.settle_s)
        if settle > 0:
            await asyncio.sleep(settle)
        await self.backend.open()
        self._opened = True
        self.stats["reconnects"] += 1

    async def call(self, op: str, **kwargs: Any) -> Any:
        """
        Run ``backend.execute(op, **kwargs)`` exclusively on this channel.

        Transient failures → optional reconnect + retry per ``RetryPolicy``.
        Callers must enter the channel *before* taking any lower-level MF lock
        (the live wire layer guarantees this).
        """
        async with self._lock:
            self.stats["calls"] += 1
            await self._ensure_open_unlocked()
            last_exc: BaseException | None = None
            attempts = max(1, int(self.policy.max_attempts))
            for attempt in range(1, attempts + 1):
                try:
                    if op == "ping":
                        return await self.backend.ping()
                    if op == "__run__":
                        fn: Callable[[], Awaitable[Any]] = kwargs["fn"]
                        return await fn()
                    return await self.backend.execute(op, **kwargs)
                except Exception as e:
                    if not is_transient(e):
                        self.stats["failures"] += 1
                        raise
                    last_exc = e
                    if attempt >= attempts or not self.policy.reconnect_on_transient:
                        break
                    self.stats["retries"] += 1
                    try:
                        await self._reconnect_unlocked()
                    except Exception as re:
                        last_exc = re
                        if (not is_transient(re)) or attempt >= attempts:
                            self.stats["failures"] += 1
                            raise PermanentDeviceError(
                                f"channel {self.channel_id!r} reconnect failed "
                                f"after {op!r}: {re}"
                            ) from re
            self.stats["failures"] += 1
            raise PermanentDeviceError(
                f"channel {self.channel_id!r} op={op!r} failed after "
                f"{attempts} attempt(s): {last_exc}"
            ) from last_exc

    async def run(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        """Run an async callable under the channel lock + retry policy."""
        return await self.call("__run__", fn=fn)
