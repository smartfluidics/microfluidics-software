# -*- coding: utf-8 -*-
"""
Wire DeviceSupervisor under MF._link and Ocean entrypoints.

Honest scope:
  - MF: every link read/write goes through channel retry/reconnect.
  - Ocean: on_acquire (async campaign) via channel; preview_spectrum (Tk/sync)
    via sync retry loop — NOT fake asyncio from a worker thread.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from device_supervisor import DeviceSupervisor, RetryPolicy
from device_supervisor.channel import DeviceChannel
from device_supervisor.transient import is_transient

from .live_backends import LiveLinkBackend, LiveOceanBackend

_LINK_OPS = (
    "write_registers",
    "write_coils",
    "read_holding_registers",
    "read_coils",
    "read_discrete_inputs",
)

_INSTALL_ATTR = "_supervised_install"


def install_mf_supervision(
    mf: Any,
    channel_id: str,
    supervisor: DeviceSupervisor,
    *,
    policy: RetryPolicy | None = None,
) -> DeviceChannel:
    """Wrap ``mf._link`` Modbus I/O. Call after connect. Idempotent."""
    prev = getattr(mf, _INSTALL_ATTR, None)
    if prev is not None:
        cid = prev["channel_id"]
        if supervisor.has(cid):
            return supervisor.get(cid)
        # Stale mark without channel — fall through and re-wrap.

    com = str(getattr(mf, "com", "") or "")
    if not com or com == "none":
        raise RuntimeError(f"install_mf_supervision({channel_id}): MF not connected")

    link = getattr(mf, "_link", None)
    if link is None:
        raise RuntimeError(f"MF {channel_id}: no _link")

    originals: dict[str, Callable] = {}
    for name in _LINK_OPS:
        fn = getattr(link, name, None)
        if fn is not None:
            originals[name] = fn
    if not originals:
        raise RuntimeError(f"MF {channel_id}: link has no Modbus methods")

    pol = policy or RetryPolicy()
    backend = LiveLinkBackend(mf, channel_id, saved_com=com)
    backend.bind_originals(originals)
    if supervisor.has(channel_id):
        ch = supervisor.get(channel_id)
        ch.backend = backend  # type: ignore[attr-defined]
        ch.policy = pol
    else:
        ch = supervisor.add(channel_id, backend, policy=pol)

    def _wrap(op_name: str, orig: Callable) -> Callable:
        async def supervised(*args, **kwargs):
            async def _invoke():
                return await orig(*args, **kwargs)

            return await ch.run(_invoke)

        supervised.__name__ = f"supervised_link_{op_name}"
        return supervised

    for name, orig in originals.items():
        setattr(link, name, _wrap(name, orig))

    setattr(
        mf,
        _INSTALL_ATTR,
        {
            "channel_id": channel_id,
            "originals": originals,
            "link": link,
            "backend": backend,
        },
    )
    return ch


def _sync_retry(fn: Callable[[], Any], policy: RetryPolicy, *, recover: Callable[[], None] | None = None) -> Any:
    """Sync retry for Tk / worker-thread Ocean calls (no asyncio loop required)."""
    attempts = max(1, int(policy.max_attempts))
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            last = e
            if not is_transient(e) or attempt >= attempts:
                raise
            if recover is not None:
                try:
                    recover()
                except Exception:
                    pass
            if policy.settle_s > 0:
                time.sleep(float(policy.settle_s))
    raise last  # type: ignore[misc]


def install_ocean_supervision(
    ocean: Any,
    supervisor: DeviceSupervisor,
    *,
    channel_id: str = "ocean",
    policy: RetryPolicy | None = None,
) -> DeviceChannel:
    """Wrap on_acquire (async) + preview_spectrum (sync retry). Idempotent."""
    prev = getattr(ocean, _INSTALL_ATTR, None)
    if prev is not None:
        cid = prev["channel_id"]
        if supervisor.has(cid):
            return supervisor.get(cid)

    pol = policy or RetryPolicy()
    originals: dict[str, Callable] = {}
    for name in ("on_acquire", "run_acquire_session", "preview_spectrum"):
        fn = getattr(ocean, name, None)
        if fn is not None:
            originals[name] = fn

    backend = LiveOceanBackend(ocean, channel_id)
    bind: dict[str, Callable] = {}
    if "on_acquire" in originals:
        bind["acquire"] = originals["on_acquire"]
    if "preview_spectrum" in originals:
        bind["snap"] = originals["preview_spectrum"]
    backend.bind_originals(bind)

    if supervisor.has(channel_id):
        ch = supervisor.get(channel_id)
        ch.backend = backend  # type: ignore[attr-defined]
        ch.policy = pol
    else:
        ch = supervisor.add(channel_id, backend, policy=pol)

    def _usb_recover() -> None:
        close = getattr(ocean, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    if "on_acquire" in originals:
        orig = originals["on_acquire"]

        async def supervised_on_acquire(ctx):
            async def _invoke():
                res = orig(ctx)
                if hasattr(res, "__await__"):
                    return await res
                return res

            return await ch.run(_invoke)

        ocean.on_acquire = supervised_on_acquire  # type: ignore[method-assign]

    if "preview_spectrum" in originals:
        orig_prev = originals["preview_spectrum"]

        def supervised_preview(*, timeout_s: float = 20.0):
            # Status window calls this from a sync context — sync retry only.
            return _sync_retry(
                lambda: orig_prev(timeout_s=timeout_s),
                pol,
                recover=_usb_recover,
            )

        ocean.preview_spectrum = supervised_preview  # type: ignore[method-assign]

    setattr(
        ocean,
        _INSTALL_ATTR,
        {"channel_id": channel_id, "originals": originals, "backend": backend},
    )
    return ch


def uninstall_mf(mf: Any) -> None:
    meta = getattr(mf, _INSTALL_ATTR, None)
    if not meta:
        return
    link = meta.get("link") or getattr(mf, "_link", None)
    if link is not None:
        for name, orig in meta["originals"].items():
            setattr(link, name, orig)
    delattr(mf, _INSTALL_ATTR)


def uninstall_ocean(ocean: Any) -> None:
    meta = getattr(ocean, _INSTALL_ATTR, None)
    if not meta:
        return
    for name, orig in meta["originals"].items():
        setattr(ocean, name, orig)
    delattr(ocean, _INSTALL_ATTR)


def uninstall_all(*objs: Any) -> None:
    for obj in objs:
        if obj is None:
            continue
        meta = getattr(obj, _INSTALL_ATTR, None)
        if meta and meta.get("link") is not None:
            uninstall_mf(obj)
        elif meta is not None:
            uninstall_ocean(obj)
        elif getattr(obj, "_link", None) is not None:
            uninstall_mf(obj)
        else:
            uninstall_ocean(obj)
