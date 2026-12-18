# -*- coding: utf-8 -*-
"""Classify exceptions as transient (retryable) vs permanent."""

from __future__ import annotations

from .errors import TransientDeviceError

_TRANSIENT_TYPE_NAMES = frozenset(
    {
        "ModbusIOException",
        "ModbusIOException",  # pymodbus
        "ConnectionException",
        "SerialException",
        "TimeoutError",
        "asyncio.TimeoutError",
        "DeviceBusyError",
        "TransientDeviceError",
    }
)

_TRANSIENT_NEEDLES = (
    "no response received",
    "no response",
    "data transfer",
    "timed out",
    "timeout",
    "closing connection",
    "port is busy",
    "access is denied",
    "could not open port",
    "flamex",
    "busy",
)


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, TransientDeviceError):
        return True
    name = type(exc).__name__
    qual = f"{type(exc).__module__}.{name}"
    if name in _TRANSIENT_TYPE_NAMES or qual in _TRANSIENT_TYPE_NAMES:
        return True
    # Avoid treating programming errors as transient.
    if isinstance(exc, (TypeError, ValueError, AttributeError, KeyError, AssertionError)):
        return False
    msg = str(exc).lower()
    return any(n in msg for n in _TRANSIENT_NEEDLES)
