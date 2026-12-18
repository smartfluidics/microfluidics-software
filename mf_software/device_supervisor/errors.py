# -*- coding: utf-8 -*-
from __future__ import annotations


class DeviceError(RuntimeError):
    """Base error for DeviceSupervisor."""


class TransientDeviceError(DeviceError):
    """Timeout / busy / no Modbus response — worth reconnect + retry."""


class DeviceBusyError(TransientDeviceError):
    """Device handle busy (Ocean FLAMEX, COM lock)."""


class PermanentDeviceError(DeviceError):
    """Retries exhausted or non-recoverable failure."""
