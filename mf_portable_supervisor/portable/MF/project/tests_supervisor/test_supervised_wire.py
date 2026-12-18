# -*- coding: utf-8 -*-
"""Unit tests: wire layer + supervisor (no hardware)."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

STACK = Path(__file__).resolve().parents[1]
PARENT = STACK.parent
sys.path.insert(0, str(STACK))
sys.path.insert(0, str(PARENT))

from device_supervisor import DeviceSupervisor, PermanentDeviceError, RetryPolicy
from device_supervisor.backends import MockModbusBackend
from supervised.wire import install_mf_supervision, uninstall_mf


class FakeLink:
    def __init__(self):
        self.connected = True
        self.calls = []
        self.fail_n = 0

    async def open(self, com):
        self.connected = True

    async def close(self):
        self.connected = False

    def flush_rx(self):
        pass

    async def write_coils(self, address=None, values=None, device_id=1, **kw):
        self.calls.append(("write_coils", address, values))
        if self.fail_n > 0:
            self.fail_n -= 1
            raise ConnectionError("No response received after 3 retries")
        return MagicMock()

    async def write_registers(self, address=None, values=None, device_id=1, **kw):
        self.calls.append(("write_registers", address, values))
        if self.fail_n > 0:
            self.fail_n -= 1
            raise ConnectionError("No response received after 3 retries")
        return MagicMock()

    async def read_holding_registers(self, address=None, count=None, device_id=1, **kw):
        return MagicMock(registers=[0, 0])


class FakeMF:
    def __init__(self, com="COM12"):
        self.com = com
        self.connected = True
        self._link = FakeLink()

    async def connect(self, *a, **k):
        self.connected = True
        self._link.connected = True
        self.com = a[0] if a else self.com


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def test_link_wrap_retries_transient(self):
        mf = FakeMF("COM99")
        mf._link.fail_n = 1
        sup = DeviceSupervisor(RetryPolicy(max_attempts=3, settle_s=0.01))
        install_mf_supervision(mf, "B", sup)
        await mf._link.write_registers(address=1, values=[1, 2], device_id=1)
        st = sup.stats()["B"]
        self.assertEqual(st["retries"], 1)
        self.assertEqual(st["reconnects"], 1)
        self.assertGreaterEqual(len(mf._link.calls), 1)
        uninstall_mf(mf)

    async def test_positional_args_ok(self):
        mf = FakeMF()
        sup = DeviceSupervisor(RetryPolicy(max_attempts=1, settle_s=0.0))
        install_mf_supervision(mf, "A", sup)
        await mf._link.write_coils(0, [True, False], device_id=1)
        self.assertEqual(mf._link.calls[-1][0], "write_coils")
        uninstall_mf(mf)

    async def test_exhausted(self):
        mf = FakeMF()
        mf._link.fail_n = 5
        sup = DeviceSupervisor(RetryPolicy(max_attempts=2, settle_s=0.0))
        install_mf_supervision(mf, "B", sup)
        with self.assertRaises(PermanentDeviceError):
            await mf._link.write_coils(address=0, values=[1], device_id=1)
        uninstall_mf(mf)

    async def test_idempotent_install(self):
        mf = FakeMF()
        sup = DeviceSupervisor(RetryPolicy(max_attempts=1, settle_s=0.0))
        ch1 = install_mf_supervision(mf, "A", sup)
        ch2 = install_mf_supervision(mf, "A", sup)
        self.assertIs(ch1, ch2)
        uninstall_mf(mf)


class CoreRegression(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_a_b(self):
        from device_supervisor import Devices
        import time

        async with Devices.mock_lab(policy=RetryPolicy(max_attempts=1, settle_s=0.0)) as dev:
            t0 = time.perf_counter()
            await dev.map_parallel(
                [("A", "hold", {"seconds": 0.07}), ("B", "hold", {"seconds": 0.07})]
            )
            self.assertLess(time.perf_counter() - t0, 0.12)


if __name__ == "__main__":
    unittest.main()
