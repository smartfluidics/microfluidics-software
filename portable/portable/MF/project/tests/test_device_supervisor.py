# -*- coding: utf-8 -*-
"""Unit tests for device_supervisor (no hardware)."""
from __future__ import annotations
import asyncio, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from device_supervisor import Devices, RetryPolicy, PermanentDeviceError
from device_supervisor.backends import MockModbusBackend, MockOceanBackend
from device_supervisor.supervisor import DeviceSupervisor

class SupervisorCoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_channel_serialized(self):
        dev = Devices.mock_lab(policy=RetryPolicy(max_attempts=1, settle_s=0.0))
        await dev.open()
        t0 = time.perf_counter()
        await asyncio.gather(dev.call('A','hold',seconds=0.08), dev.call('A','hold',seconds=0.08))
        self.assertGreaterEqual(time.perf_counter()-t0, 0.12)
        await dev.close()

    async def test_different_channels_parallel(self):
        async with Devices.mock_lab(policy=RetryPolicy(max_attempts=1, settle_s=0.0)) as dev:
            t0 = time.perf_counter()
            await dev.map_parallel([('A','hold',{'seconds':0.08}),('B','hold',{'seconds':0.08})])
            self.assertLess(time.perf_counter()-t0, 0.14)

    async def test_transient_reconnect_then_ok(self):
        pol = RetryPolicy(max_attempts=3, settle_s=0.01)
        sup = DeviceSupervisor(pol)
        b = MockModbusBackend('B'); b.fail_transient_n = 1
        sup.add('B', b); await sup.open_all()
        out = await sup.call('B','write_registers', address=10, values=[1,2,3])
        self.assertTrue(out['ok'])
        self.assertEqual(sup.stats()['B']['retries'], 1)
        self.assertEqual(sup.stats()['B']['reconnects'], 1)
        await sup.close_all()

    async def test_retries_exhausted(self):
        pol = RetryPolicy(max_attempts=2, settle_s=0.0)
        sup = DeviceSupervisor(pol)
        b = MockModbusBackend('B'); b.fail_transient_n = 5
        sup.add('B', b); await sup.open_all()
        with self.assertRaises(PermanentDeviceError):
            await sup.call('B','write_coils', pumps=[0], state=0)
        await sup.close_all()

    async def test_ocean_busy_recovers(self):
        pol = RetryPolicy(max_attempts=3, settle_s=0.01)
        sup = DeviceSupervisor(pol)
        ocean = MockOceanBackend(); ocean.busy_n = 1
        sup.add('ocean', ocean); await sup.open_all()
        out = await sup.call('ocean','acquire', n_scans=4, path='x.txt')
        self.assertEqual(out['frames'], 4)
        self.assertEqual(sup.stats()['ocean']['retries'], 1)
        await sup.close_all()

    async def test_status_and_dose_share_queue(self):
        async with Devices.mock_lab(policy=RetryPolicy(max_attempts=1, settle_s=0.0)) as dev:
            order = []
            async def dose():
                order.append('dose_start')
                await dev.call('A','hold', seconds=0.06)
                order.append('dose_end')
            async def status():
                await asyncio.sleep(0.01)
                await dev.call('A','status')
                order.append('status_done')
            await asyncio.gather(dose(), status())
            self.assertEqual(order[-2:], ['dose_end','status_done'])

    async def test_value_error_not_retried(self):
        pol = RetryPolicy(max_attempts=3, settle_s=0.0)
        sup = DeviceSupervisor(pol)
        b = MockModbusBackend('A')
        sup.add('A', b); await sup.open_all()
        with self.assertRaises(ValueError):
            await sup.call('A', 'no_such_op')
        self.assertEqual(sup.stats()['A']['retries'], 0)
        await sup.close_all()

    async def test_unknown_channel(self):
        async with Devices.mock_lab() as dev:
            with self.assertRaises(Exception):
                await dev.call('Z','status')

if __name__ == '__main__':
    unittest.main()
