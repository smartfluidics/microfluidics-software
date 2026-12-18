# -*- coding: utf-8 -*-
"""
Dry-run tests for helper.py (stage 1).
Compares Modbus packet preparation with installed smart_pump.
No hardware required.
"""
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import helper
from helper import MF, PumpDevice, ScheduleRunner, load_config, pack_int32_hi_lo
import pandas as pd

try:
    from smart_pump.pumps import PumpDevice as SpPumpDevice
    from smart_pump.syringe_config import ConfigReader

    HAS_SMART_PUMP = True
except Exception:
    HAS_SMART_PUMP = False


CONFIG = ROOT / "sample_config.yml"


class StatusFormatTests(unittest.IsolatedAsyncioTestCase):
    def test_format_status_compact(self):
        dev = PumpDevice(load_config(CONFIG))
        dev.syringes[0].Name = "TEOS"
        dev.syringes[0].Speed = 100.0
        dev.syringes[0].VolumeWork = 5000.0
        dev.syringes[0].MotorWork = 1
        text = dev.format_status([0] * 8)
        self.assertIn("TEOS", text)
        self.assertIn("Vnow", text)
        self.assertIn("ON", text)
        self.assertNotIn("насос       :|", text)

    async def test_status_not_connected(self):
        mf = MF(CONFIG)
        s = await mf.status()
        self.assertIn("not connected", s)

    def test_status_window_import(self):
        import status_window
        self.assertTrue(callable(status_window.open_status_window))
        # regression: asyncio must be imported (was NameError)
        import inspect
        src = inspect.getsource(status_window)
        self.assertIn("import asyncio", src)

    def test_printer_mark_origin_no_move_commands_in_doc(self):
        import inspect
        src = inspect.getsource(helper.Printer3DClient.mark_origin)
        self.assertIn("set_local_origin_here", src)
        src2 = inspect.getsource(helper.Printer3DClient.set_local_origin_here)
        self.assertIn("G92", src2)
        self.assertNotIn("G1", src2)
        self.assertNotIn("G4", src2)


class ConfigAndNamesTests(unittest.TestCase):
    def test_load_config(self):
        cfg = load_config(CONFIG)
        self.assertEqual(len(cfg["channels"]), 8)

    def test_default_names(self):
        mf = MF(CONFIG)
        names = [s.Name for s in mf.device.syringes]
        self.assertEqual(names, [str(i) for i in range(8)])

    def test_optional_names_dict(self):
        mf = MF(CONFIG, names={0: "TEOS", 2: "Ascor"})
        self.assertEqual(mf.device.syringes[0].Name, "TEOS")
        self.assertEqual(mf.device.syringes[1].Name, "1")
        self.assertEqual(mf.device.syringes[2].Name, "Ascor")

    def test_optional_names_list(self):
        mf = MF(CONFIG, names=["a", "b"])
        self.assertEqual(mf.device.syringes[0].Name, "a")
        self.assertEqual(mf.device.syringes[1].Name, "b")

    def test_not_connected_after_init(self):
        mf = MF(CONFIG)
        self.assertFalse(mf.connected)
        self.assertEqual(mf.com, "none")


@unittest.skipUnless(HAS_SMART_PUMP, "smart_pump not installed")
class PacketParityTests(unittest.TestCase):
    """helper.PumpDevice packets must match smart_pump.PumpDevice."""

    @classmethod
    def setUpClass(cls):
        cfg = load_config(CONFIG)
        cls.cfg = cfg
        cls.help_dev = PumpDevice(cfg)
        cls.sp_dev = SpPumpDevice(ConfigReader.read_config(str(CONFIG)))

    def test_volume_tick(self):
        for i in range(8):
            self.assertAlmostEqual(
                self.help_dev.syringes[i].parameters.VolumeTick,
                self.sp_dev.syringes[i].parameters.VolumeTick,
            )
            self.assertEqual(
                self.help_dev.syringes[i].parameters.MaxTick,
                self.sp_dev.syringes[i].parameters.MaxTick,
            )

    def test_prepare_speed_and_volume(self):
        # all speeds > 0: identical to smart_pump (speed 0 behaviour differs on purpose)
        cur = [76800] * 8
        pos = list(range(8))
        speeds = [100.0, 50.0, 25.0, 10.0, 5.0, 1.0, 200.0, 333.3]
        vols = [9000.0, 8000.0, 7000.0, 6000.0, 5000.0, 4000.0, 3000.0, 2000.0]
        a = self.help_dev.PrepareSetSpeedAndVolumeToMove(cur, pos, speeds, vols)
        b = self.sp_dev.PrepareSetSpeedAndVolumeToMove(list(cur), list(pos), list(speeds), list(vols))
        self.assertEqual(a, b)

        a = self.help_dev.PrepareSetSpeedAndVolumeToMove(cur, [0, 1, 2], [100.0, 50.0, 25.0], [9000.0, 8000.0, 7000.0])
        b = self.sp_dev.PrepareSetSpeedAndVolumeToMove(list(cur), [0, 1, 2], [100.0, 50.0, 25.0], [9000.0, 8000.0, 7000.0])
        self.assertEqual(a, b)

    def test_prepare_valve_one(self):
        a = self.help_dev.PrepareValveChangeOne(3, 1)
        b = self.sp_dev.PrepareValveChangeOne(3, 1)
        self.assertEqual(a, b)

    def test_prepare_start_stop(self):
        self.assertEqual(
            self.help_dev.PrepareStart([0, 1]),
            self.sp_dev.PrepareStart([0, 1]),
        )
        self.assertEqual(
            self.help_dev.PrepareStop([0, 1]),
            self.sp_dev.PrepareStop([0, 1]),
        )

    def test_prepare_valve_manual(self):
        self.assertEqual(
            self.help_dev.PrepareValveSetManual(1),
            self.sp_dev.PrepareValveSetManual(1),
        )


class ZeroSpeedTests(unittest.TestCase):
    """speed 0 must never become interval 0 (= max speed) and must not move the pump."""

    def _regs(self, packets, base):
        for _, addr, vals in packets:
            if addr == base:
                return helper.unpack_int32_hi_lo(vals)
        raise AssertionError(f"no packet for {base}")

    def test_fresh_device_never_sends_interval_zero(self):
        dev = PumpDevice(load_config(CONFIG))
        cur = [1000 * (i + 1) for i in range(8)]
        pk = dev.PrepareSetSpeedAndVolumeToMove(cur, [0], [100.0], [500.0])
        intervals = self._regs(pk, helper.AO_SPEED_FORW_BASE)
        self.assertNotIn(0, intervals)
        self.assertEqual(intervals[1:], [helper.SLOWEST_INTERVAL_US] * 7)

    def test_zero_speed_pump_stays_and_keeps_speed(self):
        dev = PumpDevice(load_config(CONFIG))
        cur = [1000 * (i + 1) for i in range(8)]
        dev.PrepareSetSpeedAndVolumeToMove(cur, [0, 1], [100.0, 50.0], [500.0, 600.0])
        prev_interval = dev.syringes[1].SpeedToInterval(50.0)

        pk = dev.PrepareSetSpeedAndVolumeToMove(cur, [0, 1], [100.0, 0.0], [500.0, 9999.0])
        targets = self._regs(pk, helper.AO_POS_FOLLOW_BASE)
        intervals = self._regs(pk, helper.AO_SPEED_FORW_BASE)
        self.assertEqual(targets[1], cur[1])
        self.assertEqual(intervals[1], prev_interval)
        self.assertEqual(dev.syringes[1].Speed, 50.0)
        self.assertEqual(targets[0], dev.convertVolumeToTiks(0, 500.0))

    def test_set_speed_zero_is_slowest(self):
        dev = PumpDevice(load_config(CONFIG))
        pk = dev.PrepareSetSpeed([2], [0])
        intervals = self._regs(pk, helper.AO_SPEED_FORW_BASE)
        self.assertEqual(intervals[2], helper.SLOWEST_INTERVAL_US)

    def test_negative_speed_is_abs(self):
        dev = PumpDevice(load_config(CONFIG))
        cur = [0] * 8
        pk_neg = dev.PrepareSetSpeedAndVolumeToMove(cur, [3], [-40.0], [100.0])
        pk_pos = PumpDevice(load_config(CONFIG)).PrepareSetSpeedAndVolumeToMove(cur, [3], [40.0], [100.0])
        self.assertEqual(pk_neg, pk_pos)


class MoveTests(unittest.IsolatedAsyncioTestCase):
    CUR = [1000 * (i + 1) for i in range(8)]

    def _dev(self):
        return PumpDevice(load_config(CONFIG))

    def _split(self, packets):
        self.assertEqual(
            [addr for _, addr, _ in packets],
            [helper.AO_SPEED_BACK_BASE, helper.AO_SPEED_FORW_BASE, helper.AO_POS_FOLLOW_BASE],
        )
        back, forw, tgt = (helper.unpack_int32_hi_lo(regs) for _, _, regs in packets)
        return back, forw, tgt

    def test_single_write_layout(self):
        dev = self._dev()
        one, _ = dev.PrepareMove(self.CUR, [("all", 100, 5000)], single_write=True)
        three, _ = self._dev().PrepareMove(self.CUR, [("all", 100, 5000)])
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0][1], helper.AO_SPEED_BACK_BASE)
        self.assertEqual(one[0][2], three[0][2] + three[1][2] + three[2][2])

    def test_all_same(self):
        dev = self._dev()
        pk, targets = dev.PrepareMove(self.CUR, [("all", 100, 5000)])
        back, forw, tgt = self._split(pk)
        t = dev.convertVolumeToTiks(0, 5000)
        self.assertEqual(tgt, [t] * 8)
        self.assertEqual(back, forw)
        self.assertEqual(forw, [dev.syringes[0].SpeedToInterval(100)] * 8)
        self.assertEqual(sorted(targets), list(range(8)))

    def test_all_matches_old_api(self):
        a, _ = self._dev().PrepareMove(self.CUR, [("all", 100, 5000)], single_write=False)
        b = self._dev().PrepareSetSpeedAndVolumeToMove(self.CUR, list(range(8)), [100] * 8, [5000] * 8)
        self.assertEqual(a, b)

    def test_many_groups_and_unlisted_stay(self):
        dev = self._dev()
        pk, _ = dev.PrepareMove(self.CUR, [
            ([0, 1], 100, 5000),
            ([2, 3], 80, 3000),
            (4, 50, 2000),
            ([5], 10, 0),
        ])
        _, forw, tgt = self._split(pk)
        self.assertEqual(tgt[0:2], [dev.convertVolumeToTiks(0, 5000)] * 2)
        self.assertEqual(tgt[2:4], [dev.convertVolumeToTiks(2, 3000)] * 2)
        self.assertEqual(tgt[4], dev.convertVolumeToTiks(4, 2000))
        self.assertEqual(tgt[5], 0)
        self.assertEqual(tgt[6:], self.CUR[6:])
        self.assertEqual(forw[6:], [helper.SLOWEST_INTERVAL_US] * 2)

    def test_eight_single_groups(self):
        dev = self._dev()
        pk, targets = dev.PrepareMove(self.CUR, [(i, 10 + i, 100 * i) for i in range(8)])
        _, forw, _ = self._split(pk)
        self.assertEqual(forw, [dev.syringes[i].SpeedToInterval(10 + i) for i in range(8)])
        self.assertEqual(len(targets), 8)

    def test_zero_speed_stands(self):
        dev = self._dev()
        dev.PrepareMove(self.CUR, [(1, 50, 100)])
        pk, targets = dev.PrepareMove(self.CUR, [(0, 50, 0), (1, 0, 10000)])
        _, forw, tgt = self._split(pk)
        self.assertEqual(tgt[1], self.CUR[1])
        self.assertEqual(forw[1], dev.syringes[1].SpeedToInterval(50))
        self.assertNotEqual(forw[1], 0)
        self.assertEqual(tgt[0], 0)
        self.assertAlmostEqual(targets[1], dev.convertTiksToVolume(1, self.CUR[1]))

    def test_zero_speed_never_interval_zero(self):
        dev = self._dev()
        pk, _ = dev.PrepareMove(self.CUR, [("all", 0, 0)])
        _, forw, tgt = self._split(pk)
        self.assertEqual(tgt, self.CUR)
        self.assertNotIn(0, forw)

    def test_zero_speed_still_counts_for_duplicates(self):
        with self.assertRaises(helper.MFError):
            self._dev().PrepareMove(self.CUR, [(1, 0, 0), (1, 50, 100)])

    def test_unlisted_keeps_previous_speed(self):
        dev = self._dev()
        dev.PrepareMove(self.CUR, [(1, 50, 100)])
        pk, _ = dev.PrepareMove(self.CUR, [(0, 100, 100)])
        _, forw, tgt = self._split(pk)
        self.assertEqual(forw[1], dev.syringes[1].SpeedToInterval(50))
        self.assertEqual(tgt[1], self.CUR[1])

    def test_errors(self):
        bad = [
            [],
            [(0, 100)],
            [(9, 100, 10)],
            [(-1, 100, 10)],
            [(0, -5, 10)],
            [(0, 100, -1)],
            [(0, 100, 10001)],
            [([0, 1], 100, 10), (1, 50, 10)],
            [("all", 100, 10), (0, 50, 10)],
            [("ALL!", 100, 10)],
            [([], 100, 10)],
            [(1.5, 100, 10)],
            [(0, "fast", 10)],
        ]
        for groups in bad:
            dev = self._dev()
            with self.subTest(groups=groups):
                with self.assertRaises(helper.MFError):
                    dev.PrepareMove(self.CUR, groups)
                self.assertEqual([s.Speed for s in dev.syringes], [0] * 8)

    def test_disabled_pump(self):
        cfg = load_config(CONFIG)
        import copy
        cfg = copy.deepcopy(cfg)
        cfg["channels"][7]["disabled"] = True
        dev = PumpDevice(cfg)
        with self.assertRaises(helper.MFError):
            dev.PrepareMove(self.CUR, [(7, 10, 10)])
        pk, targets = dev.PrepareMove(self.CUR, [("all", 10, 10)])
        self.assertNotIn(7, targets)

    async def test_mf_move_three_writes_and_no_motor(self):
        mf = MF(CONFIG)
        mf.GetPositionsMF = AsyncMock(return_value=list(self.CUR))
        mf.write_registers_u16 = AsyncMock(return_value=None)
        mf.write_coils = AsyncMock()
        targets = await mf.move(([0, 1, 2, 3, 4], 100, 5000), ([5, 6, 7], 50, 2000))
        calls = [(c.args[0], len(c.args[1])) for c in mf.write_registers_u16.await_args_list]
        self.assertEqual(calls, [(0, 16), (16, 16), (32, 16)])
        mf.write_coils.assert_not_awaited()
        self.assertEqual(len(targets), 8)

    async def test_mf_move_error_sends_nothing(self):
        mf = MF(CONFIG)
        mf.GetPositionsMF = AsyncMock(return_value=list(self.CUR))
        mf.write_registers_u16 = AsyncMock()
        with self.assertRaises(helper.MFError):
            await mf.move((0, 100, 20000))
        mf.write_registers_u16.assert_not_awaited()

    async def test_mf_move_controller_rejects(self):
        mf = MF(CONFIG)
        mf.GetPositionsMF = AsyncMock(return_value=list(self.CUR))
        rr = MagicMock()
        rr.isError.return_value = True
        mf.write_registers_u16 = AsyncMock(return_value=rr)
        with self.assertRaises(helper.MFError):
            await mf.move(("all", 100, 10))
        self.assertEqual(mf.write_registers_u16.await_count, 1)


class ValveTests(unittest.IsolatedAsyncioTestCase):
    def _dev(self):
        return PumpDevice(load_config(CONFIG))

    def test_default_valves_are_electro(self):
        dev = self._dev()
        self.assertTrue(all(isinstance(v, helper.ElectroValve) for v in dev.valves))

    def test_open_all_same_bytes_as_old(self):
        new = self._dev().PrepareValves(None, opened=True)
        old = self._dev().PrepareValveChange(list(range(8)), [1] * 8)
        self.assertEqual(new, old)
        self.assertEqual(len(new), 1)

    def test_close_some_same_bytes_as_old(self):
        a, b = self._dev(), self._dev()
        a.PrepareValves(None, opened=True)
        b.PrepareValveChange(list(range(8)), [1] * 8)
        self.assertEqual(a.PrepareValves([0, 2, 5], opened=False), b.PrepareValveChange([0, 2, 5], [0, 0, 0]))

    def test_untouched_keep_state(self):
        dev = self._dev()
        dev.PrepareValves([1, 3], opened=True)
        pk = dev.PrepareValves(5, opened=True)
        self.assertEqual(pk[0][2], [False, True, False, True, False, True, False, False])
        self.assertEqual([v.state for v in dev.valves], [None, 1, None, 1, None, 1, None, None])

    def test_old_and_new_share_state(self):
        dev = self._dev()
        dev.PrepareValveChangeOne(4, 1)
        self.assertEqual(dev.valves[4].state, 1)
        pk = dev.PrepareValves(0, opened=True)
        self.assertTrue(pk[0][2][4])

    def test_errors_send_nothing(self):
        for bad in ([], 9, -1, [1, 1], 1.5):
            dev = self._dev()
            with self.subTest(bad=bad):
                with self.assertRaises(helper.MFError):
                    dev.PrepareValves(bad, opened=True)
                self.assertEqual([v.state for v in dev.valves], [None] * 8)

    def test_aigis_placeholder_fails_clearly(self):
        dev = self._dev()
        dev.valves[3] = helper.AigisValve(3)
        with self.assertRaises(NotImplementedError):
            dev.PrepareValves(3, opened=True)
        dev.PrepareValves([0, 1], opened=True)

    def test_custom_subclass_plugs_in(self):
        class ThreeWay(helper.Valve):
            OPEN = "A"
            CLOSE = "C"

            def coils(self, state):
                return {100: state == "A", 101: state == "B"}

        dev = self._dev()
        dev.valves[6] = ThreeWay(6)
        pk = dev.PrepareValves([0, 6], opened=True)
        self.assertEqual(pk[0], (True, helper.COIL_VALVE_STATE_BASE, [True] + [False] * 7))
        self.assertEqual(pk[1:], [(True, 100, [True]), (True, 101, [False])])
        self.assertEqual(dev.valves[6].state, "A")

    async def test_mf_valves_open_one_write(self):
        mf = MF(CONFIG)
        mf.write_coils = AsyncMock()
        await mf.valves_open()
        mf.write_coils.assert_awaited_once_with(helper.COIL_VALVE_STATE_BASE, [True] * 8)
        mf.write_coils.reset_mock()
        await mf.valves_close(3)
        mf.write_coils.assert_awaited_once_with(
            helper.COIL_VALVE_STATE_BASE, [True, True, True, False, True, True, True, True]
        )


class FakeSerial:
    def __init__(self, lines):
        self._lines = list(lines)
        self.written = []
        self.is_open = True

    def readline(self):
        return self._lines.pop(0) if self._lines else b""

    def write(self, data):
        self.written.append(data)

    def flush(self):
        pass

    def reset_input_buffer(self):
        pass

    def reset_output_buffer(self):
        pass

    def close(self):
        self.is_open = False


class PrinterConnectTests(unittest.TestCase):
    def _ports(self, *names):
        return [MagicMock(device=n) for n in names]

    def test_init_does_not_open(self):
        p = helper.Printer3DClient()
        self.assertFalse(p.is_connected())
        self.assertIsNone(p.port_name)

    def test_printer_m114_and_wait_until(self):
        p = helper.Printer3DClient(boot_wait=0)
        ser = FakeSerial(
            [
                b"X:10.00 Y:20.00 Z:0.00 E:0.00 Count X:0 Y:0 Z:0\n",
                b"ok\n",  # get_xyz
                b"ok\n",  # wait_moves
                b"ok\n",  # wait_until -> wait_moves
                b"X:10.00 Y:20.00 Z:0.00 E:0.00\n",
                b"ok\n",  # wait_until -> get_xyz
            ]
        )
        p.ser = ser
        p.port_name = "COM99"
        x, y, z = p.get_xyz()
        self.assertAlmostEqual(x, 10.0)
        self.assertAlmostEqual(y, 20.0)
        self.assertAlmostEqual(z, 0.0)
        p.wait_moves()
        px, py, pz = p.wait_until(x=10, y=20, log=False)
        self.assertAlmostEqual(px, 10.0)

    def test_auto_find_skips_mf_and_non_marlin(self):
        p = helper.Printer3DClient(boot_wait=0)
        opened = []
        marlin = [b"FIRMWARE_NAME:Marlin 2.1 SOURCE_CODE_URL:x\n", b"Cap:EEPROM:1\n", b"ok\n"]

        def fake_open(com):
            opened.append(com)
            return FakeSerial(marlin if com == "COM10" else [])

        mf = MagicMock()
        mf.com = "COM8"
        mf.printer = None
        with patch("helper.serial.tools.list_ports.comports", return_value=self._ports("COM3", "COM8", "COM10")):
            with patch.object(p, "_open_serial", side_effect=fake_open):
                port = p.connect(mf=mf)

        self.assertEqual(port, "COM10")
        self.assertEqual(p.port_name, "COM10")
        self.assertNotIn("COM8", opened)
        self.assertIn("COM3", opened)
        self.assertTrue(p.is_connected())
        helper.Printer3DClient._owners.clear()

    def test_failed_connect_then_retry(self):
        p = helper.Printer3DClient(boot_wait=0)
        with patch("helper.serial.tools.list_ports.comports", return_value=self._ports("COM3")):
            with patch.object(p, "_open_serial", side_effect=lambda com: FakeSerial([])):
                with self.assertRaises(helper.PrinterConnectionError):
                    p.connect()
        self.assertFalse(p.is_connected())

        with patch("helper.serial.tools.list_ports.comports", return_value=self._ports("COM3")):
            with patch.object(p, "_open_serial", side_effect=lambda com: FakeSerial([b"ok\n"])):
                self.assertEqual(p.connect(), "COM3")

    def test_connect_again_does_not_reopen(self):
        p = helper.Printer3DClient(boot_wait=0)
        p.ser = FakeSerial([])
        p.port_name = "COM10"
        with patch.object(p, "_open_serial", side_effect=AssertionError("must not reopen")):
            self.assertEqual(p.connect(), "COM10")

    def test_reclaim_from_mf_attached_printer(self):
        """Jupyter: printer = Printer3DClient(); connect(mf=MF) after previous connect."""
        helper.Printer3DClient._owners.clear()
        old = helper.Printer3DClient(boot_wait=0)
        held = FakeSerial([])
        old.ser = held
        old.port_name = "COM22"
        helper.Printer3DClient._owners["COM22"] = old

        mf = MagicMock()
        mf.com = "COM8"
        mf.printer = old
        mf.attach = MagicMock()

        new = helper.Printer3DClient(boot_wait=0)
        with patch.object(new, "_open_serial", side_effect=AssertionError("must not reopen")):
            port = new.connect(mf=mf)

        self.assertEqual(port, "COM22")
        self.assertTrue(new.is_connected())
        self.assertIs(new.ser, held)
        self.assertIsNone(old.ser)
        self.assertFalse(old.is_connected())
        self.assertIs(helper.Printer3DClient._owners["COM22"], new)
        mf.attach.assert_called()
        helper.Printer3DClient._owners.clear()

    def test_reclaim_busy_port_from_registry(self):
        helper.Printer3DClient._owners.clear()
        old = helper.Printer3DClient(boot_wait=0)
        held = FakeSerial([])
        old.ser = held
        old.port_name = "COM22"
        helper.Printer3DClient._owners["COM22"] = old

        new = helper.Printer3DClient(boot_wait=0)

        with patch("helper.serial.tools.list_ports.comports", return_value=self._ports("COM22")):
            port = new.connect()

        self.assertEqual(port, "COM22")
        self.assertIs(new.ser, held)
        self.assertIsNone(old.ser)
        helper.Printer3DClient._owners.clear()

    def test_coords_xy_default_z_zero(self):
        from mocks import MockMF

        mf = MockMF()

        class P:
            VolumeTick = 10000 / 76800
            maxVolume = 10000
            MaxTick = 76800

        for s in mf.device.syringes:
            s.parameters = P()
        mf.device.convertTiksToVolume = lambda pump, ticks: ticks * (10000 / 76800)
        runner = ScheduleRunner(
            MF=mf,
            printer=None,
            pumps=[0],
            coordinates_file=str(ROOT / "tube_coordinates.json"),
        )
        x, y, z = runner._tube_xyz(runner.tube_coordinates[1])
        self.assertEqual(z, 0.0)
        self.assertIsInstance(x, float)
        self.assertIsInstance(y, float)


class ConnectLogicTests(unittest.IsolatedAsyncioTestCase):
    async def test_connect_retries_clean(self):
        """Failed connect leaves MF disconnected; second attempt can succeed."""
        mf = MF(CONFIG)

        async def fail_probe(com, n_regs=16):
            return False, "no Modbus response"

        with patch.object(mf._link, "probe_is_mf", side_effect=fail_probe):
            with patch.object(
                mf,
                "_candidate_ports",
                return_value=["COM99"],
            ):
                with self.assertRaises(helper.MFConnectionError):
                    await mf.connect()
        self.assertFalse(mf.connected)
        self.assertEqual(mf.com, "none")

        async def ok_probe(com, n_regs=16):
            mf._link.port_name = com
            mf._link.modbus_client = MagicMock()
            mf._link.modbus_client.connected = True
            return True, "ok"

        mf.ValveSetManual = AsyncMock()
        mf.ValveChangeOne = AsyncMock()

        with patch.object(mf._link, "probe_is_mf", side_effect=ok_probe):
            with patch.object(mf, "_candidate_ports", return_value=["COM8"]):
                port = await mf.connect()
        self.assertEqual(port, "COM8")
        self.assertEqual(mf.com, "COM8")
        mf.ValveSetManual.assert_awaited()

    async def test_mf_reclaim_from_previous_link(self):
        """Jupyter: MF = MF(...); await connect() after previous MF still holds COM."""
        helper._ModbusLink._owners.clear()
        old_mf = MF(CONFIG)
        fake = MagicMock()
        fake.connected = True
        old_mf._link.modbus_client = fake
        old_mf._link.port_name = "COM8"
        helper._ModbusLink._owners["COM8"] = old_mf._link
        old_mf.com = "COM8"

        new_mf = MF(CONFIG)
        new_mf.ValveSetManual = AsyncMock()
        new_mf.ValveChangeOne = AsyncMock()

        async def adopt_probe(com, n_regs=16):
            # real probe path: open() should adopt
            await new_mf._link.open(com)
            return True, "ok"

        with patch.object(new_mf._link, "probe_is_mf", side_effect=adopt_probe):
            with patch.object(new_mf, "_candidate_ports", return_value=["COM8"]):
                port = await new_mf.connect()

        self.assertEqual(port, "COM8")
        self.assertIs(new_mf._link.modbus_client, fake)
        self.assertIsNone(old_mf._link.modbus_client)
        self.assertFalse(old_mf._link.connected)
        helper._ModbusLink._owners.clear()

    async def test_exclude_live_printer_owners(self):
        helper.Printer3DClient._owners.clear()
        p = helper.Printer3DClient(boot_wait=0)
        ser = FakeSerial([])
        p.ser = ser
        p.port_name = "COM22"
        helper.Printer3DClient._owners["COM22"] = p

        mf = MF(CONFIG)
        ex = mf._exclude_set(None, None)
        self.assertIn("COM22", ex)
        helper.Printer3DClient._owners.clear()

    async def test_exclude_printer_port(self):
        mf = MF(CONFIG)
        printer = MagicMock()
        printer.port_name = "COM10"

        seen = []

        async def track_probe(com, n_regs=16):
            seen.append(com)
            return False, "no"

        with patch.object(mf._link, "probe_is_mf", side_effect=track_probe):
            with patch(
                "helper.serial.tools.list_ports.comports",
                return_value=[
                    MagicMock(device="COM8", description="x", hwid="", vid=None, pid=None, serial_number=None),
                    MagicMock(device="COM10", description="printer", hwid="", vid=None, pid=None, serial_number=None),
                ],
            ):
                with self.assertRaises(helper.MFConnectionError):
                    await mf.connect(printer=printer)

        self.assertIn("COM8", seen)
        self.assertNotIn("COM10", seen)


class MFHeadsTests(unittest.IsolatedAsyncioTestCase):
    def _fake_ports(self, *rows):
        """rows: (device, serial_number)"""
        out = []
        for device, sn in rows:
            out.append(
                MagicMock(
                    device=device,
                    description="USB Serial",
                    hwid=f"USB VID:PID=1234:5678 SER={sn}",
                    vid=0x1234,
                    pid=0x5678,
                    serial_number=sn,
                )
            )
        return out

    def test_resolve_com_by_serial(self):
        with patch(
            "helper.serial.tools.list_ports.comports",
            return_value=self._fake_ports(("COM5", "SN-AAA"), ("COM6", "SN-BBB")),
        ):
            self.assertEqual(MF.resolve_com_by_serial("SN-BBB"), "COM6")
            with self.assertRaises(helper.MFConnectionError):
                MF.resolve_com_by_serial("MISSING")

    async def test_enroll_second_excludes_first_com(self):
        helper._ModbusLink._owners.clear()
        heads = helper.MFHeads(CONFIG)
        seen_b: list[str] = []

        async def ok_probe_factory(mf, com_ok):
            async def ok_probe(com, n_regs=16):
                if com != com_ok:
                    return False, "not mf"
                mf._link.port_name = com
                mf._link.modbus_client = MagicMock()
                mf._link.modbus_client.connected = True
                helper._ModbusLink._owners[com] = mf._link
                return True, "ok"

            return ok_probe

        # enroll A on COM5
        mf_a = heads._ensure_mf("A")
        mf_a.ValveSetManual = AsyncMock()
        mf_a.ValveChangeOne = AsyncMock()
        with patch.object(mf_a._link, "probe_is_mf", side_effect=await ok_probe_factory(mf_a, "COM5")):
            with patch.object(mf_a, "_candidate_ports", return_value=["COM5"]):
                with patch(
                    "helper.serial.tools.list_ports.comports",
                    return_value=self._fake_ports(("COM5", "SN-A")),
                ):
                    await heads.enroll("A")
        self.assertEqual(heads["A"].com, "COM5")
        self.assertEqual(heads._roles["A"]["serial_number"], "SN-A")

        # enroll B — must not probe COM5
        mf_b = heads._ensure_mf("B")
        mf_b.ValveSetManual = AsyncMock()
        mf_b.ValveChangeOne = AsyncMock()

        async def track_probe(com, n_regs=16):
            seen_b.append(com)
            if com == "COM6":
                mf_b._link.port_name = com
                mf_b._link.modbus_client = MagicMock()
                mf_b._link.modbus_client.connected = True
                helper._ModbusLink._owners[com] = mf_b._link
                return True, "ok"
            return False, "skip"

        with patch.object(mf_b._link, "probe_is_mf", side_effect=track_probe):
            with patch(
                "helper.serial.tools.list_ports.comports",
                return_value=self._fake_ports(("COM5", "SN-A"), ("COM6", "SN-B")),
            ):
                await heads.enroll("B")

        self.assertEqual(heads["B"].com, "COM6")
        self.assertNotIn("COM5", seen_b)
        self.assertIn("COM6", seen_b)

        # persist + reload mapping
        path = ROOT / "_tmp_mf_heads_test.json"
        heads.save(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["heads"]["A"]["serial_number"], "SN-A")
        self.assertEqual(data["heads"]["B"]["com"], "COM6")
        path.unlink(missing_ok=True)
        helper._ModbusLink._owners.clear()

    async def test_connect_saved_prefers_serial(self):
        helper._ModbusLink._owners.clear()
        path = ROOT / "_tmp_mf_heads_test2.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "heads": {
                        "A": {"role": "A", "com": "COM99", "serial_number": "SN-A"},
                        "B": {"role": "B", "com": "COM98", "serial_number": "SN-B"},
                    },
                }
            ),
            encoding="utf-8",
        )
        heads = helper.MFHeads(CONFIG)

        async def fake_connect_by_serial(self, serial_number, **kwargs):
            com = "COM5" if serial_number == "SN-A" else "COM6"
            self.com = com
            self._link.port_name = com
            self._link.modbus_client = MagicMock()
            self._link.modbus_client.connected = True
            return com

        with patch.object(helper.MF, "connect_by_serial", fake_connect_by_serial):
            with patch(
                "helper.serial.tools.list_ports.comports",
                return_value=self._fake_ports(("COM5", "SN-A"), ("COM6", "SN-B")),
            ):
                await heads.connect_saved(path)

        self.assertEqual(heads["A"].com, "COM5")
        self.assertEqual(heads["B"].com, "COM6")
        path.unlink(missing_ok=True)
        helper._ModbusLink._owners.clear()


class ScheduleRunnerSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_load_table_csv(self):
        from mocks import MockMF, MockPrinter

        mf = MockMF()
        # mock device.syringes VolumeTick like real
        class P:
            VolumeTick = 10000 / 76800
            maxVolume = 10000
            MaxTick = 76800

        for s in mf.device.syringes:
            s.parameters = P()

        # add convertTiksToVolume for v3.1 path
        mf.device.convertTiksToVolume = lambda pump, ticks: ticks * (10000 / 76800)
        mf.device.convertVolumeToTiks = lambda pump, vol: round(vol / (10000 / 76800))

        runner = ScheduleRunner(
            MF=mf,
            printer=MockPrinter(),
            pumps=[0, 1, 2],
            tick_sleep=0.001,
            coordinates_file=str(ROOT / "tube_coordinates.json"),
        )
        runner.PRE_PUMP_DELAY = 0
        runner.XY_SETTLE_DELAY = 0
        runner.Z_SETTLE_DELAY = 0
        runner.fill_poll_s = 0.001
        runner.load(str(ROOT / "table.csv"))
        self.assertGreater(runner.sch_len, 0)
        self.assertEqual(runner.pumps, list(range(8)))
        self.assertIn("time", runner.sch.columns)
        self.assertIn("_set_valves_work", dir(runner))


class SchedulePrefillBeforeDoseTests(unittest.IsolatedAsyncioTestCase):
    """Refill when syringe cannot cover the remaining row volume, before dispense."""

    def _make_runner(self):
        from mocks import MockMF

        mf = MockMF()

        class P:
            VolumeTick = 10000 / 76800
            maxVolume = 10000
            MaxTick = 76800

        for s in mf.device.syringes:
            s.parameters = P()
        mf.device.convertTiksToVolume = lambda pump, ticks: ticks * (10000 / 76800)
        mf.device.convertVolumeToTiks = lambda pump, vol: round(vol / (10000 / 76800))
        runner = ScheduleRunner(
            MF=mf,
            printer=None,
            pumps=[0, 1],
            tick_sleep=0.001,
            coordinates_file=str(ROOT / "tube_coordinates.json"),
        )
        runner.SAFETY_MARGIN = 0
        runner.fill_done_vol_margin = 50.0
        runner.verbose = False
        runner.pumps = [0, 1]
        runner.pumps_to_fill = [0, 1]
        return runner

    async def test_prefill_when_partial_volume_before_dose(self):
        runner = self._make_runner()
        events = []
        vols = {0: 200.0, 1: 10000.0}  # P0 short for 1000 µL row; P1 full

        async def fake_get_volumes():
            return dict(vols)

        async def fake_fill(pumps):
            events.append(("fill", list(pumps)))
            for p in pumps:
                vols[p] = 10000.0

        async def fake_issue(chunk_plan):
            events.append(("dose", sorted(chunk_plan.keys()), {
                p: round(chunk_plan[p]["chunk_vol"], 1) for p in chunk_plan
            }))

        async def fake_wait(chunk_remaining, chunk_speed):
            # pretend full chunk dispensed; drop syringe levels
            out = {}
            for p, rem in chunk_remaining.items():
                out[p] = float(rem)
                vols[p] = max(0.0, vols[p] - float(rem))
            return out

        runner._get_volumes = fake_get_volumes
        runner._fill_pumps_to_max = fake_fill
        runner._issue_dispense_chunk = fake_issue
        runner._wait_chunk = fake_wait
        runner._stop_motors_safe = AsyncMock()
        runner._start_motors_safe = AsyncMock()
        runner._max_volume = lambda p: 10000.0
        runner._safety_margin_vol = lambda p: 0.0

        # 10 µL/s * 100 s = 1000 µL on pump 0; pump 1 idle
        await runner._dose_row_chunks(0, {0: 10.0, 1: 0.0}, 100.0)

        self.assertGreaterEqual(len(events), 2)
        self.assertEqual(events[0][0], "fill")
        self.assertEqual(events[0][1], [0])
        self.assertEqual(events[1][0], "dose")
        # after prefill, one chunk should cover the full 1000 µL
        self.assertAlmostEqual(events[1][2][0], 1000.0, places=0)

    async def test_no_prefill_when_already_enough(self):
        runner = self._make_runner()
        events = []
        vols = {0: 5000.0, 1: 5000.0}

        async def fake_get_volumes():
            return dict(vols)

        async def fake_fill(pumps):
            events.append(("fill", list(pumps)))
            for p in pumps:
                vols[p] = 10000.0

        async def fake_issue(chunk_plan):
            events.append(("dose", sorted(chunk_plan.keys())))

        async def fake_wait(chunk_remaining, chunk_speed):
            return {p: float(rem) for p, rem in chunk_remaining.items()}

        runner._get_volumes = fake_get_volumes
        runner._fill_pumps_to_max = fake_fill
        runner._issue_dispense_chunk = fake_issue
        runner._wait_chunk = fake_wait
        runner._stop_motors_safe = AsyncMock()
        runner._start_motors_safe = AsyncMock()
        runner._max_volume = lambda p: 10000.0
        runner._safety_margin_vol = lambda p: 0.0

        await runner._dose_row_chunks(0, {0: 10.0, 1: 0.0}, 50.0)  # 500 µL
        self.assertTrue(events)
        self.assertEqual(events[0][0], "dose")
        self.assertNotIn("fill", [e[0] for e in events])

    async def test_idle_row_waits_when_all_speeds_zero(self):
        runner = self._make_runner()
        slept = []

        async def fake_sleep(seconds):
            slept.append(float(seconds))

        runner._sleep_check = fake_sleep
        runner._stop_motors_safe = AsyncMock()
        runner._fill_pumps_to_max = AsyncMock()
        runner._issue_dispense_chunk = AsyncMock()

        await runner._dose_row_chunks(0, {0: 0.0, 1: 0.0}, 180.0)
        self.assertEqual(slept, [180.0])
        runner._fill_pumps_to_max.assert_not_awaited()
        runner._issue_dispense_chunk.assert_not_awaited()


class ScheduleFormatTests(unittest.TestCase):
    def test_old_table_csv(self):
        df = helper.normalize_schedule(ROOT / "table.csv")
        self.assertEqual(helper.schedule_pumps(df), list(range(8)))
        self.assertIn("time", df.columns)

    def test_subset_pumps_and_time_alias(self):
        raw = pd.DataFrame({"0": [1], "3": [2], "t": [5], "tube": [9]})
        df = helper.normalize_schedule(raw)
        self.assertEqual(helper.schedule_pumps(df), [0, 3])
        self.assertEqual(float(df.loc[0, "time"]), 5)
        self.assertEqual(int(df.loc[0, "index"]), 9)

    def test_rejects_xlsx(self):
        with self.assertRaises(helper.ScheduleFormatError):
            helper.normalize_schedule("foo.xlsx")

    def test_rejects_missing_time(self):
        with self.assertRaises(helper.ScheduleFormatError):
            helper.normalize_schedule(pd.DataFrame({"0": [1], "1": [2]}))

    def test_runner_load_sets_pumps_from_headers(self):
        from mocks import MockMF

        mf = MockMF()
        class P:
            VolumeTick = 10000 / 76800
            maxVolume = 10000
            MaxTick = 76800
        for s in mf.device.syringes:
            s.parameters = P()
        mf.device.convertTiksToVolume = lambda pump, ticks: ticks * (10000 / 76800)
        runner = ScheduleRunner(
            MF=mf,
            printer=None,
            pumps=[0, 1, 2, 3],
            coordinates_file=str(ROOT / "tube_coordinates.json"),
        )
        raw = pd.DataFrame({"0": [10, 10], "5": [1, 2], "time": [3, 4]})
        runner.load(raw)
        self.assertEqual(runner.pumps, [0, 5])
        self.assertEqual(runner.pumps_to_fill, [0, 5])
        self.assertAlmostEqual(runner.time_left, 7.0)


class RecipeGenTests(unittest.TestCase):
    def test_ihs_then_bayes_append(self):
        import tempfile
        td = tempfile.mkdtemp()
        gen = helper.RecipeGen(
            reagents={"A": 0, "B": 1},
            bounds={"A": (0, 20), "B": (0, 20)},
            constraints=["A + B == 20", "B > 2"],
            time=10,
            data_dir=td,
            random_state=0,
        )
        sch = gen.next(n=4)
        self.assertEqual(list(sch.columns), ["0", "1", "time", "index"])
        self.assertTrue(((sch["0"] + sch["1"] - 20).abs() < 1e-4).all())
        fill = next(Path(td).glob("to_fill_*.csv"))
        fdf = pd.read_csv(fill)
        fdf["result"] = [1.0, 2.0, 0.5, 3.0]
        fdf.to_csv(fill, index=False)
        gen.add_results(fill)
        sch2 = gen.next(n=2)
        self.assertEqual(len(sch2), 2)
        self.assertTrue((Path(td) / "all_results.csv").exists())

    def test_bad_constraint(self):
        with self.assertRaises(helper.RecipeGenError):
            helper.RecipeGen(
                reagents={"A": 0},
                bounds={"A": (0, 1)},
                constraints=["A > __import__('os')"],
            )

    def test_ratio_constraint_and_drains(self):
        import tempfile
        td = tempfile.mkdtemp()
        gen = helper.RecipeGen(
            reagents={"A": 0, "B": 1, "C": 2},
            bounds={"A": (1, 10), "B": (1, 10), "C": (1, 10)},
            constraints=["A + B + C == 15", "A / (B * C) < 1"],
            time=35,
            data_dir=td,
            random_state=2,
        )
        sch = gen.next(n=3, drains=True, first_drain_time=20, short_drain_time=15)
        # drain + recipe + (drain+recipe)*2 = 1 + 1 + 2*2 = 6
        self.assertEqual(len(sch), 6)
        # first row is drain: pumps zero, time 20, index 1
        self.assertTrue((sch.loc[0, ["0", "1", "2"]] == 0).all())
        self.assertEqual(float(sch.loc[0, "time"]), 20)
        recipes = sch[(sch[["0", "1", "2"]].sum(axis=1) > 0)].reset_index(drop=True)
        self.assertEqual(len(recipes), 3)
        ratio = recipes["0"] / (recipes["1"] * recipes["2"])
        self.assertTrue((ratio < 1).all())


class MfRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_mf_run_loads_and_calls_runner(self):
        mf = MF(CONFIG)
        called = {}

        class FakeRunner:
            def __init__(self, **kw):
                called["init"] = kw
                self.PRE_PUMP_DELAY = 0
                self.loaded = None

            def load(self, sch):
                self.loaded = helper.normalize_schedule(sch)
                called["pumps"] = helper.schedule_pumps(self.loaded)

            async def run(self, start_idx=0):
                called["start_idx"] = start_idx
                return "done"

        with patch.object(helper, "ScheduleRunner", FakeRunner):
            out = await mf.run(
                ROOT / "table.csv",
                printer=None,
                start_idx=2,
                PRE_PUMP_DELAY=9,
                background=False,
            )

        self.assertEqual(out, "done")
        self.assertEqual(called["start_idx"], 2)
        self.assertEqual(called["pumps"], list(range(8)))
        self.assertEqual(called["init"]["MF"], mf)
        self.assertEqual(called["init"]["printer"], None)

    async def test_mf_run_background_returns_task(self):
        mf = MF(CONFIG)
        started = asyncio.Event()
        release = asyncio.Event()

        class FakeRunner:
            def __init__(self, **kw):
                self.MF = kw["MF"]
                self.MF.runner = self
                self.printer = None
                self.pumps = [0]
                self._pause_evt = asyncio.Event()
                self._pause_evt.set()
                self._stop_evt = asyncio.Event()

            def load(self, sch):
                pass

            def pause(self):
                self._pause_evt.clear()

            def resume(self):
                self._pause_evt.set()

            def stop(self, emergency=False):
                self._stop_evt.set()
                release.set()

            async def run(self, start_idx=0):
                started.set()
                await release.wait()

        with patch.object(helper, "ScheduleRunner", FakeRunner):
            task = await mf.run("table.csv", background=True)
            self.assertTrue(isinstance(task, asyncio.Task))
            await asyncio.wait_for(started.wait(), timeout=1.0)
            self.assertTrue(mf.schedule_running)
            mf.pause()
            self.assertFalse(mf.runner._pause_evt.is_set())
            mf.resume()
            self.assertTrue(mf.runner._pause_evt.is_set())
            release.set()
            await asyncio.wait_for(task, timeout=1.0)
            self.assertFalse(mf.schedule_running)

    async def test_start_blocked_while_schedule_running(self):
        mf = MF(CONFIG)
        started = asyncio.Event()
        release = asyncio.Event()

        class FakeRunner:
            def __init__(self, **kw):
                self.MF = kw["MF"]
                self.MF.runner = self
                self.printer = None
                self.pumps = [0]
                self._pause_evt = asyncio.Event()
                self._pause_evt.set()
                self._stop_evt = asyncio.Event()

            def load(self, sch):
                pass

            def pause(self):
                self._pause_evt.clear()

            def resume(self):
                self._pause_evt.set()

            def stop(self, emergency=False):
                self._stop_evt.set()
                release.set()

            async def run(self, start_idx=0):
                started.set()
                await release.wait()

        with patch.object(helper, "ScheduleRunner", FakeRunner):
            task = await mf.run("table.csv", background=True)
            await asyncio.wait_for(started.wait(), timeout=1.0)
            with self.assertRaises(helper.MFError) as cm:
                await mf.Start()
            self.assertIn("running", str(cm.exception).lower())
            mf.pause()
            with self.assertRaises(helper.MFError) as cm2:
                await mf.Start()
            self.assertIn("pause", str(cm2.exception).lower())
            release.set()
            await asyncio.wait_for(task, timeout=1.0)

    async def test_calibrate_alias_prepare(self):
        p = helper.Printer3DClient(boot_wait=0)
        calls = []
        p.home = lambda: calls.append("home")
        p.move_z = lambda z, z_feed=1200.0, *, wait=True: calls.append(("z", z))
        p.calibrate()
        self.assertEqual(calls, ["home", ("z", 35.0), ("z", 75.0)])
        calls.clear()
        p.prepare(safe_z=40, home=False, z2=False)
        self.assertEqual(calls, [("z", 40.0)])
        calls.clear()
        p.calibrate(z=10, z2=20, home=False)
        self.assertEqual(calls, [("z", 10.0), ("z", 20.0)])

    def test_small_big_printer_profiles(self):
        s = helper.SmallPrinter(boot_wait=0)
        self.assertEqual(s.kind, "small")
        self.assertAlmostEqual(s.small_pitch_x, 30.0)
        b = helper.BigPrinter(boot_wait=0)
        self.assertEqual(b.kind, "big")
        self.assertIn(1, b.big_tubes)
        p = helper.create_printer("small", boot_wait=0)
        self.assertIsInstance(p, helper.SmallPrinter)
        with self.assertRaises(ValueError):
            helper.create_printer("nope")

class RunnerValveTests(unittest.IsolatedAsyncioTestCase):
    async def test_set_valves_uses_batch_api(self):
        from mocks import MockMF

        mf = MockMF()
        mf.valves_open = AsyncMock()
        mf.valves_close = AsyncMock()
        mf.ValveChangeOne = AsyncMock()

        class P:
            VolumeTick = 0.1
            maxVolume = 10000
            MaxTick = 76800
        for s in mf.device.syringes:
            s.parameters = P()
        mf.device.convertTiksToVolume = lambda pump, ticks: ticks * 0.1

        runner = ScheduleRunner(
            MF=mf,
            printer=None,
            pumps=[0, 1],
            coordinates_file=str(ROOT / "tube_coordinates.json"),
        )
        runner.fill_poll_s = 0.001
        await runner._set_valves_fill([0, 1])
        mf.valves_open.assert_awaited_once_with([0, 1])
        mf.ValveChangeOne.assert_not_awaited()
        await runner._set_valves_work([1])
        mf.valves_close.assert_awaited_once_with([1])


class SystemControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_mf_stop_stops_runner_motors_printer(self):
        mf = MF(CONFIG)
        mf.Stop = AsyncMock()
        runner = MagicMock()
        printer = MagicMock()
        mf.attach(runner=runner, printer=printer)
        await mf.stop()
        runner.stop.assert_called_once_with(emergency=True)
        mf.Stop.assert_awaited()
        printer.stop.assert_called_once_with()

    async def test_mf_stop_without_attachments_still_stops_motors(self):
        mf = MF(CONFIG)
        mf.Stop = AsyncMock()
        await mf.stop()
        mf.Stop.assert_awaited_once()

    def test_mf_pause_resume_delegate_to_runner(self):
        mf = MF(CONFIG)
        runner = MagicMock()
        mf.attach(runner=runner)
        mf.pause()
        runner.pause.assert_called_once()
        mf.resume()
        runner.resume.assert_called_once()

    def test_schedule_runner_registers_on_mf(self):
        from mocks import MockMF, MockPrinter

        mf = MockMF()
        class P:
            VolumeTick = 10000 / 76800
            maxVolume = 10000
            MaxTick = 76800
        for s in mf.device.syringes:
            s.parameters = P()
        mf.device.convertTiksToVolume = lambda pump, ticks: ticks * (10000 / 76800)
        mf.device.convertVolumeToTiks = lambda pump, vol: round(vol / (10000 / 76800))
        printer = MockPrinter()
        runner = ScheduleRunner(
            MF=mf,
            printer=printer,
            pumps=[0, 1],
            coordinates_file=str(ROOT / "tube_coordinates.json"),
        )
        self.assertIs(mf.runner, runner)
        self.assertIs(mf.printer, printer)

    def test_printer_stop_sends_m410(self):
        p = helper.Printer3DClient(boot_wait=0)
        ser = MagicMock()
        ser.is_open = True
        ser.readline.return_value = b"ok\n"
        p.ser = ser
        p.port_name = "COM10"
        p.stop()
        ser.write.assert_called_with(b"M410\n")

    def test_capital_Stop_is_motors_only(self):
        # Stop (capital) must stay motors-only; stop (lower) is system
        src = Path(helper.__file__).read_text(encoding="utf-8")
        self.assertIn('"""Manual mode: turn motors OFF only', src)
        self.assertIn("System stop: schedule -> motors -> printer", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
