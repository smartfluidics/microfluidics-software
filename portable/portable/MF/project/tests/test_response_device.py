# -*- coding: utf-8 -*-
"""Tests for Ocean acquire + schedule uvvis integration (no hardware)."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import helper
from ocean import OceanSpectrometer
from response_device import ResponseDevice


class FakeSpec:
    def __init__(self, n: int = 32):
        self._wl = np.linspace(400.0, 700.0, n)
        self.mode = "background"
        self._us = 1000
        self.max_intensity = 65535.0
        # Match real seabreeze: attribute/property, not a method
        self.integration_time_micros_limits = (1000, 1_000_000)

    def integration_time_micros(self, us: int):
        self._us = us

    def wavelengths(self):
        return self._wl.copy()

    def intensities(self, correct_dark_counts=False, correct_nonlinearity=True):
        n = len(self._wl)
        if self.mode == "dark":
            return np.full(n, 10.0)
        if self.mode == "background":
            return np.full(n, 1000.0)
        # scale roughly with integration for auto/tuner tests
        level = min(60000.0, 0.08 * float(self._us))
        return np.full(n, level)


class RecordingDevice(ResponseDevice):
    def __init__(self):
        self.events = []

    def on_calibrate_dark(self, ctx):
        self.events.append("calibrate_dark")

    def on_calibrate_background(self, ctx):
        self.events.append("calibrate_background")

    async def on_acquire(self, ctx):
        self.events.append("acquire")
        await asyncio.sleep(0.05)
        self.events.append("acquire_done")


class TestNormalizeUvvis(unittest.TestCase):
    def test_legacy_csv_unchanged(self):
        df = helper.normalize_schedule(Path(__file__).resolve().parent / "table.csv")
        self.assertIn("time", df.columns)
        self.assertTrue((df["time"] > 0).all())
        self.assertTrue((df["uvvis"] == False).all())  # noqa: E712

    def test_uvvis_time_zero_kept(self):
        raw = pd.DataFrame(
            {
                "0": [0.0, 10.0],
                "1": [0.0, 0.0],
                "time": [0.0, 5.0],
                "uvvis": [1, 0],
                "uvvis_file": ["scans/a.txt", None],
            }
        )
        df = helper.normalize_schedule(raw)
        self.assertEqual(len(df), 2)
        self.assertTrue(bool(df.loc[0, "uvvis"]))
        self.assertEqual(float(df.loc[0, "time"]), 0.0)
        self.assertFalse(bool(df.loc[1, "uvvis"]))

    def test_schedule_pumps_skips_meta(self):
        raw = pd.DataFrame(
            {
                "0": [1.0],
                "time": [1.0],
                "uvvis": [1],
                "uvvis_file": ["x.txt"],
                "uvvis_bg": [0],
            }
        )
        df = helper.normalize_schedule(raw)
        self.assertEqual(helper.schedule_pumps(df), [0])

    def test_uvvis_bg_time_zero_kept(self):
        raw = pd.DataFrame(
            {
                "0": [0.0, 0.0, 10.0],
                "time": [20.0, 0.0, 5.0],
                "uvvis": [0, 0, 0],
                "uvvis_bg": [0, 1, 0],
            }
        )
        df = helper.normalize_schedule(raw)
        self.assertEqual(len(df), 3)
        self.assertTrue(bool(df.loc[1, "uvvis_bg"]))
        self.assertEqual(float(df.loc[1, "time"]), 0.0)
        self.assertFalse(bool(df.loc[1, "uvvis"]))


class TestOceanAcquire(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.spec = FakeSpec()
        self.ocean = OceanSpectrometer(
            spectrometer=self.spec,
            integration_time_us=1000,
            background_settle_sec=0.0,
            prompt_dark=False,
            acquire_mode="n_scans",
            n_scans=5,
            refresh_background=True,
            file_template=str(Path(self.tmp.name) / "acq_{row}.txt"),
        )
        self.ocean.connect()
        self.spec.mode = "dark"
        self.ocean.calibrate_dark(prompt=False)
        self.spec.mode = "sample"

    def tearDown(self):
        self.tmp.cleanup()

    def test_n_scans_session(self):
        self.spec.mode = "background"
        info = self.ocean.run_acquire_session({"row_idx": 0})
        self.assertEqual(info["status"], "done")
        self.assertEqual(info["frames"], 5)
        self.assertTrue(Path(info["path"]).exists())
        self.assertEqual(self.ocean.last_status, "done")

    def test_background_saved_next_to_sample(self):
        self.spec.mode = "background"
        sample = str(Path(self.tmp.name) / "exp1.txt")
        self.ocean.calibrate_background(settle_sec=0, sample_file=sample)
        bg = Path(self.ocean.background_path_for(sample))
        self.assertTrue(bg.exists())
        text = bg.read_text(encoding="utf-8")
        self.assertIn("BACKGROUND", text)
        self.assertEqual(self.ocean.last_background_path, str(bg))

    def test_duration_session(self):
        self.ocean.acquire_mode = "duration"
        self.ocean.duration_sec = 0.2
        self.ocean.refresh_background = False
        self.spec.mode = "background"
        self.ocean.calibrate_background(settle_sec=0)
        self.spec.mode = "sample"
        info = self.ocean.run_acquire_session({"row_idx": 1, "filename": str(Path(self.tmp.name) / "dur.txt")})
        self.assertEqual(info["status"], "done")
        self.assertGreaterEqual(info["frames"], 1)

    def test_should_stop(self):
        self.ocean.n_scans = 1000
        self.ocean.refresh_background = False
        self.spec.mode = "background"
        self.ocean.calibrate_background(settle_sec=0)
        self.spec.mode = "sample"
        n = {"i": 0}

        def stop():
            n["i"] += 1
            return n["i"] > 3

        info = self.ocean.run_acquire_session({"row_idx": 0, "should_stop": stop})
        self.assertEqual(info["status"], "stopped")
        self.assertLess(info["frames"], 1000)


class TestMFSignals(unittest.TestCase):
    def test_signal_acquire_awaits_done(self):
        mf = helper.MF.__new__(helper.MF)
        mf.response_devices = []
        mf.runner = None
        mf.printer = None
        dev = RecordingDevice()
        mf.attach(response_devices=[dev])

        async def _run():
            await mf.signal_calibrate("dark")
            await mf.signal_acquire(row_idx=0)
            return list(dev.events)

        events = asyncio.run(_run())
        self.assertEqual(events, ["calibrate_dark", "acquire", "acquire_done"])


class TestRunnerUvvisJoin(unittest.TestCase):
    def test_uvvis_bg_triggers_blank(self):
        mf = helper.MF("sample_config.yml")
        dev = RecordingDevice()
        mf.attach(response_devices=[dev])

        async def _noop(*a, **k):
            return None

        sch = pd.DataFrame(
            {
                "0": [0.0, 0.0],
                "time": [0.05, 0.0],
                "uvvis": [0, 0],
                "uvvis_bg": [0, 1],
            }
        )
        runner = helper.ScheduleRunner(MF=mf, printer=None, pumps=[0], tick_sleep=0.01)
        runner._set_valves_work = _noop
        runner._stop_motors_safe = _noop
        runner._start_motors_safe = _noop
        runner._get_volumes = lambda: asyncio.sleep(0, result={0: 1000})
        runner._dose_row_chunks = _noop
        # schedule start sends calibrate_dark to all RDs — RecordingDevice handles it
        runner.load(sch)

        asyncio.run(runner.run(start_idx=0))
        self.assertIn("calibrate_background", dev.events)
        self.assertNotIn("acquire", dev.events)

    def test_upcoming_uvvis_file_lookahead(self):
        mf = helper.MF("sample_config.yml")
        runner = helper.ScheduleRunner(MF=mf, printer=None, pumps=[0], tick_sleep=0.01)
        sch = pd.DataFrame(
            {
                "0": [0.0, 0.0, 0.0],
                "time": [1.0, 0.0, 0.0],
                "uvvis": [0, 0, 1],
                "uvvis_bg": [0, 1, 0],
                "uvvis_file": [None, None, "scans/exp9.txt"],
            }
        )
        runner.load(sch)
        self.assertEqual(runner._upcoming_uvvis_file(1), "scans/exp9.txt")
        self.assertEqual(
            OceanSpectrometer.background_path_for("scans/exp9.txt"),
            "scans/exp9_background.txt",
        )

    def test_gather_waits_for_acquire(self):
        """Schedule row time=0.05 with uvvis=1 must wait for acquire done."""
        tmp = tempfile.TemporaryDirectory()
        try:
            spec = FakeSpec()
            ocean = OceanSpectrometer(
                spectrometer=spec,
                background_settle_sec=0.0,
                prompt_dark=False,
                acquire_mode="n_scans",
                n_scans=8,
                refresh_background=False,
                file_template=str(Path(tmp.name) / "r{row}.txt"),
            )
            ocean.connect()
            spec.mode = "dark"
            ocean.calibrate_dark(prompt=False)
            spec.mode = "background"
            ocean.calibrate_background(settle_sec=0)
            spec.mode = "sample"

            mf = helper.MF("sample_config.yml")
            mf.attach(response_devices=[ocean])
            # Avoid real Modbus: stub dose I/O used by idle wait
            async def _noop(*a, **k):
                return None

            sch = pd.DataFrame(
                {
                    "0": [0.0],
                    "1": [0.0],
                    "2": [0.0],
                    "3": [0.0],
                    "time": [0.0],
                    "uvvis": [1],
                    "uvvis_bg": [0],
                }
            )
            runner = helper.ScheduleRunner(MF=mf, printer=None, pumps=[0, 1, 2, 3], tick_sleep=0.01)
            runner._set_valves_work = _noop
            runner._stop_motors_safe = _noop
            runner._start_motors_safe = _noop
            runner._get_volumes = lambda: asyncio.sleep(0, result={0: 1000, 1: 1000, 2: 1000, 3: 1000})
            runner.load(sch)

            # skip dark prompt path already calibrated; disable auto dark re-prompt
            ocean.prompt_dark = False
            # schedule start still sends calibrate_dark — ok with prompt False

            async def _run():
                # Bypass valve/modbus prep in run: call only the uvvis gather path via run
                # but run() calls _set_valves_work which we stubbed.
                await runner.run(start_idx=0)

            asyncio.run(_run())
            self.assertEqual(ocean.last_status, "done")
            self.assertEqual(ocean.frames_written, 8)
            self.assertTrue(Path(ocean.last_path).exists())
        finally:
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
