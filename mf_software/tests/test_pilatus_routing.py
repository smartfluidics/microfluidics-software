# -*- coding: utf-8 -*-
"""SAXS/UV measure routing — must not break ocean-only schedules."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from helper import normalize_schedule, MF
from closed_loop.lab import LabConfig, LabExecutor, LabStage, wash, synthesis, measure, blank, wait
from closed_loop.pilatus_objective import (
    XrayImageObjective,
    XrayObjectiveConfig,
    DualMeasureObjective,
)
from closed_loop.objective import SpectrumObjective, ObjectiveConfig
from pilatus_detector import PilatusDetector


class MockPilatusCamera:
    def __init__(self, device_name, **kwargs):
        self.device_name = device_name
        self.expose_calls = []

    def configure(self, **kwargs):
        pass

    def expose(self, filename_pattern, **kwargs) -> str:
        self.expose_calls.append(filename_pattern)
        path = Path(str(filename_pattern))
        if not path.suffix:
            path = path.with_suffix(".tif")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ones((16, 16), dtype=np.int32) * 200).save(str(path))
        return str(path)

    def grab_image(self):
        return np.ones((16, 16), dtype=np.int32) * 200

    def grab_image_from_file(self):
        return self.grab_image()

    def wait(self, **kwargs):
        pass


class _FakeOcean:
    device_kind = "ocean"

    def __init__(self):
        self.events = []
        self.dark = object()

    async def on_acquire(self, ctx):
        self.events.append(("acquire", dict(ctx)))

    def on_calibrate_background(self, ctx):
        self.events.append(("bg", dict(ctx)))

    def on_calibrate_dark(self, ctx):
        self.events.append(("dark", dict(ctx)))


class TestNormalizeSaxs(unittest.TestCase):
    def test_ocean_only_schedule_unchanged(self):
        df = pd.DataFrame(
            {
                "0": [10.0, 0.0],
                "1": [0.0, 0.0],
                "time": [5.0, 0.0],
                "uvvis": [0, 1],
                "uvvis_file": ["", "a.txt"],
            }
        )
        out = normalize_schedule(df)
        self.assertTrue(bool(out.iloc[-1]["uvvis"]))
        self.assertFalse(bool(out.iloc[-1].get("saxs", False)))

    def test_saxs_column_parsed(self):
        df = pd.DataFrame(
            {
                "0": [0.0],
                "time": [0.0],
                "saxs": [1],
                "saxs_file": ["shot.tif"],
            }
        )
        out = normalize_schedule(df)
        self.assertTrue(bool(out.iloc[0]["saxs"]))
        self.assertEqual(str(out.iloc[0]["saxs_file"]), "shot.tif")


class TestLabMeasureMode(unittest.TestCase):
    def _lab(self, mode: str, td: Path) -> LabExecutor:
        return LabExecutor(
            mf=None,
            dry_run=True,
            config=LabConfig(
                ports={"Ag": ("A", 0), "ASC": ("A", 1)},
                measure_mode=mode,
                scans_dir=str(td / "scans"),
                saxs_dir=str(td / "saxs"),
                stages=[
                    wash(1.0, flows={"Ag": 1.0}),
                    blank(),
                    synthesis(1.0),
                    measure(),
                ],
                dual_settle_s=0.1,
            ),
        )

    def test_ocean_schedule_has_uvvis_not_saxs(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab = self._lab("ocean", Path(tmp))
            sch = lab.build_schedule({"Ag": 1.0, "ASC": 1.0}, n=1)
            self.assertTrue((sch["uvvis"] == 1).any())
            self.assertFalse((sch.get("saxs", 0) == 1).any() if "saxs" in sch else True)
            self.assertTrue((sch["uvvis_bg"] == 1).any())

    def test_pilatus_schedule_has_saxs_and_saxs_bg(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab = self._lab("pilatus", Path(tmp))
            sch = lab.build_schedule({"Ag": 1.0, "ASC": 1.0}, n=2)
            self.assertTrue((sch["saxs"] == 1).any())
            self.assertTrue((sch["saxs_bg"] == 1).any())
            self.assertFalse((sch["uvvis"] == 1).any())
            self.assertFalse((sch["uvvis_bg"] == 1).any())
            bg = sch.loc[sch["saxs_bg"] == 1, "saxs_file"].iloc[0]
            self.assertIn("_background", str(bg))

    def test_both_schedule_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab = self._lab("both", Path(tmp))
            sch = lab.build_schedule({"Ag": 1.0, "ASC": 1.0}, n=3)
            acq = sch[(sch["uvvis"] == 1) | (sch["saxs"] == 1)].reset_index(drop=True)
            self.assertEqual(len(acq), 2)
            self.assertEqual(int(acq.iloc[0]["uvvis"]), 1)
            self.assertEqual(int(acq.iloc[1]["saxs"]), 1)

    def test_dry_run_pilatus_writes_tiff(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            lab = self._lab("pilatus", td)
            pt = asyncio.run(lab.run_one({"Ag": 2.0, "ASC": 2.0}))
            self.assertTrue(str(pt.sample_path).endswith(".tif"))
            self.assertTrue(Path(pt.sample_path).is_file())
            self.assertTrue(str(pt.meta.get("saxs_path", "")).endswith(".tif"))


class TestNotifyRouting(unittest.TestCase):
    def test_device_kinds_filters(self):
        mf = MF.__new__(MF)
        mf.response_devices = []
        ocean = _FakeOcean()
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            with mock.patch("pilatus.api.PilatusCamera", MockPilatusCamera):
                det = PilatusDetector(
                    "dev/test",
                    config={
                        "exposure_time": 0.01,
                        "archive_dir": str(td / "arch"),
                        "local_root": str(td / "nfs"),
                    },
                )
                det.connect()
            mf.response_devices = [ocean, det]

            async def _run():
                await mf.notify_response_devices(
                    "acquire", filename="x.txt", device_kinds=("ocean",)
                )
                await mf.notify_response_devices(
                    "acquire",
                    filename=str(td / "nfs" / "p.tif"),
                    device_kinds=("pilatus",),
                )

            asyncio.run(_run())
            self.assertEqual(len(ocean.events), 1)
            self.assertEqual(ocean.events[0][0], "acquire")
            self.assertEqual(det.last_status, "done")
            self.assertFalse((Path(__file__).resolve().parents[1] / "scans" / "saxs_archive" / "p.tif").exists())


class TestSaxsReduce(unittest.TestCase):
    def test_mesophase_peaks_Iq(self):
        """2D-hex Bragg peaks on Porod background — publication-like I(q)."""
        from closed_loop.saxs_reduce import project_Iq_to_detector, reduce_saxs_frame
        from PIL import Image

        geom = {
            "pixel_size_mm": 0.172,
            "sample_detector_mm": 1500.0,
            "wavelength_A": 1.54,
            "beam_center": [400.0, 400.0],
            "beamstop_radius_pix": 18,
            "q_unit": "A^-1",
            "subtract_background": False,
            "polarization_factor": None,
        }
        img = project_Iq_to_detector(
            (801, 801),
            center=(400.0, 400.0),
            pixel_size_mm=0.172,
            sample_detector_mm=1500.0,
            wavelength_A=1.54,
            model="mesophase",
            q0_A=0.070,
            lattice="2Dhex",
            beamstop_radius_pix=18,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hex.tif"
            Image.fromarray(img.astype(np.int32)).save(str(p))
            curve = reduce_saxs_frame(p, geometry=geom)
        self.assertEqual(curve["x_kind"], "q_Ainv")
        self.assertGreater(len(curve["x"]), 40)
        self.assertGreaterEqual(len(curve.get("peaks") or []), 1)
        q_peaks = [float(p["q"]) for p in curve["peaks"]]
        # primary near 0.07 Å⁻¹
        self.assertTrue(any(abs(q - 0.07) < 0.01 for q in q_peaks))
        self.assertEqual(curve["center_source"], "config")


class TestArchiveAndHubThumb(unittest.TestCase):
    def test_archive_copy_and_thumb(self):
        from hub.snapshot import saxs_frame_to_json

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            nfs = td / "nfs"
            arch = td / "archive"
            nfs.mkdir()
            with mock.patch("pilatus.api.PilatusCamera", MockPilatusCamera):
                det = PilatusDetector(
                    "dev/test",
                    config={
                        "exposure_time": 0.01,
                        "local_root": str(nfs),
                        "remote_root": "/lima_data",
                        "archive_dir": str(arch),
                    },
                )
                det.connect()
                out = asyncio.run(
                    det.on_acquire({"filename": str(nfs / "exp_001.tif")})
                )
            self.assertTrue(Path(out).is_file())
            self.assertEqual(Path(out).name, "exp_001.tif")
            # Shoot itself is unchanged; archive is a local mirror for Hub.
            self.assertTrue((arch / "exp_001.tif").is_file())
            self.assertTrue(Path(det.last_archive_path).is_file())
            self.assertTrue(Path(det.last_nfs_path).is_file())
            frame = saxs_frame_to_json(
                out,
                nfs_path=det.last_nfs_path,
                status=det.last_status,
                include_b64=True,
            )
            self.assertIsNotNone(frame)
            self.assertTrue(frame.get("thumb_url") or frame.get("thumb_png_b64"))
            self.assertTrue(frame.get("_thumb_png"))
            self.assertEqual(frame["shape"], [16, 16])
            self.assertIsNone(frame["error"])
            from hub.snapshot import latest_tiff_in_dirs

            latest = latest_tiff_in_dirs([arch, nfs])
            self.assertIsNotNone(latest)
            self.assertEqual(Path(latest).name, "exp_001.tif")


class TestDualObjective(unittest.TestCase):
    def test_primary_ocean(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            lab = LabExecutor(
                mf=None,
                dry_run=True,
                config=LabConfig(
                    ports={"Ag": ("A", 0)},
                    measure_mode="both",
                    scans_dir=str(td / "scans"),
                    saxs_dir=str(td / "saxs"),
                    stages=[synthesis(0.1), measure()],
                    primary_measure="ocean",
                ),
            )
            pt = asyncio.run(lab.run_one({"Ag": 3.0}))
            dual = DualMeasureObjective(
                SpectrumObjective(ObjectiveConfig(window_nm=(325.0, 850.0))),
                XrayImageObjective(XrayObjectiveConfig(primary="total_intensity")),
                primary_source="ocean",
            )
            feats = dual.evaluate_point(pt)
            self.assertTrue(feats.valid, feats.reason)
            self.assertEqual(feats.primary, "ocean")
            self.assertIn("saxs_total_intensity", feats.metrics)
            self.assertTrue(Path(feats.saxs_path).is_file())


if __name__ == "__main__":
    unittest.main()
