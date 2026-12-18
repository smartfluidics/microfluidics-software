# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from ocean import OceanSpectrometer
import ocean_usb_worker


class OceanUsbWorkerTests(unittest.TestCase):
    def test_worker_background_job_with_fake_spec(self):
        class FakeSpec:
            def integration_time_micros(self, us):
                self.us = us

            def wavelengths(self):
                return np.linspace(400, 800, 8)

            def intensities(self, **kwargs):
                return np.full(8, 1000.0)

            def close(self):
                pass

        with mock.patch.object(ocean_usb_worker, "_open_spec", return_value=FakeSpec()):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                arrays = os.path.join(td, "a.npz")
                bg_file = os.path.join(td, "bg.txt")
                result = ocean_usb_worker.run_job(
                    {
                        "op": "background",
                        "integration_time_us": 1000,
                        "settle_sec": 0,
                        "arrays_npz": arrays,
                        "background_file": bg_file,
                    }
                )
                self.assertTrue(result["ok"])
                with np.load(arrays) as data:
                    self.assertEqual(len(data["background"]), 8)
                self.assertTrue(os.path.isfile(bg_file))

    def test_isolated_acquire_calls_worker(self):
        oc = OceanSpectrometer(usb_isolation=True, n_scans=3)
        oc.dark = np.ones(4)
        oc.background = np.full(4, 100.0)
        oc.wavelengths = np.linspace(400, 700, 4)
        calls = []

        def fake_job(job, timeout_s=120.0):
            calls.append(job)
            return {"ok": True, "status": "done", "frames": 3, "path": job["sample_file"]}

        oc._run_usb_job = fake_job  # type: ignore
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "s.txt")
            info = oc.run_acquire_session({"filename": path})
        self.assertEqual(info["frames"], 3)
        self.assertEqual(calls[0]["op"], "acquire")


if __name__ == "__main__":
    unittest.main()
