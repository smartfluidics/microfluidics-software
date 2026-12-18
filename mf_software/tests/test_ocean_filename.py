# -*- coding: utf-8 -*-
import unittest

from ocean import OceanSpectrometer


class OceanFilenameTests(unittest.TestCase):
    def test_resolve_accepts_path_alias_from_mfheads(self):
        oc = OceanSpectrometer(spectrometer=object(), usb_isolation=False)
        p = oc.resolve_filename(
            {"path": r"scans\campaign_smoke_offset\exp_001.txt", "row_idx": 4}
        )
        self.assertEqual(p.replace("/", "\\"), r"scans\campaign_smoke_offset\exp_001.txt")

    def test_resolve_prefers_uvvis_file(self):
        oc = OceanSpectrometer(spectrometer=object(), usb_isolation=False)
        p = oc.resolve_filename(
            {
                "uvvis_file": "scans/campaign_smoke_offset/exp_002.txt",
                "path": "scans/smoke_offset/acq_9.txt",
            }
        )
        self.assertIn("exp_002", p)


if __name__ == "__main__":
    unittest.main()
