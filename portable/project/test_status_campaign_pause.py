# -*- coding: utf-8 -*-
"""Regression: sticky campaign_pause keeps dual-head status Modbus off."""
from __future__ import annotations

import unittest

from closed_loop.lab import LabConfig, LabExecutor
from helper import MF, MFHeads


class StatusCampaignPauseTests(unittest.TestCase):
    def test_close_status_window_uses_after_not_direct_destroy_from_doc(self):
        import inspect
        import helper

        src = inspect.getsource(helper.MF.close_status_window)
        self.assertIn("root.after", src)
        self.assertIn("join", src)

    def test_campaign_keeps_status_open_by_default(self):
        from closed_loop.campaign import CampaignConfig

        self.assertFalse(CampaignConfig().close_status_while_running)

    def test_ocean_usb_isolation_default_windows_without_injected_spec(self):
        from ocean import OceanSpectrometer

        oc = OceanSpectrometer(usb_isolation=True)
        self.assertTrue(oc.usb_isolation)
        # injected spectrometer → tests stay in-process
        class _Fake:
            pass
        oc2 = OceanSpectrometer(spectrometer=_Fake(), usb_isolation=None)
        self.assertFalse(oc2.usb_isolation)

    def test_shared_holder_campaign_pause(self):
        mf_a = MF.__new__(MF)
        mf_b = MF.__new__(MF)
        holder = {
            "pause_poll": False,
            "campaign_pause": False,
            "poll_gen": 0,
            "busy": False,
            "fut": None,
            "kick": False,
        }
        mf_a._status_window_holder = holder
        mf_b._status_window_holder = holder

        mf_a.set_status_campaign_pause(True)
        self.assertTrue(holder["campaign_pause"])
        self.assertTrue(holder["pause_poll"])
        self.assertTrue(mf_a.status_poll_blocked())
        self.assertTrue(mf_b.status_poll_blocked())

        # Schedule-style resume must NOT clear sticky campaign pause.
        mf_a.pause_status_poll(False)
        self.assertTrue(holder["campaign_pause"])
        self.assertTrue(mf_a.status_poll_blocked())

        mf_a.set_status_campaign_pause(False)
        self.assertFalse(holder["campaign_pause"])
        self.assertFalse(mf_a.status_poll_blocked())

    def test_lab_sets_mf_from_heads(self):
        heads = MFHeads.__new__(MFHeads)
        mf_a = MF.__new__(MF)
        mf_b = MF.__new__(MF)
        heads._heads = {"A": mf_a, "B": mf_b}
        lab = LabExecutor(
            heads=heads,
            primary_head="A",
            dry_run=True,
            config=LabConfig(reagents=["Ag"], ports={"Ag": ("A", 2)}),
        )
        self.assertIs(lab.mf, mf_a)


if __name__ == "__main__":
    unittest.main()
