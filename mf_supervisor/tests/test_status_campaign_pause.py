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

    def test_status_window_orphans_tk_vars_on_close(self):
        import inspect
        import status_window

        src = inspect.getsource(status_window)
        self.assertIn("_orphan_tk_vars", src)
        self.assertIn('v._tk = None', src)

    def test_status_window_no_overlap_poll_guards(self):
        import inspect
        import status_window

        src = inspect.getsource(status_window)
        self.assertIn("draining", src)
        self.assertIn("busy_limit = poll_timeout + 1.0", src)
        self.assertIn("fut.cancel()", src)

    def test_quiet_pymodbus_does_not_add_handlers(self):
        import helper

        src = helper._quiet_pymodbus.__doc__ or ""
        # Implementation must NOT call apply_logging_config (adds handlers).
        import inspect

        body = inspect.getsource(helper._quiet_pymodbus)
        self.assertNotIn("pymodbus_apply_logging_config", body)
        self.assertIn("CRITICAL", body)

    def test_connect_uses_soft_wait_hard_pause(self):
        import inspect
        import helper

        connect_src = inspect.getsource(helper.MF.connect)
        self.assertIn("_pause_status_for_modbus", connect_src)
        self.assertNotIn("attempt {attempt}/3", connect_src)
        pause_src = inspect.getsource(helper.MF._pause_status_for_modbus)
        self.assertIn("hard=True", pause_src)
        self.assertIn("retries=3", inspect.getsource(helper._ModbusLink.open))

    def test_probe_allows_full_pymodbus_retries(self):
        import inspect
        import helper

        src = inspect.getsource(helper._ModbusLink.probe_is_mf)
        # Outer wait must cover retries=3 * timeout (~0.7) so probe is not cancelled.
        self.assertIn("asyncio.wait_for", src)
        self.assertIn("timeout) * 4", src)
        self.assertIn("retries=3", inspect.getsource(helper._ModbusLink.open))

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
