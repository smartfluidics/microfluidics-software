# -*- coding: utf-8 -*-
import pandas as pd

from closed_loop.syringe_budget import SyringeBudget


def test_fill_target_respects_remaining():
    sb = SyringeBudget()
    sb.set_ports({"Ag": ("A", 1), "H2O": ("B", 5)})
    sb.set_budget_ml({"Ag": 30.0})  # 30 mL remaining at start
    # 10 mL syringe → full
    assert abs(sb.fill_target_ul("A", 1, 10000.0) - 10000.0) < 1e-6
    # spend down to 7 mL left
    sb.start_tracking()
    sb.add_ul("Ag", 23_000.0)  # used 23 mL → left 7
    assert abs(sb.remaining_ml("Ag") - 7.0) < 1e-9
    assert abs(sb.fill_target_ul("A", 1, 10000.0) - 7000.0) < 1e-6
    # 5 mL left
    sb.add_ul("Ag", 2_000.0)
    assert abs(sb.fill_target_ul("A", 1, 10000.0) - 5000.0) < 1e-6
    # no budget on H2O → hardware max
    assert abs(sb.fill_target_ul("B", 5, 10000.0) - 10000.0) < 1e-6


def test_clip_dose_and_hub_dashes():
    sb = SyringeBudget()
    sb.set_ports({"Ag": ("A", 1)})
    rows = sb.hub_rows()
    assert rows and rows[0]["name"] == "Ag"
    assert rows[0]["used_ml"] is None  # not tracking yet
    assert rows[0]["cap_ml"] is None

    sb.set_budget_ml({"Ag": 0.01})
    rows = sb.hub_rows()
    assert rows[0]["cap_ml"] == 0.01
    assert rows[0]["used_ml"] is None
    assert rows[0]["left_ml"] == 0.01

    sb.start_tracking()
    assert sb.clip_dose_ul("A", 1, 50.0) == 10.0  # 0.01 mL = 10 µL
    sb.add_ul("Ag", 10.0)
    assert sb.exhausted() == ["Ag"]
    assert sb.fill_target_ul("A", 1, 10000.0) == 0.0


def test_add_from_schedule_requires_tracking():
    sb = SyringeBudget()
    sb.set_ports({"Ag": ("A", 1)})
    sb.set_budget_ml({"Ag": 1.0})
    sch = pd.DataFrame([{"A1": 10.0, "time": 1.0}])
    sb.add_from_schedule(sch)
    assert sb.used_ul == {}  # tracking off
    sb.start_tracking()
    sb.add_from_schedule(sch)
    assert abs(sb.used_ml("Ag") - 0.01) < 1e-9
