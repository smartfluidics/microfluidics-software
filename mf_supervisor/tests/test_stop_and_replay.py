# -*- coding: utf-8 -*-
"""Stop rules (unc plateau / max_points / stop) + prescribed CSV + dry-run campaign."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from closed_loop import (
    AlignedPCAOptimizer,
    CampaignConfig,
    ClosedLoopCampaign,
    LabConfig,
    LabExecutor,
    ObjectiveConfig,
    PrescribedPointsOptimizer,
    SpectrumObjective,
    StopCriteria,
    load_prescribed_points,
    wash,
    wait,
    blank,
    synthesis,
    measure,
)
from closed_loop.velocities import PUMP_ORDER

ROOT = Path(__file__).resolve().parents[1]
CSV20 = ROOT / "examples" / "bayes_first_points_replay.csv"


class UncPlateauStopTests(unittest.TestCase):
    def test_plateau_triggers_after_min_points_and_patience(self):
        """
        unc_plateau_min_points = сколько точек нужно накопить, прежде чем вообще
        разрешать стоп по плато (не стопать на первых шагах).
        unc_plateau_patience = сколько подряд шагов с почти нулевым падением unc.
        unc_plateau_eps = порог относительного падения (меньше = «плато»).
        """
        opt = AlignedPCAOptimizer(
            n_init=0,
            unc_plateau_eps=0.05,
            unc_plateau_patience=3,
            unc_plateau_min_points=5,
            stop=StopCriteria(max_points=100, n_no_improve=10**9, maximize=False),
        )
        # falling unc — не плато
        for u in (10.0, 8.0, 6.0, 4.0):
            opt._ingest_unc_from_worker({"probe_unc_shape_mean": u, "evr_primary": 0.1, "round": 1})
            self.assertFalse(opt.should_stop(), f"should keep going at unc={u}")

        # flat unc — streak растёт, но min_points=5 ещё не достигнут после 4+…
        # after 4 falling we have 4 hist; need one more then 3 flat
        opt._ingest_unc_from_worker({"probe_unc_shape_mean": 3.9, "evr_primary": 0.05, "round": 2})
        self.assertGreaterEqual(len(opt._probe_unc_hist), 5)
        self.assertFalse(opt.should_stop())

        # 3 consecutive tiny drops → plateau stop
        for u in (3.89, 3.88, 3.87):  # rel drop << 0.05
            opt._ingest_unc_from_worker({"probe_unc_shape_mean": u, "evr_primary": 0.01, "round": 3})
        self.assertTrue(opt.should_stop())
        self.assertIn("unc plateau", opt.status()["stop_reason"][0] if opt.status()["stop_reason"] else opt._extra_reason)
        self.assertIn("plateau", (opt._extra_reason or "").lower())

    def test_big_unc_drop_resets_streak(self):
        opt = AlignedPCAOptimizer(
            n_init=0,
            unc_plateau_eps=0.05,
            unc_plateau_patience=3,
            unc_plateau_min_points=3,
            stop=StopCriteria(max_points=100, n_no_improve=10**9, maximize=False),
        )
        for u in (5.0, 4.9, 4.8):  # tiny → streak
            opt._ingest_unc_from_worker({"probe_unc_shape_mean": u, "round": 1})
        self.assertGreaterEqual(opt._plateau_streak, 1)
        opt._ingest_unc_from_worker({"probe_unc_shape_mean": 2.0, "round": 2})  # big drop
        self.assertEqual(opt._plateau_streak, 0)
        self.assertFalse(opt.should_stop())

    def test_max_points_stop(self):
        opt = AlignedPCAOptimizer(
            n_init=0,
            unc_plateau_patience=10**9,
            stop=StopCriteria(max_points=3, n_no_improve=10**9, maximize=False),
        )
        for i, u in enumerate((9.0, 8.0, 7.0)):
            opt._last_probe_unc = u
            opt.observe({"Ag": 1.0}, y=u, metrics={}, failed=False)
        self.assertTrue(opt.should_stop())
        self.assertIn("max_points", opt.status()["stop_reason"])

    def test_manual_stop_like_camp_bayes_stop(self):
        opt = AlignedPCAOptimizer(n_init=0, unc_plateau_patience=10**9)
        self.assertFalse(opt.should_stop())
        opt.request_stop("user camp_bayes.stop()")
        self.assertTrue(opt.should_stop())
        self.assertIn("user camp_bayes.stop()", opt.status()["stop_reason"][0])


class BayesShareNamingTests(unittest.TestCase):
    def test_lab_names_bayes_spectrum_from_round(self):
        """Aligned-PCA writes Bayes{N}_Absorbance on scans_dir (= C:\\share)."""
        lab = LabExecutor(
            dry_run=True,
            config=LabConfig(
                ports={"Ag": ("A", 1), "ASC": ("A", 2), "W1": ("B", 0)},
                stages=[blank(), synthesis(1), measure()],
                scans_dir=r"C:\share",
            ),
        )
        sample, bg = lab.sample_paths_for(1, meta={"_bayes_round": 222.0})
        self.assertEqual(Path(sample).name, "Bayes222_Absorbance__0__000222.txt")
        self.assertEqual(Path(sample).parent, Path(r"C:\share"))
        self.assertIn("Bayes222_Absorbance__0__000222_background", Path(bg).name)

    def test_lab_fallback_file_pattern_without_round(self):
        lab = LabExecutor(
            dry_run=True,
            config=LabConfig(
                ports={"Ag": ("A", 1)},
                stages=[measure()],
                scans_dir="scans/tmp",
                file_pattern="exp_{n:03d}.txt",
            ),
        )
        sample, _ = lab.sample_paths_for(3, meta={})
        self.assertEqual(Path(sample).name, "exp_003.txt")


class First20BayesCsvTests(unittest.TestCase):
    def test_csv_has_20_and_sum40(self):
        self.assertTrue(CSV20.is_file())
        pts = load_prescribed_points(CSV20, total_flow=40.0)
        self.assertEqual(len(pts), 20)
        for i, p in enumerate(pts):
            s = sum(float(p[k]) for k in PUMP_ORDER)
            self.assertAlmostEqual(s, 40.0, places=5, msg=f"row {i}")
            self.assertEqual(p["TEOS"], 0.0)
            self.assertGreater(p["Ag"], 0.0)
            self.assertAlmostEqual(p["ASC"], p["Ag"], places=5)

    def test_matches_handoff_paste_order(self):
        import csv
        import re

        handoff = Path(
            r"C:\Users\kupriianenko\Desktop\BAR2_aligned_PCA_handoff_part2_2026-11-25"
            r"\BAR2_aligned_PCA_handoff_part2_2026-11-25\points\all_aligned_pastes.csv"
        )
        if not handoff.is_file():
            self.skipTest("handoff CSV not on this PC")
        with handoff.open(encoding="utf-8") as fh, CSV20.open(encoding="utf-8") as fo:
            rows = list(csv.DictReader(fh))[:20]
            ours = list(csv.DictReader(fo))
        self.assertEqual(len(ours), 20)
        for h, o in zip(rows, ours):
            m = re.search(r"\[([^\]]+)\]", h["paste"])
            hv = [int(float(x)) for x in m.group(1).split(",")]
            ov = [int(float(o[k])) for k in PUMP_ORDER]
            self.assertEqual(hv, ov, f"round {h['round']}")


class PrescribedDryRunCampaignTests(unittest.TestCase):
    def test_replay_campaign_runs_all_stages_and_stops(self):
        """Real ClosedLoopCampaign.start() with dry_run lab — no MF/Ocean hardware."""

        async def _main():
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                ports = {
                    "TEOS": ("A", 0),
                    "Ag": ("A", 1),
                    "ASC": ("A", 2),
                    "Cit": ("A", 3),
                    "PVP": ("A", 4),
                    "PEG": ("A", 5),
                    "KOH": ("A", 6),
                    "CTAB": ("A", 7),
                    "W1": ("B", 0),
                }
                # first 3 of the 20-point CSV
                pts = load_prescribed_points(CSV20, total_flow=40.0)[:3]
                lab = LabExecutor(
                    mf=None,
                    dry_run=True,
                    config=LabConfig(
                        ports=ports,
                        stages=[
                            wash(15, flows={"W1": 25}),
                            blank(),
                            synthesis(70),
                            wait(10),
                            measure(),
                        ],
                        scans_dir=str(td / "scans"),
                    ),
                )
                # schedule shape check (wash/blank/synth/wait/measure)
                sch = lab.build_schedule(pts[0], n=1, tube_index=0)
                kinds_ok = (
                    float(sch.iloc[0]["B0"]) == 25.0
                    and bool(sch.iloc[1]["uvvis_bg"])
                    and float(sch.iloc[2]["A1"]) > 0  # Ag
                    and bool(sch.iloc[4]["uvvis"])
                )
                self.assertTrue(kinds_ok, sch)

                obj = SpectrumObjective(
                    ObjectiveConfig(
                        mode="maximize",
                        metrics=("lambda_max", "intensity_max"),
                        primary="intensity_max",
                        maximize=True,
                        window_nm=(325.0, 850.0),
                    )
                )
                opt = PrescribedPointsOptimizer(
                    pts,
                    total_flow=40.0,
                    stop=StopCriteria(max_points=len(pts), n_no_improve=10**9),
                    history_path=td / "hist.csv",
                )
                camp = ClosedLoopCampaign(
                    lab=lab,
                    objective=obj,
                    optimizer=opt,
                    config=CampaignConfig(campaign_dir=str(td / "camp"), log_print=False),
                )
                task = camp.start()
                await asyncio.wait_for(task, timeout=30)
                self.assertEqual(len(camp.state.points), 3)
                self.assertTrue((td / "camp" / "state.json").exists())
                # manual stop still works when idle
                camp.stop()

        asyncio.run(_main())

    def test_aligned_optimizer_observe_uses_probe_unc_not_fwhm(self):
        opt = AlignedPCAOptimizer(n_init=0, unc_plateau_patience=10**9)
        opt._last_probe_unc = 4.5
        opt.observe(
            {"Ag": 5.0, "ASC": 5.0},
            y=999.0,  # intensity from SpectrumObjective — must be ignored
            metrics={"intensity_max": 999.0, "fwhm": 70.0},
        )
        self.assertEqual(opt.history[-1].y, 4.5)
        self.assertEqual(opt.history[-1].metrics["probe_unc_shape"], 4.5)
        self.assertNotIn("match_score", opt.history[-1].metrics)


if __name__ == "__main__":
    unittest.main(verbosity=2)
