# -*- coding: utf-8 -*-
"""Unit tests for closed_loop package (no hardware)."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import numpy as np

from closed_loop import (
    ClosedLoopCampaign,
    CampaignConfig,
    LabConfig,
    LabExecutor,
    LabStage,
    ObjectiveConfig,
    SpectrumObjective,
    TargetSpec,
    RandomSearchOptimizer,
    StopCriteria,
    FlowRules,
    ChemistrySpec,
    peak_features,
    parse_spectrum_file,
)


class TestSpectrumMetrics(unittest.TestCase):
    def test_peak_and_fwhm(self):
        wl = np.linspace(400, 800, 401)
        y = 1.5 * np.exp(-0.5 * ((wl - 520.0) / 20.0) ** 2)
        feats = peak_features(wl, y, window=(450, 600))
        self.assertTrue(feats["valid"])
        self.assertAlmostEqual(feats["lambda_max"], 520.0, delta=1.0)
        self.assertAlmostEqual(feats["intensity_max"], 1.5, delta=0.05)
        # Gaussian FWHM ≈ 2.355 * sigma
        self.assertAlmostEqual(feats["fwhm"], 2.355 * 20.0, delta=2.0)

    def test_parse_our_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "exp.txt"
            wl = np.linspace(400, 700, 31)
            y = np.linspace(0.1, 0.5, 31)
            with open(p, "w", encoding="utf-8") as f:
                f.write("Ocean Optics spectrum file (absorbance)\n")
                f.write("\t" + "\t".join(f"{w:.3f}".replace(".", ",") for w in wl) + "\n")
                for _ in range(3):
                    f.write(
                        "2026-01-01 00:00:00.000\t0,0\t"
                        + "\t".join(f"{v:.2f}".replace(".", ",") for v in y)
                        + "\n"
                    )
            wl2, scans = parse_spectrum_file(p)
            self.assertEqual(len(wl2), 31)
            self.assertEqual(scans.shape, (3, 31))


def _write_gauss(path: Path, center=500.0, height=1.0, sigma=15.0):
    wl = np.linspace(400, 800, 201)
    y = height * np.exp(-0.5 * ((wl - center) / sigma) ** 2)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Ocean Optics spectrum file (test)\n")
        f.write("\t" + "\t".join(f"{w:.3f}" for w in wl) + "\n")
        f.write("t\t0\t" + "\t".join(f"{v:.4f}" for v in y) + "\n")


class TestObjective(unittest.TestCase):
    def test_primary_selection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.txt"
            _write_gauss(p, center=500.0, height=1.0)
            obj = SpectrumObjective(
                ObjectiveConfig(
                    metrics=("lambda_max", "intensity_max", "fwhm"),
                    primary="lambda_max",
                    maximize=False,
                    window_nm=(450, 550),
                )
            )
            feats = obj.evaluate(p)
            self.assertTrue(feats.valid)
            self.assertEqual(feats.primary, "lambda_max")
            self.assertAlmostEqual(feats.y, feats.metrics["lambda_max"], places=6)

    def test_target_match_score(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.txt"
            _write_gauss(p, center=520.0, height=0.8, sigma=20.0)
            obj = SpectrumObjective(
                ObjectiveConfig(
                    mode="target",
                    target=TargetSpec(
                        lambda_nm=520.0,
                        lambda_tol_nm=10.0,
                        intensity=0.8,
                        intensity_tol=0.1,
                        intensity_at="peak",
                        intensity_min=0.5,
                        fwhm_max=80.0,
                    ),
                    window_nm=(450, 600),
                )
            )
            feats = obj.evaluate(p)
            self.assertTrue(feats.valid)
            self.assertEqual(feats.primary, "match_score")
            self.assertGreater(feats.y, 0.7)
            self.assertTrue(feats.gates_ok)


class TestFlowRules(unittest.TestCase):
    def test_ag_asc_equal_total_and_min(self):
        rules = FlowRules(
            total_flow=40.0,
            always_on=("Ag", "ASC"),
            ratios={"Ag": 1, "ASC": 1},
            min_fraction_if_on=0.10,
        )
        out = rules.project({"Ag": 12.0, "ASC": 5.0, "Cit": 2.0, "PVP": 17.0})
        self.assertAlmostEqual(out["Ag"], out["ASC"], places=5)
        self.assertAlmostEqual(sum(v for k, v in out.items() if not str(k).startswith("_")), 40.0, places=4)
        self.assertGreaterEqual(out["Ag"], 4.0 - 1e-6)
        self.assertTrue(out["Cit"] == 0.0 or out["Cit"] >= 4.0 - 1e-6)
        self.assertTrue(out["PVP"] == 0.0 or out["PVP"] >= 4.0 - 1e-6)

    def test_aligned_pca_rejects_sub_min_paste(self):
        """Bayes must not emit / accept paste with channel <10% (handoff filter)."""
        from closed_loop.aligned_pca_optimizer import (
            AlignedPCAOptimizer,
            _paste_min_on_ok,
        )
        from closed_loop.chemistry import ChemistrySpec

        chem = ChemistrySpec(
            reagents=["Ag", "ASC", "Cit", "PVP", "PEG", "KOH", "CTAB"],
            total_flow=40.0,
            always_on=("Ag", "ASC"),
            ratios={"Ag": 1, "ASC": 1},
            min_fraction_if_on=0.10,
        )
        # 50/650 ≈ 7.7% — invalid; handoff would never keep this paste
        bad = [0, 200, 200, 50, 50, 50, 100, 0]
        self.assertFalse(_paste_min_on_ok(bad, 0.10))
        opt = AlignedPCAOptimizer(chemistry=chem, n_init=0)
        with self.assertRaises(RuntimeError):
            opt._flows_from_paste(bad)

        # all on ≥10% of sum
        good = [0, 200, 200, 120, 120, 120, 120, 120]
        self.assertTrue(_paste_min_on_ok(good, 0.10))
        flows = opt._flows_from_paste(good)
        self.assertAlmostEqual(sum(flows.values()), 40.0, places=5)
        self.assertAlmostEqual(flows["Ag"], flows["ASC"], places=5)
        self.assertEqual(flows["TEOS"], 0.0)
        for k, v in flows.items():
            if k == "TEOS":
                continue
            if v > 1e-9:
                self.assertGreaterEqual(v, 4.0 - 1e-6, msg=k)
        self.assertTrue(chem.ok({k: flows[k] for k in chem.var_names()}))

    def test_ratio_one_to_two(self):
        rules = FlowRules(
            total_flow=30.0,
            always_on=("Ag", "ASC"),
            ratios={"Ag": 1, "ASC": 2},
            min_fraction_if_on=0.0,
        )
        out = rules.project({"Ag": 10.0, "ASC": 10.0, "Cit": 10.0})
        self.assertAlmostEqual(out["ASC"], 2.0 * out["Ag"], places=4)
        self.assertAlmostEqual(out["Ag"] + out["ASC"] + out["Cit"], 30.0, places=4)

    def test_always_on_never_zero(self):
        rules = FlowRules(
            total_flow=40.0,
            always_on=("Ag", "ASC"),
            ratios={"Ag": 1, "ASC": 1},
        )
        out = rules.project({"Ag": 0.0, "ASC": 0.0, "Cit": 40.0})
        self.assertGreater(out["Ag"], 0.0)
        self.assertAlmostEqual(out["Ag"], out["ASC"], places=5)


class TestChemistrySpec(unittest.TestCase):
    def test_install_and_ihs_feasible(self):
        chem = ChemistrySpec(
            reagents={"Ag": 0, "ASC": 1, "Cit": 2},
            total_flow=30.0,
            always_on=("Ag", "ASC"),
            ratios={"Ag": 1, "ASC": 1},
            min_fraction_if_on=0.10,
            bounds={"Ag": (3, 20), "ASC": (3, 20), "Cit": (0, 20)},
        )
        gen = chem.make_recipe_gen(
            time=1.0,
            data_dir=str(Path(tempfile.mkdtemp()) / "rg"),
            minimize=False,
            random_state=1,
        )
        samples = gen._ihs(5)
        for row in samples:
            d = {n: float(v) for n, v in zip(gen.var_names, row)}
            self.assertTrue(chem.ok(d), d)
            self.assertAlmostEqual(d["Ag"], d["ASC"], places=3)


class TestCampaignControl(unittest.TestCase):
    def test_pause_resume_stop_and_load(self):
        async def _main():
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                lab = LabExecutor(
                    mf=None,
                    config=LabConfig(
                        reagents={"A": 0, "B": 1},
                        scans_dir=str(td / "scans"),
                        wash_before_s=0.0,
                        wash_after_s=0.0,
                        synth_time_s=1.0,
                        water_flush_s=0.0,
                        settle_s=0.0,
                    ),
                    dry_run=True,
                )
                obj = SpectrumObjective(
                    ObjectiveConfig(
                        metrics=("intensity_max",),
                        primary="intensity_max",
                        maximize=True,
                        window_nm=(400, 800),
                    )
                )
                opt = RandomSearchOptimizer(
                    bounds={"A": (0.0, 10.0), "B": (0.0, 10.0)},
                    stop=StopCriteria(max_points=20, n_no_improve=100, maximize=True),
                    random_state=0,
                    history_path=td / "hist.csv",
                )
                camp = ClosedLoopCampaign(
                    lab=lab,
                    objective=obj,
                    optimizer=opt,
                    config=CampaignConfig(campaign_dir=str(td / "camp"), log_print=False),
                )
                task = camp.start()
                await asyncio.sleep(0.05)
                camp.pause()
                self.assertEqual(camp.status()["control"], "paused")
                camp.resume()
                await asyncio.sleep(0.2)
                camp.stop()
                await asyncio.wait_for(task, timeout=5)
                self.assertGreaterEqual(len(camp.state.points), 1)
                self.assertTrue((td / "camp" / "state.json").exists())

                # resume load
                opt2 = RandomSearchOptimizer(
                    bounds={"A": (0.0, 10.0), "B": (0.0, 10.0)},
                    stop=StopCriteria(max_points=3, n_no_improve=100, maximize=True),
                    random_state=1,
                    history_path=td / "hist2.csv",
                )
                camp2 = ClosedLoopCampaign(
                    lab=LabExecutor(
                        mf=None,
                        config=LabConfig(
                            reagents={"A": 0, "B": 1},
                            scans_dir=str(td / "scans2"),
                            wash_before_s=0.0,
                            wash_after_s=0.0,
                            synth_time_s=1.0,
                            water_flush_s=0.0,
                            settle_s=0.0,
                        ),
                        dry_run=True,
                    ),
                    objective=obj,
                    optimizer=opt2,
                    config=CampaignConfig(campaign_dir=str(td / "camp"), log_print=False),
                )
                n = camp2.load()
                self.assertGreaterEqual(n, 1)
                self.assertEqual(camp2.lab._n, max(p["n"] for p in camp2.state.points))

        asyncio.run(_main())


class TestLabStages(unittest.TestCase):
    def test_default_stages_has_blank_not_dark(self):
        from closed_loop.lab import default_stages

        stages = default_stages(wash_before_s=1, wash_after_s=1, synth_time_s=1, water_flush_s=0, settle_s=0)
        self.assertTrue(any(s.kind == "blank" for s in stages))
        self.assertTrue(any(s.kind == "synth" for s in stages))
        self.assertTrue(any(s.kind == "acquire" for s in stages))

    def test_multi_pump_wash_schedule(self):
        lab = LabExecutor(
            mf=None,
            dry_run=True,
            config=LabConfig(
                reagents={"A": 0, "B": 1},
                stages=[
                    LabStage.wash(15, flows={7: 8.0, 3: 5.0}),
                    LabStage.blank(),  # optional — only if user adds it
                    LabStage.synthesis(30),
                    LabStage.wait(2),
                    LabStage.measure(),
                    LabStage.wash(25, pump=7, speed=12.0),
                ],
                scans_dir="scans_tmp_unused",
            ),
        )
        sch = lab.build_schedule({"A": 1.0, "B": 2.0}, n=1, tube_index=3)
        self.assertEqual(len(sch), 6)
        self.assertAlmostEqual(float(sch.iloc[0]["7"]), 8.0)
        self.assertAlmostEqual(float(sch.iloc[0]["3"]), 5.0)
        self.assertTrue(bool(sch.iloc[1]["uvvis_bg"]))
        self.assertAlmostEqual(float(sch.iloc[2]["0"]), 1.0)
        self.assertTrue(bool(sch.iloc[4]["uvvis"]))

    def test_multihead_named_wash_and_synth(self):
        from closed_loop.ports import normalize_port

        self.assertEqual(normalize_port("B3"), ("B", 3))
        self.assertEqual(normalize_port(("A", 1)), ("A", 1))

        # ports = wiring only; reagents/wash = names only
        ports = {
            "Ag": ("A", 0),
            "ASC": ("A", 1),
            "KOH": ("B", 0),
            "CTAB": ("B", 1),
            "W1": ("A", 5),
            "W2": ("A", 6),
            "W3": ("B", 4),
        }
        lab = LabExecutor(
            mf=None,
            dry_run=True,
            config=LabConfig(
                reagents=["Ag", "ASC", "KOH", "CTAB"],
                ports=ports,
                stages=[
                    LabStage.wash(30, flows={"W1": 20.0, "W2": 20.0, "W3": 40.0}),
                    LabStage.blank(),
                    LabStage.synthesis(70),
                    LabStage.measure(),
                ],
                scans_dir="scans_tmp_unused",
            ),
        )
        self.assertTrue(lab.config.multihead())
        sch = lab.build_schedule(
            {"Ag": 5.0, "ASC": 5.0, "KOH": 10.0, "CTAB": 20.0},
            n=1,
            tube_index=2,
        )
        self.assertAlmostEqual(float(sch.iloc[0]["A5"]), 20.0)
        self.assertAlmostEqual(float(sch.iloc[0]["A6"]), 20.0)
        self.assertAlmostEqual(float(sch.iloc[0]["B4"]), 40.0)
        self.assertAlmostEqual(float(sch.iloc[2]["A0"]), 5.0)
        self.assertAlmostEqual(float(sch.iloc[2]["A1"]), 5.0)
        self.assertAlmostEqual(float(sch.iloc[2]["B0"]), 10.0)
        self.assertAlmostEqual(float(sch.iloc[2]["B1"]), 20.0)
        self.assertEqual(int(sch.iloc[2]["index"]), 2)

        chem = ChemistrySpec(
            reagents=["Ag", "ASC", "KOH", "CTAB"],
            total_flow=40.0,
            always_on=("Ag", "ASC"),
            ratios={"Ag": 1, "ASC": 1},
            bounds={"Ag": (4, 28), "ASC": (4, 28), "KOH": (0, 28), "CTAB": (0, 28)},
        )
        self.assertEqual(chem.var_names(), ["Ag", "ASC", "KOH", "CTAB"])
        self.assertEqual(chem.reagents_for_recipe_gen()["KOH"], 2)


class TestRecipeGenIHSThenBO(unittest.TestCase):
    def test_ihs_pool_then_bo_phase(self):
        from helper import RecipeGen
        from closed_loop import RecipeGenOptimizer

        with tempfile.TemporaryDirectory() as td:
            chem = ChemistrySpec(
                reagents={"A": 0, "B": 1, "C": 2},
                total_flow=10.0,
                always_on=("A", "B"),
                ratios={"A": 1, "B": 1},
                min_fraction_if_on=0.10,
                bounds={"A": (1, 8), "B": (1, 8), "C": (0, 8)},
            )
            gen = chem.make_recipe_gen(
                time=1.0,
                data_dir=str(Path(td) / "rg"),
                minimize=False,
                random_state=0,
            )
            opt = RecipeGenOptimizer(
                gen,
                n_init=3,
                stop=StopCriteria(max_points=5, n_no_improve=50, maximize=True),
                history_path=str(Path(td) / "h.csv"),
                chemistry=chem,
            )
            xs = [opt.suggest() for _ in range(3)]
            self.assertTrue(all(x.get("_phase") == "ihs" for x in xs))
            self.assertEqual(len(opt._ihs_queue), 0)
            for x in xs:
                self.assertTrue(chem.ok(x))
                self.assertAlmostEqual(x["A"], x["B"], places=3)
                self.assertAlmostEqual(x["A"] + x["B"] + x["C"], 10.0, places=3)
            for i, x in enumerate(xs):
                opt.observe(x, y=float(i + 1), metrics={"intensity_max": float(i + 1)})
            self.assertEqual(opt.phase, "bo")
            x_bo = opt.suggest()
            self.assertEqual(x_bo.get("_phase"), "bo")
            self.assertIn("A", x_bo)
            self.assertTrue(chem.ok(x_bo))


class TestCampaignDryRun(unittest.TestCase):
    def test_loop_stops(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            lab = LabExecutor(
                mf=None,
                config=LabConfig(
                    reagents={"A": 0, "B": 1},
                    scans_dir=str(td / "scans"),
                    wash_before_s=0.0,
                    wash_after_s=0.0,
                    synth_time_s=1.0,
                    water_flush_s=0.0,
                    settle_s=0.0,
                ),
                dry_run=True,
            )
            obj = SpectrumObjective(
                ObjectiveConfig(
                    metrics=("lambda_max", "intensity_max", "fwhm"),
                    primary="intensity_max",
                    maximize=True,
                    window_nm=(400, 800),
                )
            )
            opt = RandomSearchOptimizer(
                bounds={"A": (0.0, 10.0), "B": (0.0, 10.0)},
                stop=StopCriteria(max_points=3, n_no_improve=100, eps=0.0, maximize=True),
                random_state=1,
                history_path=td / "hist.csv",
            )
            camp = ClosedLoopCampaign(
                lab=lab,
                objective=obj,
                optimizer=opt,
                config=CampaignConfig(campaign_dir=str(td / "camp"), log_print=False),
            )
            state = asyncio.run(camp.run())
            self.assertEqual(len(state.points), 3)
            self.assertTrue((td / "camp" / "state.json").exists())
            self.assertTrue((td / "camp" / "points.csv").exists())
            self.assertTrue((td / "camp" / "schedules" / "exp_001.csv").exists())
            self.assertTrue(any(Path(p["sample_path"]).exists() for p in state.points))


if __name__ == "__main__":
    unittest.main()
