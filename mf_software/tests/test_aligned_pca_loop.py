# -*- coding: utf-8 -*-
"""
Integration checks for Aligned-PCA retrain → next point.

Heavy path (share + recipes) is skipped automatically if C:\\share is absent.
Always runs a tiny synthetic smoke that never touches the kernel Tk stack.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARE = Path(r"C:\share")


class SyntheticAlignedSmoke(unittest.TestCase):
    """In-process fit/predict smoke — no Ocean files, no Tk."""

    def test_surrogate_fit_predict_uncertainty(self):
        from closed_loop.spectral_al.aligned_pca_surrogate import AlignedPCASurrogate
        from closed_loop.spectral_al.config import SpectralALConfig

        rng = np.random.default_rng(0)
        n, d = 40, 6
        X = rng.dirichlet(np.ones(d), size=n)
        wl = np.arange(325.0, 851.0, 1.0)
        # fake LSPR-ish peaks so alive gate can fire
        Y = np.zeros((n, len(wl)))
        for i in range(n):
            l0 = 400.0 + 30.0 * X[i, 0]
            amp = 0.5 + 1.5 * X[i, 0]
            Y[i] = amp * np.exp(-0.5 * ((wl - l0) / 25.0) ** 2) + 0.02 * rng.normal(size=len(wl))

        cfg = SpectralALConfig()
        model = AlignedPCASurrogate.fit(X, Y, wl, cfg=cfg, pca_k=3)
        self.assertGreaterEqual(int(model.n_teachers), 5)
        # Handoff algorithm: sklearn PCA + Matérn GPR (not NumpyGP fallback).
        from sklearn.decomposition import PCA
        from sklearn.gaussian_process import GaussianProcessRegressor

        self.assertIsInstance(model.pca, PCA)
        self.assertTrue(model.gps_z)
        self.assertIsInstance(model.gps_z[0], GaussianProcessRegressor)
        self.assertIsInstance(model.gp_I, GaussianProcessRegressor)
        unc = model.uncertainty_shape(X[:5])
        self.assertEqual(unc.shape, (5,))
        self.assertTrue(np.all(np.isfinite(unc)))
        # EVR path needs posterior cov from sklearn GPR
        from closed_loop.spectral_al.aligned_pca_surrogate import score_aligned_evr
        from closed_loop.spectral_al.acquisition import make_probe

        probe = make_probe(X, n=32, seed=7, min_dist=0.02, ag_min=0.05)
        scores, parts = score_aligned_evr(model, X[:8], probe)
        self.assertEqual(scores.shape, (8,))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertIn("probe_unc_shape_mean", parts)

    def test_velocities_roundtrip_total_40(self):
        from closed_loop.velocities import velocities_to_flows, PUMP_ORDER

        vel = [0, 275, 275, 227, 0, 240, 257, 0]
        flows = velocities_to_flows(vel, total_flow=40.0)
        self.assertAlmostEqual(sum(flows[k] for k in PUMP_ORDER), 40.0, places=6)


@unittest.skipUnless(SHARE.is_dir(), "C:\\share not present")
class ShareDatasetAndSuggest(unittest.TestCase):
    """Real share + handoff recipes: rebuild dataset, suggest twice via worker."""

    @classmethod
    def setUpClass(cls):
        art = ROOT / "campaign_runs" / "spectral_al_artifacts" / "al_rounds" / "aligned_pca"
        if not art.is_dir() or not any(art.glob("round_*")):
            raise unittest.SkipTest("handoff al_rounds not installed under campaign_runs/")
        cls._al_root = ROOT / "campaign_runs" / "spectral_al_artifacts" / "al_rounds"
        cls._created_rounds: list[int] = []

    @classmethod
    def tearDownClass(cls):
        """Drop unmeasured proposals created by tests so campaign continues at Bayes 222."""
        for bid in getattr(cls, "_created_rounds", []):
            rid = f"{bid:03d}"
            for p in (
                cls._al_root / "aligned_pca" / f"round_{rid}",
                cls._al_root / f"round_{rid}",
            ):
                if p.is_dir():
                    import shutil

                    shutil.rmtree(p, ignore_errors=True)

    def test_load_dataset_has_bayes(self):
        from closed_loop.spectral_al.config import SpectralALConfig
        from closed_loop.spectral_al.data import load_dataset

        cfg = SpectralALConfig()
        self.assertEqual(Path(cfg.share_dir), SHARE)
        ds = load_dataset(cfg, rebuild=True)
        X = np.asarray(ds["X"], float)
        kinds = list(ds["kinds"])
        n_bayes = sum(1 for k in kinds if k == "bayes")
        n_chem = sum(1 for k in kinds if k == "chemixtry")
        print(f"[test] n_train={len(X)} bayes={n_bayes} chem={n_chem}")
        self.assertGreaterEqual(n_bayes, 40, "expected handoff Bayes recipes 172..221")
        self.assertGreaterEqual(len(X), 40)
        # cache hit path
        ds2 = load_dataset(cfg, rebuild=False)
        self.assertEqual(len(ds2["X"]), len(X))

    def test_worker_suggest_twice_increments_round(self):
        """Subprocess isolation — the path ClosedLoopCampaign uses for Bayes suggest."""
        os.environ["SPECTRAL_AL_FAST"] = "1"
        worker = ROOT / "closed_loop" / "_aligned_pca_worker.py"
        rounds = []
        for i in range(2):
            with tempfile.TemporaryDirectory() as td:
                inp = Path(td) / "in.json"
                outp = Path(td) / "out.json"
                inp.write_text(
                    json.dumps({"acq": "local_unc", "no_rebuild": True}),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [sys.executable, str(worker), str(inp), str(outp)],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    cwd=str(ROOT),
                    env={
                        **os.environ,
                        "PYTHONPATH": str(ROOT),
                        "MPLBACKEND": "Agg",
                        "SPECTRAL_AL_FAST": "1",
                        "OMP_NUM_THREADS": "1",
                        "MKL_THREADING_LAYER": "SEQUENTIAL",
                        "KMP_DUPLICATE_LIB_OK": "TRUE",
                        "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                    },
                )
                err_body = ""
                if outp.exists():
                    err_body = outp.read_text(encoding="utf-8")[-1500:]
                if proc.returncode != 0 or not outp.exists():
                    self.fail(
                        f"worker #{i+1} failed code={proc.returncode}\n"
                        f"stdout={proc.stdout[-1000:]}\nstderr={proc.stderr[-1000:]}\n"
                        f"out={err_body}"
                    )
                data = json.loads(err_body or outp.read_text(encoding="utf-8"))
                self.assertTrue(data.get("ok"), data)
                self.assertEqual(len(data["selected_velocities"]), 8)
                self.assertTrue(all(isinstance(v, (int, float)) for v in data["selected_velocities"]))
                rounds.append(int(data["round"]))
                self._created_rounds.append(int(data["round"]))
                print(f"[test] suggest #{i+1} round={data['round']} vel={data['selected_velocities']}")
        self.assertEqual(rounds[1], rounds[0] + 1, "second suggest must advance round id")

    def test_optimizer_suggest_rebuild_flows_sum40(self):
        """Campaign path: AlignedPCAOptimizer.suggest → subprocess rebuild + flows@40."""
        from closed_loop.aligned_pca_optimizer import AlignedPCAOptimizer
        from closed_loop.velocities import PUMP_ORDER

        opt = AlignedPCAOptimizer(
            n_init=0,
            total_flow=40.0,
            acq_mode="global_evr",
            worker_timeout_s=600.0,
            unc_plateau_patience=10**9,  # never stop mid-test
        )
        row = opt.suggest()
        self.assertEqual(row.get("_phase"), "aligned_pca")
        total = sum(float(row.get(k, 0.0)) for k in PUMP_ORDER)
        self.assertAlmostEqual(total, 40.0, places=5)
        self.assertEqual(opt.acq_mode, "global_evr")
        # probe unc tracked for plateau stop
        st = opt.status()
        self.assertIn("probe_unc_shape", st)
        art = self._al_root / "aligned_pca"
        ids = []
        for p in art.glob("round_*/next_point.json"):
            try:
                ids.append(int(p.parent.name.split("_")[1]))
            except Exception:
                pass
        if ids:
            self._created_rounds.append(max(ids))
        print(
            f"[test] optimizer flows total={total:.4f} phase={row.get('_phase')} "
            f"probe_unc={st.get('probe_unc_shape')}"
        )

    def test_prescribed_first_bayes_csv_loads(self):
        from closed_loop.velocities import load_prescribed_points, PUMP_ORDER

        csv_path = ROOT / "examples" / "bayes_first_points_replay.csv"
        self.assertTrue(csv_path.is_file())
        pts = load_prescribed_points(csv_path, total_flow=40.0)
        self.assertEqual(len(pts), 20)
        self.assertAlmostEqual(sum(pts[0][k] for k in PUMP_ORDER), 40.0, places=5)
        self.assertAlmostEqual(sum(pts[19][k] for k in PUMP_ORDER), 40.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
