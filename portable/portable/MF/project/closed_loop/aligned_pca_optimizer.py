# -*- coding: utf-8 -*-
"""
Aligned-PCA Bayes optimizer (handoff algorithm) for ClosedLoopCampaign.

Suggest runs in a **subprocess** so Jupyter kernel stays up.

Acquisition (handoff default): ``global_evr`` — pick points that cut probe unc.
Closed-loop stop: unc → plateau (relative drop of probe_unc_shape below eps
for ``unc_plateau_patience`` steps), plus max_points. Human can still camp.stop().

Does **not** optimize FWHM / λ-match; those belong to RecipeGen target mode only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .optimizer import StopCriteria, _BaseOptimizer
from .spectral_al.paste import PUMP_ORDER
from .velocities import velocities_to_flows


def _paste_min_on_ok(
    values: list[float] | np.ndarray, min_frac: float = 0.10, *, eps: float = 1e-12
) -> bool:
    """
    Handoff rule: every channel is either off or ≥ min_frac of the sum.
    Same idea as ``satisfies_min_on_frac`` / paste export — Bayes must not emit
    sub-threshold channels (do not «snap to 0» after the fact).
    """
    v = np.asarray(values, float)
    v = np.maximum(v, 0.0)
    s = float(v.sum())
    if s <= 0:
        return False
    for x in v:
        if x <= eps:
            continue
        if x / s < float(min_frac) - 1e-9:
            return False
    return True


class AlignedPCAOptimizer(_BaseOptimizer):
    """
    After optional IHS warm-start (via recipe_gen), suggest next point with
    ``next_point_aligned_pca`` in a child process, then rescale paste → total_flow.
    """

    def __init__(
        self,
        *,
        recipe_gen=None,
        chemistry=None,
        n_init: int = 0,
        total_flow: float | None = None,
        stop: StopCriteria | None = None,
        history_path: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
        share_dir: str | Path | None = None,
        acq_mode: str = "global_evr",
        worker_timeout_s: float = 300.0,
        # unc → plateau (minimize probe_unc_shape_mean)
        unc_plateau_eps: float = 0.05,
        unc_plateau_patience: int = 6,
        unc_plateau_min_points: int = 8,
    ):
        # Stop: max_points + unc plateau. maximize/n_no_improve forced —
        # scalar y is probe_unc (minimize); intensity from Objective must not stop AL.
        st = stop or StopCriteria(max_points=80)
        st.n_no_improve = 10**9
        st.maximize = False
        super().__init__(stop=st, history_path=history_path)
        self.gen = recipe_gen
        self.chemistry = chemistry
        self.n_init = max(0, int(n_init))
        if total_flow is not None:
            self.total_flow = float(total_flow)
        elif chemistry is not None:
            self.total_flow = float(chemistry.total_flow)
        else:
            self.total_flow = 40.0
        self.acq_mode = str(acq_mode or "global_evr")
        self.worker_timeout_s = float(worker_timeout_s)
        # resolve() so the subprocess worker does not depend on Jupyter cwd
        self.artifacts_dir = Path(
            artifacts_dir or "campaign_runs/spectral_al_artifacts/al_rounds/aligned_pca"
        ).resolve()
        # None → worker uses SpectralALConfig default (C:\share)
        self.share_dir = Path(share_dir).resolve() if share_dir else None
        self.unc_plateau_eps = float(unc_plateau_eps)
        self.unc_plateau_patience = max(2, int(unc_plateau_patience))
        self.unc_plateau_min_points = max(1, int(unc_plateau_min_points))
        self.phase = "ihs" if self.n_init > 0 else "aligned_pca"
        self._ihs_queue: list[dict[str, float]] = []
        self._ihs_built = False
        self._tube_counter = 0
        self._last_probe_unc: float | None = None
        self._last_evr: float | None = None
        self._last_round: int | None = None
        self._probe_unc_hist: list[float] = []
        self._plateau_streak = 0
        if self.chemistry is not None and self.gen is not None:
            if getattr(self.gen, "_chemistry", None) is None:
                self.chemistry.install(self.gen)

    def _row_meta(self, row: dict[str, float], phase: str) -> dict[str, float]:
        out = dict(row)
        # synth duration lives in Lab stages (synthesis(SYNTH_S)), not here
        out["_tube_index"] = float(self._tube_counter)
        self._tube_counter += 1
        out["_phase"] = phase
        if self._last_probe_unc is not None:
            out["_probe_unc_shape"] = float(self._last_probe_unc)
        if self._last_evr is not None:
            out["_evr_primary"] = float(self._last_evr)
        if self._last_round is not None:
            out["_bayes_round"] = float(self._last_round)
        return out

    def _ensure_ihs(self) -> None:
        if self._ihs_built or self.n_init <= 0 or self.gen is None:
            self._ihs_built = True
            return
        samples = self.gen._ihs(self.n_init)
        self._ihs_queue = []
        for vec in samples:
            row = {n: float(v) for n, v in zip(self.gen.var_names, vec)}
            if self.chemistry is not None:
                row = self.chemistry.canonicalize(row)
            self._ihs_queue.append(self._row_meta(row, "ihs"))
        self._ihs_built = True
        self.phase = "ihs"
        print(f"[AlignedPCA] IHS queue={len(self._ihs_queue)}")

    def suggest(self) -> dict[str, float]:
        self._ensure_ihs()
        if self._ihs_queue:
            self.phase = "ihs"
            return dict(self._ihs_queue.pop(0))

        self.phase = "aligned_pca"
        try:
            paste_vel = self._suggest_aligned_subprocess()
            flows = self._flows_from_paste(paste_vel)
        except Exception as e:
            print(f"[AlignedPCA] reject/fallback ({e!r})")
            return self._fallback_suggest()
        return self._row_meta(flows, "aligned_pca")

    def _min_frac(self) -> float:
        if self.chemistry is not None:
            return float(self.chemistry.min_fraction_if_on)
        return 0.10

    def _flows_from_paste(self, paste_vel: list[float]) -> dict[str, float]:
        """
        Paste → lab flows @ total_flow, handoff constraints intact.

        Worker already filters free-norm via min-on + export-consistent.
        Here we **reject** (raise) if paste/lab flows still violate min-on —
        never silently zero a channel that was «on» (that was the wrong fix).
        """
        min_frac = self._min_frac()
        vel = [float(v) for v in paste_vel]
        if len(vel) != len(PUMP_ORDER):
            raise RuntimeError(f"bad paste len {len(vel)}")
        # TEOS must be off in Bayes paste
        vel[0] = 0.0
        if not _paste_min_on_ok(vel, min_frac):
            raise RuntimeError(
                f"paste has channel <{min_frac:.0%} of sum: "
                f"{[int(v) for v in vel]}"
            )

        flows = velocities_to_flows(vel, total_flow=self.total_flow)
        flows["TEOS"] = 0.0
        # ASC = Ag (handoff); renormalize — keep on/off pattern
        flows["ASC"] = float(flows["Ag"])
        s = float(sum(flows[k] for k in PUMP_ORDER))
        if s <= 0:
            raise RuntimeError("empty flows after paste")
        scale = float(self.total_flow) / s
        flows = {k: float(flows[k]) * scale for k in PUMP_ORDER}
        flows["TEOS"] = 0.0

        if not _paste_min_on_ok([flows[k] for k in PUMP_ORDER], min_frac):
            raise RuntimeError(
                f"lab flows have channel <{min_frac:.0%} after rescale: "
                f"{{{', '.join(f'{k}:{flows[k]:.3g}' for k in PUMP_ORDER)}}}"
            )
        if self.chemistry is not None:
            core = {k: float(flows.get(k, 0.0)) for k in self.chemistry.var_names()}
            if not self.chemistry.ok(core):
                raise RuntimeError(f"chemistry.ok failed after paste: {core}")
        return flows

    def _fallback_suggest(self) -> dict[str, float]:
        if self.gen is None:
            raise RuntimeError(
                "AlignedPCA worker failed and no recipe_gen for fallback. "
                "Check spectral_share dataset / artifacts."
            )
        results = self.gen._read_results()
        X, _y = self.gen._xy_from_results(results)
        excl = {tuple(np.round(x, 6)) for x in np.asarray(X, float)} if X is not None else set()
        samples = self.gen._ihs(1, exclude=excl)
        row = {n: float(v) for n, v in zip(self.gen.var_names, samples[0])}
        if self.chemistry is not None:
            # IHS from chem-installed RecipeGen — canonicalize only repairs sampling noise
            row = self.chemistry.canonicalize(row)
            if not self.chemistry.ok(row):
                raise RuntimeError(f"fallback IHS not chemistry-feasible: {row}")
        row = {**{k: 0.0 for k in PUMP_ORDER if k not in row}, **row}
        row["TEOS"] = 0.0
        return self._row_meta(row, "aligned_pca_fallback")

    def _suggest_aligned_subprocess(self) -> list[float]:
        """Return 8 paste velocities [TEOS..CTAB] from child process."""
        worker = Path(__file__).resolve().parent / "_aligned_pca_worker.py"
        # Rebuild each suggest so newly measured Bayes* in share_dir enter the train set.
        payload = {
            "acq": self.acq_mode,
            "artifacts_dir": str(self.artifacts_dir),
            "no_rebuild": False,
            "fast": True,
        }
        if self.share_dir is not None:
            payload["share_dir"] = str(self.share_dir)
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.json"
            outp = Path(td) / "out.json"
            inp.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [sys.executable, str(worker), str(inp), str(outp)]
            env = {
                **os.environ,
                "MKL_THREADING_LAYER": "SEQUENTIAL",
                "KMP_DUPLICATE_LIB_OK": "TRUE",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MPLBACKEND": os.environ.get("MPLBACKEND") or "Agg",
            }
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.worker_timeout_s,
                env=env,
            )
            if proc.returncode != 0 or not outp.exists():
                err = (proc.stderr or proc.stdout or "")[-800:]
                raise RuntimeError(f"code={proc.returncode} {err}")
            data = json.loads(outp.read_text(encoding="utf-8"))
            if not data.get("ok"):
                raise RuntimeError(data.get("error", "worker ok=false"))
            vel = data["selected_velocities"]
            if len(vel) != len(PUMP_ORDER):
                raise RuntimeError(f"bad paste len {len(vel)}")
            self._ingest_unc_from_worker(data)
            print(
                f"[AlignedPCA] paste={[int(v) for v in vel]} "
                f"round={data.get('round')} score={data.get('score')} "
                f"probe_unc={self._last_probe_unc} evr={self._last_evr}"
            )
            return [float(v) for v in vel]

    def _ingest_unc_from_worker(self, data: dict[str, Any]) -> None:
        unc = data.get("probe_unc_shape_mean")
        if unc is None or (isinstance(unc, float) and unc != unc):
            # fallback: EVR small ≈ unc already low; still track something finite
            unc = data.get("evr_primary", data.get("score"))
        try:
            unc_f = float(unc)
        except (TypeError, ValueError):
            unc_f = float("nan")
        if np.isfinite(unc_f):
            self._last_probe_unc = unc_f
            self._probe_unc_hist.append(unc_f)
            self._update_plateau(unc_f)
        try:
            self._last_evr = float(data.get("evr_primary"))
        except (TypeError, ValueError):
            self._last_evr = None
        try:
            self._last_round = int(data.get("round"))
        except (TypeError, ValueError):
            self._last_round = None

    def _update_plateau(self, unc: float) -> None:
        hist = self._probe_unc_hist
        if len(hist) < 2:
            self._plateau_streak = 0
            return
        prev = float(hist[-2])
        # relative drop of unc; plateau when drop is tiny
        denom = max(abs(prev), 1e-12)
        rel_drop = (prev - unc) / denom
        if rel_drop <= self.unc_plateau_eps:
            self._plateau_streak += 1
        else:
            self._plateau_streak = 0
        if (
            len(hist) >= self.unc_plateau_min_points
            and self._plateau_streak >= self.unc_plateau_patience
        ):
            self.request_stop(
                f"unc plateau: probe_unc_shape Δrel≤{self.unc_plateau_eps} "
                f"for {self._plateau_streak} steps (unc={unc:.4g})"
            )
            print(f"[AlignedPCA] STOP — {self._extra_reason}")

    def observe(
        self,
        x: dict[str, float],
        y: float | None,
        *,
        metrics: dict[str, float] | None = None,
        meta: dict[str, Any] | None = None,
        failed: bool = False,
    ) -> None:
        """
        Prefer probe unc as the tracked y (minimize → unc fall / plateau).
        SpectrumObjective metrics (λ, I, alive) stay in ``metrics`` for logs only.
        """
        m = dict(metrics or {})
        if self._last_probe_unc is not None:
            m["probe_unc_shape"] = float(self._last_probe_unc)
        if self._last_evr is not None and np.isfinite(self._last_evr):
            m["evr_primary"] = float(self._last_evr)
        if self._last_round is not None:
            m["bayes_round"] = float(self._last_round)
        y_use = self._last_probe_unc if self._last_probe_unc is not None else y
        super().observe(x, y_use, metrics=m, meta=meta, failed=failed)

    def status(self) -> dict[str, Any]:
        st = super().status()
        st["phase"] = self.phase
        st["ihs_queue_left"] = len(self._ihs_queue)
        st["total_flow"] = self.total_flow
        st["acq_mode"] = self.acq_mode
        st["probe_unc_shape"] = self._last_probe_unc
        st["evr_primary"] = self._last_evr
        st["probe_unc_hist_n"] = len(self._probe_unc_hist)
        st["unc_plateau_streak"] = self._plateau_streak
        return st
