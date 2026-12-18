# -*- coding: utf-8 -*-
"""Lean helpers extracted from plot_aligned_pca_model (no plotting / no RBF deps)."""
from __future__ import annotations

import numpy as np

from .config import SpectralALConfig
from .models import fit_gp
from .shape_intensity import alive_mask_peak_baseline, peak_over_linear_baseline

PCA_K = 5
REL_LO = -220.0
REL_HI = 450.0
REL_STEP = 1.0


def _fit_gp(X, y, seed: int = 0, alpha: float = 1e-4):
    # Handoff algorithm: sklearn Matérn 5/2 ARD + WhiteKernel (models.fit_gp).
    # Requires MKL_THREADING_LAYER=SEQUENTIAL on this Windows conda env.
    return fit_gp(X, y, alpha=alpha, seed=seed)


def rel_grid() -> np.ndarray:
    return np.arange(REL_LO, REL_HI + 0.5 * REL_STEP, REL_STEP)


def align_imax_peak(
    wl: np.ndarray,
    y: np.ndarray,
    lmax: float,
    imax: float,
    grid: np.ndarray,
) -> np.ndarray:
    y = np.asarray(y, float)
    wl = np.asarray(wl, float)
    imax = max(float(imax), 1e-12)
    s = np.where(np.isfinite(y), y, 0.0) / imax
    wl_rel = wl - float(lmax)
    out = np.interp(grid, wl_rel, s, left=np.nan, right=np.nan)
    return np.where(np.isfinite(out), out, 0.0)


def unalign_to_wl(
    grid: np.ndarray,
    s_aligned: np.ndarray,
    lmax: float,
    wl: np.ndarray,
) -> np.ndarray:
    wl_src = grid + float(lmax)
    s = np.asarray(s_aligned, float)
    return np.interp(wl, wl_src, s, left=float(s[0]), right=float(s[-1]))


def extract_meta(wl: np.ndarray, Y: np.ndarray, cfg: SpectralALConfig):
    n = len(Y)
    alive = alive_mask_peak_baseline(
        Y,
        wl,
        height_thr=cfg.alive_height_thr,
        rel_thr=cfg.alive_rel_thr,
        amax_thr=float(getattr(cfg, "alive_amax_thr", 0.35)),
    )
    imax = np.zeros(n)
    lmax = np.full(n, np.nan)
    hpeak = np.full(n, np.nan)
    for i in range(n):
        pk = peak_over_linear_baseline(Y[i], wl)
        imax[i] = float(pk["amax"]) if np.isfinite(pk["amax"]) else float(np.nanmax(Y[i]))
        lmax[i] = float(pk["lmax"])
        hpeak[i] = float(pk["height"])
    return alive, imax, lmax, hpeak
