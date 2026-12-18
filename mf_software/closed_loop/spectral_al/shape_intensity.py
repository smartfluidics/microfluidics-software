# -*- coding: utf-8 -*-
"""
Shape × intensity factorization for spectral AL.

  Y(λ) = I · s(λ),   s = Y / max(Y),   I = max(Y)

Shape and intensity are *different signals*: same s with bright vs dim LSPR
must not collapse in representation / novelty.

Default AL: uncertainty on shape (LSPR-weighted). Intensity has its own GP
and enters joint novelty / signal distance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import cosine_distance
from .models import SplineICMGP, fit_gp, predict_gp


def intensity_from_spectra(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, float)
    I = np.nanmax(Y, axis=1)
    I = np.where(np.isfinite(I) & (I > 1e-12), I, np.nan)
    return I


def peak_over_linear_baseline(
    y: np.ndarray,
    wl: np.ndarray,
    *,
    peak_lo: float = 380.0,
    peak_hi: float = 520.0,
    left_lo: float = 325.0,
    left_hi: float = 360.0,
    right_lo: float = 550.0,
    right_hi: float = 700.0,
    base_floor: float = 0.05,
) -> dict[str, float]:
    """
    Fit a linear baseline on UV shoulder + NIR tail; measure LSPR peak above it.

    Returns height = max(y-baseline) in [peak_lo, peak_hi],
            rel    = height / max(|baseline_at_peak|, base_floor).
    """
    y = np.asarray(y, float)
    wl = np.asarray(wl, float)
    mL = (wl >= left_lo) & (wl <= left_hi) & np.isfinite(y)
    mR = (wl >= right_lo) & (wl <= right_hi) & np.isfinite(y)
    mP = (wl >= peak_lo) & (wl <= peak_hi) & np.isfinite(y)
    amax = float(np.nanmax(y)) if np.isfinite(y).any() else float("nan")
    if int(mL.sum()) < 3 or int(mR.sum()) < 3 or int(mP.sum()) < 5:
        return {"height": float("nan"), "rel": float("nan"), "lmax": float("nan"),
                "amax": amax, "base_at_peak": float("nan")}
    xa = np.concatenate([wl[mL], wl[mR]])
    ya = np.concatenate([y[mL], y[mR]])
    coef = np.polyfit(xa, ya, 1)
    baseline = np.polyval(coef, wl)
    resid = y - baseline
    j = int(np.where(mP)[0][int(np.nanargmax(resid[mP]))])
    height = float(resid[j])
    base_at = float(baseline[j])
    rel = height / max(abs(base_at), base_floor)
    return {
        "height": height,
        "rel": float(rel),
        "lmax": float(wl[j]),
        "amax": amax,
        "base_at_peak": base_at,
    }


def alive_mask_peak_baseline(
    Y: np.ndarray,
    wl: np.ndarray,
    *,
    height_thr: float = 0.20,
    rel_thr: float = 0.50,
    amax_thr: float = 0.35,
    **kw,
) -> np.ndarray:
    """
    Alive ⇔ real LSPR bump over linear baseline AND bright enough:
      height >= height_thr  AND  rel >= rel_thr  AND  Amax >= amax_thr
    (raw Amax alone is not enough — need a peak over baseline too).
    """
    Y = np.asarray(Y, float)
    out = np.zeros(len(Y), dtype=bool)
    for i, y in enumerate(Y):
        m = peak_over_linear_baseline(y, wl, **kw)
        h, r, a = m["height"], m["rel"], m["amax"]
        out[i] = bool(
            np.isfinite(h)
            and np.isfinite(r)
            and np.isfinite(a)
            and h >= height_thr
            and r >= rel_thr
            and a >= amax_thr
        )
    return out


def shape_from_spectra(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, float)
    I = intensity_from_spectra(Y)
    S = np.empty_like(Y)
    for i, (y, a) in enumerate(zip(Y, I)):
        S[i] = y / a if np.isfinite(a) else y
    return S


def reconstruct(S: np.ndarray, I: np.ndarray) -> np.ndarray:
    return np.asarray(S, float) * np.asarray(I, float)[:, None]


def signal_distance(
    s: np.ndarray,
    log_i: float,
    Sobs: np.ndarray,
    log_Iobs: np.ndarray,
    *,
    beta_intensity: float = 1.0,
    log_i_scale: float = 1.0,
) -> float:
    """
    Min distance of (s, log I) to observed signals.
    cosine on shape + β · |Δlog I| / scale  → bright≠dim even if shapes match.
    """
    scale = max(float(log_i_scale), 1e-6)
    best = np.inf
    for so, li in zip(Sobs, log_Iobs):
        d = cosine_distance(s, so) + beta_intensity * abs(float(log_i) - float(li)) / scale
        if d < best:
            best = d
    return float(best)


@dataclass
class ShapeIntensityModel:
    """
    Shape model (SplineICMGP on s) + scalar GP on log I.
    Prefer swapping `.shape_model` for torch LMC via fit_shape_lmc().
    """

    shape_model: SplineICMGP
    intensity_gp: object
    intensity_sx: object
    wl: np.ndarray
    S_obs: np.ndarray
    I_obs: np.ndarray
    log_I_obs: np.ndarray
    log_I_scale: float
    beta_intensity: float = 1.0

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        wl: np.ndarray,
        *,
        n_knots: int = 12,
        rank: int = 3,
        alpha: float = 1e-4,
        seed: int = 0,
        beta_intensity: float = 1.0,
        backend: str = "sklearn",
        basis: str = "rbf",
        rbf_centers: int = 24,
        rbf_width: float = 1.0,
    ) -> "ShapeIntensityModel":
        S = shape_from_spectra(Y)
        I = intensity_from_spectra(Y)
        ok = np.isfinite(I)
        log_I = np.log(I[ok])
        log_I_scale = float(np.std(log_I)) if len(log_I) > 1 else 1.0
        if log_I_scale < 1e-6:
            log_I_scale = 1.0

        if backend in ("lmc", "rbf_lmc", "spline_lmc"):
            from .models import rbf_design
            from .torch_models import fit_lmc_spline

            B = None
            if backend == "rbf_lmc" or basis == "rbf":
                B = rbf_design(wl, n_centers=rbf_centers, width_factor=rbf_width)
            shape = fit_lmc_spline(
                X, S, wl, n_knots=n_knots, rank=rank, steps=150, B=B, noise_floor=1e-2
            )
        else:
            shape = SplineICMGP(n_knots=n_knots, rank=rank, alpha=alpha, seed=seed, use_shape=False)
            shape.fit(X, S, wl)

        igp, isx = fit_gp(X[ok], log_I, alpha=alpha, seed=seed + 7)
        return cls(
            shape_model=shape,
            intensity_gp=igp,
            intensity_sx=isx,
            wl=np.asarray(wl, float),
            S_obs=S,
            I_obs=I,
            log_I_obs=np.log(np.clip(I, 1e-12, None)),
            log_I_scale=log_I_scale,
            beta_intensity=beta_intensity,
        )

    def predict_shape(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sm = self.shape_model
        if hasattr(sm, "model") and hasattr(sm, "B"):  # LMCSplineResult
            from .torch_models import predict_lmc_spline

            return predict_lmc_spline(sm, X)
        return sm.predict(X)

    def predict_log_intensity(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return predict_gp(self.intensity_gp, self.intensity_sx, X)

    def predict_intensity(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_log, std_log = self.predict_log_intensity(X)
        # lognormal-ish: E[I]≈exp(μ+σ²/2), but for AL use median exp(μ) and δ-method std
        mu_I = np.exp(mu_log)
        std_I = mu_I * std_log
        return mu_I, std_I

    def predict_spectrum(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns S_mu, S_std, I_mu, I_std. Full spectrum ≈ I_mu * S_mu (pointwise)."""
        S_mu, S_std = self.predict_shape(X)
        I_mu, I_std = self.predict_intensity(X)
        return S_mu, S_std, I_mu, I_std

    def uncertainty_shape(self, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        _, std = self.predict_shape(X)
        if w is None:
            w = np.ones(std.shape[1])
        return np.sum((std ** 2) * w[None, :], axis=1)

    def uncertainty_intensity(self, X: np.ndarray) -> np.ndarray:
        _, std_log = self.predict_log_intensity(X)
        return std_log ** 2

    def novelty_signal(
        self,
        X: np.ndarray,
        *,
        n_samples: int = 12,
        seed: int = 0,
        aggregate: str = "mean",
    ) -> np.ndarray:
        """
        Posterior-sampled novelty in (shape, log I) space vs observed signals.
        Same shape + different intensity ⇒ nonzero novelty.
        """
        rng = np.random.default_rng(seed)
        S_mu, S_std = self.predict_shape(X)
        mu_log, std_log = self.predict_log_intensity(X)
        n = len(X)
        scores = np.zeros((n_samples, n))
        for s in range(n_samples):
            S_draw = S_mu + S_std * rng.normal(size=S_mu.shape)
            # renorm draw to shape (max=1) so intensity stays in the I channel
            a = np.nanmax(S_draw, axis=1, keepdims=True)
            a = np.where(a > 1e-12, a, 1.0)
            S_draw = S_draw / a
            log_I_draw = mu_log + std_log * rng.normal(size=mu_log.shape)
            for i in range(n):
                scores[s, i] = signal_distance(
                    S_draw[i],
                    float(log_I_draw[i]),
                    self.S_obs,
                    self.log_I_obs,
                    beta_intensity=self.beta_intensity,
                    log_i_scale=self.log_I_scale,
                )
        if aggregate == "q90":
            return np.quantile(scores, 0.9, axis=0)
        return scores.mean(axis=0)
