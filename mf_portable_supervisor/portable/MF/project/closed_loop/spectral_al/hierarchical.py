# -*- coding: utf-8 -*-
"""
Hierarchical spectral model (gate → intensity → shape).

=============================================================================
HOW IT WORKS (v1.1 — conservative gate)
=============================================================================

Observed spectrum:  Y(λ) = I · s(λ),   I = max(Y),   s = Y/I

Train
  1) Alive label:     peak over linear baseline (UV+NIR anchors):
                      height>=height_thr AND rel>=rel_thr
                      (NOT raw Amax — flat continuum stays dead)
  2) Intensity GPs:   GP_all on log I (everyone);
                      GP_alive on log I (alive only) — better Î when signal exists
  3) Gate classifier: GP on ± labels (alive/empty) in chemistry space
  4) Shape:           RBF+LMC on s **only on alive rows**
                      (empty rows never teach a fake LSPR shape)

Predict
  - Î_mix = w_clf · Î_alive + (1-w_clf) · Î_all
  - alive_weight = soft P(I > I_thr) from Î_mix, **asymmetric**:
        suppress shape ONLY if optimistic Î (μ + z·σ) still < I_thr
        → prefer false "alive" over killing a real spectrum (fixes DOE_PVP_KOH-class)
  - + kNN floor: if nearby train recipes are bright, do not fully gate off
  - s_hat = alive_weight · s_LMC + (1-alive_weight) · 0

AL
  - unc_shape  *= alive_weight   (empty zones do not drive shape acquisition)
  - unc_gate / unc_I explore empty↔signal boundary

CONDITIONS / ASSUMPTIONS
  - Working λ grid from config (325–850 nm)
  - Alive = LSPR bump over linear baseline (height/rel), not Amax
  - I_thr kept for soft predict gate on intensity scale (legacy soft weight)
  - Shape is unidentified when empty → we refuse to invent it
  - Intensity errors still possible; gate is conservative to avoid FN
=============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import cosine_distance, make_weights
from .models import fit_gp, predict_gp, rbf_design
from .shape_intensity import (
    alive_mask_peak_baseline,
    intensity_from_spectra,
    shape_from_spectra,
)
from .torch_models import fit_lmc_spline, predict_lmc_spline


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class HierarchicalSpectralModel:
    """v1 shape stack + conservative empty-gate."""

    intensity_gp_all: object
    intensity_sx_all: object
    intensity_gp_alive: object | None
    intensity_sx_alive: object | None
    gate_gp: object
    gate_sx: object
    shape_res: object | None
    wl: np.ndarray
    X_train: np.ndarray
    S_alive: np.ndarray
    I_obs: np.ndarray
    alive_mask: np.ndarray
    I_thr: float
    gate_logit_bias: float
    flat_shape: np.ndarray
    log_I_scale: float
    beta_intensity: float = 1.0
    # below this weight → hard flatten (only after conservative test failed)
    p_alive_shape: float = 0.25
    # optimistic z for "still possibly alive?"  (μ + zσ)
    gate_z_optimistic: float = 1.0
    knn_k: int = 5
    knn_I_floor: float = 0.35  # if mean I of kNN >= this, raise weight floor

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        wl: np.ndarray,
        *,
        I_thr: float = 0.15,
        height_thr: float = 0.08,
        rel_thr: float = 0.35,
        rbf_centers: int = 24,
        rbf_width: float = 1.0,
        rank: int = 3,
        steps: int = 120,
        noise_floor: float = 1e-2,
        alpha: float = 1e-4,
        seed: int = 0,
        beta_intensity: float = 1.0,
        p_alive_shape: float = 0.25,
        min_alive: int = 8,
        gate_z_optimistic: float = 1.0,
    ) -> "HierarchicalSpectralModel":
        Y = np.asarray(Y, float)
        wl = np.asarray(wl, float)
        X = np.asarray(X, float)
        I = intensity_from_spectra(Y)
        I = np.where(np.isfinite(I), I, 0.0)
        alive = alive_mask_peak_baseline(Y, wl, height_thr=height_thr, rel_thr=rel_thr)
        S = shape_from_spectra(Y)
        log_I = np.log(np.maximum(I, 1e-3))

        # --- intensity: all + alive-only ---
        igp_all, isx_all = fit_gp(X, log_I, alpha=alpha, seed=seed)
        igp_al = isx_al = None
        if int(alive.sum()) >= 5:
            igp_al, isx_al = fit_gp(X[alive], log_I[alive], alpha=alpha, seed=seed + 1)

        # --- gate classifier (soft labels) ---
        z_gate = (2.0 * alive.astype(float) - 1.0) * 2.5
        ggp, gsx = fit_gp(X, z_gate, alpha=max(alpha, 1e-2), seed=seed + 3)
        p_emp = float(alive.mean()) if len(alive) else 0.5
        gate_logit_bias = float(np.log(p_emp / (1 - p_emp + 1e-12) + 1e-12))

        # --- shape only on alive ---
        shape_res = None
        S_alive = S[alive] if alive.any() else S[:0]
        if int(alive.sum()) >= min_alive:
            B = rbf_design(wl, n_centers=rbf_centers, width_factor=rbf_width)
            shape_res = fit_lmc_spline(
                X[alive],
                S[alive],
                wl,
                rank=rank,
                steps=steps,
                B=B,
                noise_floor=noise_floor,
            )

        log_I_scale = float(np.std(log_I)) if len(log_I) > 1 else 1.0
        if log_I_scale < 1e-6:
            log_I_scale = 1.0

        return cls(
            intensity_gp_all=igp_all,
            intensity_sx_all=isx_all,
            intensity_gp_alive=igp_al,
            intensity_sx_alive=isx_al,
            gate_gp=ggp,
            gate_sx=gsx,
            shape_res=shape_res,
            wl=wl,
            X_train=X.copy(),
            S_alive=S_alive,
            I_obs=I,
            alive_mask=alive,
            I_thr=I_thr,
            gate_logit_bias=gate_logit_bias,
            flat_shape=np.zeros(len(wl), float),
            log_I_scale=log_I_scale,
            beta_intensity=beta_intensity,
            p_alive_shape=p_alive_shape,
            gate_z_optimistic=gate_z_optimistic,
        )

    def predict_gate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_z, std_z = predict_gp(self.gate_gp, self.gate_sx, X)
        logit = mu_z + self.gate_logit_bias
        p = _sigmoid(logit)
        dens = p * (1 - p)
        p_std = np.sqrt(np.maximum(dens * dens * (std_z ** 2) + dens * 0.05, 1e-8))
        return p, p_std

    def predict_log_intensity(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mixture log-I: classifier blends all-data vs alive-only GPs."""
        mu_all, std_all = predict_gp(self.intensity_gp_all, self.intensity_sx_all, X)
        p_clf, _ = self.predict_gate(X)
        if self.intensity_gp_alive is None:
            return mu_all, std_all
        mu_al, std_al = predict_gp(self.intensity_gp_alive, self.intensity_sx_alive, X)
        # prefer alive GP when classifier says alive (fixes underprediction of bright pts)
        w = np.clip(p_clf, 0.0, 1.0)
        mu = w * mu_al + (1.0 - w) * mu_all
        # conservative std: take larger of the two (don't pretend certainty)
        std = np.maximum(std_all, std_al)
        return mu, std

    def predict_intensity(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_log, std_log = self.predict_log_intensity(X)
        mu_I = np.exp(mu_log)
        return mu_I, mu_I * std_log

    def _knn_bright_floor(self, X: np.ndarray, mu_I: np.ndarray) -> np.ndarray:
        """
        If local train neighborhood is bright AND mean Î not tiny → weight floor.
        (Anti false-negative for bright recipes mis-scored by GP; does not rescue blanks.)
        """
        X = np.asarray(X, float)
        Xt = self.X_train
        I = self.I_obs
        k = min(self.knn_k, len(Xt))
        floors = np.zeros(len(X))
        for i, x in enumerate(X):
            if float(mu_I[i]) < 0.6 * self.I_thr:
                continue  # clearly dim prediction — no knn rescue
            d = np.linalg.norm(Xt - x[None, :], axis=1)
            nn = np.argpartition(d, kth=k - 1)[:k]
            mean_I = float(np.mean(I[nn]))
            frac_alive = float(np.mean(self.alive_mask[nn]))
            if mean_I >= self.knn_I_floor and frac_alive >= 0.6:
                floors[i] = float(np.clip(0.35 + 0.4 * frac_alive, 0.35, 0.75))
        return floors

    def alive_weight(self, X: np.ndarray) -> np.ndarray:
        """
        Conservative alive weight.

        Suppress toward 0 only when optimistic intensity is still below I_thr:
            μ_log + z·σ_log  <  log(I_thr)
        Otherwise keep shape on (even if mean Î is a bit low).
        If mean Î itself is clearly below ~0.85·I_thr → cap weight (anti hallucination).
        """
        mu_log, std_log = self.predict_log_intensity(X)
        thr = np.log(max(self.I_thr, 1e-6))
        std_log = np.maximum(std_log, 0.2)
        mu_I = np.exp(mu_log)
        # optimistic log-I
        mu_hi = mu_log + self.gate_z_optimistic * std_log
        p_hi = _sigmoid((mu_hi - thr) / 0.35)
        p_mu = _sigmoid((mu_log - thr) / np.maximum(std_log, 0.2))
        p_clf, _ = self.predict_gate(X)
        w = np.clip(0.55 * p_hi + 0.25 * p_mu + 0.20 * p_clf, 0.0, 1.0)
        w = np.maximum(w, self._knn_bright_floor(X, mu_I))
        # mean-Î cap: don't keep full shape if intensity mean says empty-ish
        low = mu_I < 0.85 * self.I_thr
        w = np.where(low, np.minimum(w, 0.22), w)
        return w

    def predict_shape_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(X)
        L = len(self.wl)
        if self.shape_res is None:
            return np.tile(self.flat_shape, (n, 1)), np.ones((n, L)) * 0.5
        return predict_lmc_spline(self.shape_res, X)

    def predict_shape(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, std = self.predict_shape_raw(X)
        w = self.alive_weight(X)
        # hard flatten ONLY when weight clearly says empty
        w_eff = np.where(w < self.p_alive_shape, w * 0.08, w)
        mu_g = w_eff[:, None] * mu + (1.0 - w_eff)[:, None] * self.flat_shape[None, :]
        std_g = std * np.maximum(w_eff, 0.05)[:, None] + 0.2 * (1.0 - w_eff)[:, None]
        return mu_g, std_g

    def predict_spectrum(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        S_mu, S_std = self.predict_shape(X)
        I_mu, I_std = self.predict_intensity(X)
        w = self.alive_weight(X)
        return S_mu, S_std, I_mu, I_std, w

    def uncertainty_gate(self, X: np.ndarray) -> np.ndarray:
        p, p_std = self.predict_gate(X)
        ent = -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
        return ent + 0.5 * (p_std ** 2)

    def uncertainty_intensity(self, X: np.ndarray) -> np.ndarray:
        _, std_log = self.predict_log_intensity(X)
        return std_log ** 2

    def uncertainty_shape(self, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        _, std = self.predict_shape_raw(X)
        alive_w = self.alive_weight(X)
        if w is None:
            w = make_weights(self.wl, "lspr", (380.0, 520.0))
        u = np.sum((std ** 2) * w[None, :], axis=1)
        return u * np.clip(alive_w, 0.0, 1.0)

    def uncertainty_al(
        self,
        X: np.ndarray,
        w_shape: np.ndarray | None = None,
        *,
        alpha_gate: float = 0.5,
        alpha_I: float = 0.3,
        alpha_shape: float = 1.0,
    ) -> np.ndarray:
        return (
            alpha_shape * self.uncertainty_shape(X, w_shape)
            + alpha_gate * self.uncertainty_gate(X)
            + alpha_I * self.uncertainty_intensity(X)
        )

    def novelty_signal(self, X: np.ndarray, n_samples: int = 8, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        S_mu, S_std = self.predict_shape(X)
        mu_log, std_log = self.predict_log_intensity(X)
        w = self.alive_weight(X)
        n = len(X)
        if len(self.S_alive) == 0:
            return np.ones(n)
        log_I_alive = np.log(np.maximum(self.I_obs[self.alive_mask], 1e-3))
        scores = np.zeros((n_samples, n))
        for s in range(n_samples):
            S_draw = S_mu + S_std * rng.normal(size=S_mu.shape)
            log_I_draw = mu_log + std_log * rng.normal(size=mu_log.shape)
            for i in range(n):
                if w[i] < self.p_alive_shape:
                    scores[s, i] = abs(float(log_I_draw[i]) - float(np.median(log_I_alive))) / self.log_I_scale
                    continue
                best = np.inf
                for so, li in zip(self.S_alive, log_I_alive):
                    d = (
                        cosine_distance(S_draw[i], so)
                        + self.beta_intensity * abs(float(log_I_draw[i]) - float(li)) / self.log_I_scale
                    )
                    best = min(best, d)
                scores[s, i] = best
        return scores.mean(axis=0)
