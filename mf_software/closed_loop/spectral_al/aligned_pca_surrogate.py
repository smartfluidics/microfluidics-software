# -*- coding: utf-8 -*-
"""
Aligned-PCA spectral surrogate for Bayes AL (separate from hierarchical / RBF).

Heads:
  - amp:   dual GP(log Imax): all-train + alive-only, mix by gate (hierarchical idea)
  - gate:  GP(alive 0/1) on ALL train  [strict alive teachers]
  - shape: PCA(k) on Imax-norm peak@0 alive teachers → GP per z_j
  - shift: GP(lmax) on alive (recon only; not used in AL score)

Uncertainty for AL (no lmax):
  unc_z(x) = Σ_j Var(z_j|x)
  unc_I(x) = Var(log Imax|x) from mixed amp head
  unc_gate(x) = Bernoulli entropy + 0.5 Var(p)

Note: gp_I / sx_I alias the all-data amp GP (EVR spatial geometry).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sklearn.decomposition import PCA

from closed_loop.spectral_al.config import SpectralALConfig
from closed_loop.spectral_al.models import predict_gp
from closed_loop.spectral_al.pca_helpers import (
    PCA_K,
    _fit_gp,
    align_imax_peak,
    extract_meta,
    rel_grid,
    unalign_to_wl,
)


@dataclass
class AlignedPCASurrogate:
    wl: np.ndarray
    grid: np.ndarray
    pca: PCA
    gp_I: object  # all-data amp (alias)
    sx_I: object
    gp_g: object
    sx_g: object
    gp_l: object
    sx_l: object
    gp_I_alive: object | None = None
    sx_I_alive: object | None = None
    gps_z: list = field(default_factory=list)
    sxs_z: list = field(default_factory=list)
    S_dead: np.ndarray | None = None
    alive_mask: np.ndarray | None = None
    n_teachers: int = 0
    cfg: SpectralALConfig | None = None

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        wl: np.ndarray,
        cfg: SpectralALConfig | None = None,
        *,
        pca_k: int = PCA_K,
        wl_lo: float = 300.0,
        wl_hi: float = 800.0,
    ) -> "AlignedPCASurrogate":
        cfg = cfg or SpectralALConfig()
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        wl_full = np.asarray(wl, float)
        m = (wl_full >= wl_lo) & (wl_full <= wl_hi)
        wl_m = wl_full[m]
        Yw = np.where(np.isfinite(Y[:, m]), Y[:, m], 0.0)

        alive, imax, lmax, _h = extract_meta(wl_m, Yw, cfg)
        grid = rel_grid()
        S_al = np.zeros((len(Yw), len(grid)))
        for i in range(len(Yw)):
            lm = lmax[i] if np.isfinite(lmax[i]) else 400.0
            S_al[i] = align_imax_peak(wl_m, Yw[i], lm, imax[i], grid)

        alive_idx = np.where(alive)[0]
        dead_idx = np.where(~alive)[0]
        if len(alive_idx) < 5:
            raise RuntimeError(f"need >=5 alive teachers, got {len(alive_idx)}")

        n_comp = min(pca_k, len(alive_idx) - 1)
        pca = PCA(n_components=n_comp, random_state=0)
        Z = pca.fit_transform(S_al[alive_idx])
        n_comp = int(pca.n_components_)

        log_I = np.log(np.maximum(imax, 1e-12))
        gp_I, sx_I = _fit_gp(X, log_I, seed=0)  # all
        gp_I_al, sx_I_al = None, None
        if len(alive_idx) >= 5:
            gp_I_al, sx_I_al = _fit_gp(X[alive_idx], log_I[alive_idx], seed=3)
        gp_g, sx_g = _fit_gp(X, alive.astype(float), seed=1, alpha=1e-3)
        gp_l, sx_l = _fit_gp(X[alive_idx], lmax[alive_idx], seed=2)

        gps_z, sxs_z = [], []
        for j in range(n_comp):
            gp, sx = _fit_gp(X[alive_idx], Z[:, j], seed=10 + j, alpha=1e-3)
            gps_z.append(gp)
            sxs_z.append(sx)

        if len(dead_idx):
            S_dead = np.zeros_like(Yw[0])
            for i in dead_idx:
                S_dead += Yw[i] / max(float(imax[i]), 1e-12)
            S_dead /= len(dead_idx)
        else:
            S_dead = np.zeros_like(Yw[0])

        return cls(
            wl=wl_m,
            grid=grid,
            pca=pca,
            gp_I=gp_I,
            sx_I=sx_I,
            gp_g=gp_g,
            sx_g=sx_g,
            gp_l=gp_l,
            sx_l=sx_l,
            gp_I_alive=gp_I_al,
            sx_I_alive=sx_I_al,
            gps_z=gps_z,
            sxs_z=sxs_z,
            S_dead=S_dead,
            alive_mask=alive,
            n_teachers=int(len(alive_idx)),
            cfg=cfg,
        )

    def predict_gate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, std = predict_gp(self.gp_g, self.sx_g, X)
        return np.clip(mu, 0.0, 1.0), std

    def alive_weight(self, X: np.ndarray) -> np.ndarray:
        p, _ = self.predict_gate(X)
        return np.clip(p, 0.0, 1.0)

    def predict_log_intensity(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mix all-data vs alive-only amp GPs by gate (hierarchical intensity idea)."""
        mu_all, std_all = predict_gp(self.gp_I, self.sx_I, X)
        if self.gp_I_alive is None or self.sx_I_alive is None:
            return mu_all, std_all
        mu_al, std_al = predict_gp(self.gp_I_alive, self.sx_I_alive, X)
        w = self.alive_weight(X)
        mu = w * mu_al + (1.0 - w) * mu_all
        std = np.maximum(std_all, std_al)  # conservative
        return mu, std

    def predict_intensity(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, std = self.predict_log_intensity(X)
        I = np.exp(mu)
        # delta method approx
        return I, I * std

    def predict_lmax(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return predict_gp(self.gp_l, self.sx_l, X)

    def predict_z(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(X)
        k = len(self.gps_z)
        mu = np.zeros((n, k))
        std = np.zeros((n, k))
        for j, (gp, sx) in enumerate(zip(self.gps_z, self.sxs_z)):
            m, s = predict_gp(gp, sx, X)
            mu[:, j] = m
            std[:, j] = s
        return mu, std

    def uncertainty_shape(self, X: np.ndarray) -> np.ndarray:
        """Σ Var(z_j) — primary shape unc (ungated)."""
        _, std = self.predict_z(X)
        return np.sum(std ** 2, axis=1)

    def uncertainty_intensity(self, X: np.ndarray) -> np.ndarray:
        _, std = self.predict_log_intensity(X)
        return std ** 2

    def uncertainty_gate(self, X: np.ndarray) -> np.ndarray:
        p, p_std = self.predict_gate(X)
        ent = -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
        return ent + 0.5 * (p_std ** 2)

    def uncertainty_al(
        self,
        X: np.ndarray,
        *,
        alpha_shape: float = 1.0,
        alpha_I: float = 0.5,
        alpha_gate: float = 0.25,
        shape_alive_floor: float = 0.15,
    ) -> np.ndarray:
        """
        Local AL score (higher = more uncertain / interesting).
        Shape term gated by p_alive so dead holes do not dominate.
        """
        w = np.clip(self.alive_weight(X), shape_alive_floor, 1.0)
        return (
            alpha_shape * self.uncertainty_shape(X) * w
            + alpha_I * self.uncertainty_intensity(X)
            + alpha_gate * self.uncertainty_gate(X)
        )

    def predict_spectrum(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns Yhat, Ystd_proxy, I_mu, I_std, p_alive.
        Ystd_proxy ≈ I * rms shape std from PCA recon of ±σ z (rough).
        """
        X = np.asarray(X, float)
        I_mu, I_std = self.predict_intensity(X)
        p = self.alive_weight(X)
        lmax, _ = self.predict_lmax(X)
        Z_mu, Z_std = self.predict_z(X)

        n, L = len(X), len(self.wl)
        Yhat = np.zeros((n, L))
        Ystd = np.zeros((n, L))
        for i in range(n):
            s_al = self.pca.inverse_transform(Z_mu[i : i + 1])[0]
            s_hi = self.pca.inverse_transform((Z_mu[i] + Z_std[i])[None, :])[0]
            s_lo = self.pca.inverse_transform((Z_mu[i] - Z_std[i])[None, :])[0]
            s = unalign_to_wl(self.grid, s_al, float(lmax[i]), self.wl)
            s_u = unalign_to_wl(self.grid, s_hi, float(lmax[i]), self.wl)
            s_d = unalign_to_wl(self.grid, s_lo, float(lmax[i]), self.wl)
            mx = float(np.max(s)) if np.max(s) > 1e-12 else 1.0
            s = s / mx
            s_u = s_u / max(float(np.max(s_u)), 1e-12)
            s_d = s_d / max(float(np.max(s_d)), 1e-12)
            pi = float(p[i])
            s_mix = pi * s + (1.0 - pi) * self.S_dead
            Yhat[i] = float(I_mu[i]) * s_mix
            shape_band = 0.5 * np.abs(s_u - s_d)
            Ystd[i] = float(I_mu[i]) * (pi * shape_band + 0.05 * (1.0 - pi))
        return Yhat, Ystd, I_mu, I_std, p


def score_aligned_evr(
    model: AlignedPCASurrogate,
    cand: np.ndarray,
    probe: np.ndarray,
    *,
    alpha_shape: float = 1.0,
    alpha_I: float = 0.5,
    alpha_gate: float = 0.25,
    gamma_dead: float = 0.15,
    max_cand_cov: int = 120,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Global EVR on probe for aligned-PCA heads (no hierarchical LMC).

    Spatial geometry from gate + amp GPs; shape drop uses gate correlations
    as chemistry proxy (same trick as hierarchical EVR) times current ΣVar(z).
    """
    from closed_loop.spectral_al.acquisition import _gp_posterior_cross_blocks

    cand = np.asarray(cand, float)
    probe = np.asarray(probe, float)
    empty = np.zeros(len(cand))
    if len(cand) == 0 or len(probe) == 0:
        return empty, {
            "evr_shape": empty,
            "evr_gate": empty,
            "evr_I": empty,
            "p_alive": empty,
            "probe_unc_shape_mean": empty,
            "probe_unc_I_mean": empty,
        }

    u_z0 = model.uncertainty_shape(probe)
    u_g0 = model.uncertainty_gate(probe)
    u_I0 = model.uncertainty_intensity(probe)

    if len(cand) > max_cand_cov:
        local = model.uncertainty_al(cand)
        top = np.argsort(-local)[: max_cand_cov // 2]
        rest = np.setdiff1d(np.arange(len(cand)), top)
        rng = np.random.default_rng(0)
        fill = rng.choice(rest, size=min(len(rest), max_cand_cov - len(top)), replace=False)
        use_idx = np.unique(np.concatenate([top, fill]))
        cand_use = cand[use_idx]
    else:
        use_idx = np.arange(len(cand))
        cand_use = cand

    p_alive = np.clip(model.alive_weight(cand_use), 0.0, 1.0)

    Ka, Kab, Kb = _gp_posterior_cross_blocks(model.gp_g, model.sx_g, cand_use, probe)
    corr_g = np.clip(Kab / np.sqrt(Ka[:, None] * Kb[None, :]), -1.0, 1.0)
    c2_g = corr_g ** 2

    Ka_I, Kab_I, Kb_I = _gp_posterior_cross_blocks(model.gp_I, model.sx_I, cand_use, probe)
    corr_I = np.clip(Kab_I / np.sqrt(Ka_I[:, None] * Kb_I[None, :]), -1.0, 1.0)
    c2_I = corr_I ** 2

    # Optional: refine shape geometry with first PC GP if available
    c2_z = c2_g
    if model.gps_z:
        try:
            Ka_z, Kab_z, Kb_z = _gp_posterior_cross_blocks(
                model.gps_z[0], model.sxs_z[0], cand_use, probe
            )
            corr_z = np.clip(Kab_z / np.sqrt(Ka_z[:, None] * Kb_z[None, :]), -1.0, 1.0)
            c2_z = 0.5 * c2_g + 0.5 * (corr_z ** 2)
        except Exception:
            c2_z = c2_g

    w_al = p_alive[:, None]
    red_shape = (w_al + (1.0 - w_al) * gamma_dead) * c2_z * u_z0[None, :]
    evr_shape = red_shape.mean(axis=1)
    evr_gate = (c2_g * u_g0[None, :]).mean(axis=1)
    evr_I = (c2_I * u_I0[None, :]).mean(axis=1)
    score_use = alpha_shape * evr_shape + alpha_gate * evr_gate + alpha_I * evr_I

    score = np.zeros(len(cand), float)
    parts_s = np.zeros(len(cand), float)
    parts_g = np.zeros(len(cand), float)
    parts_I = np.zeros(len(cand), float)
    parts_p = np.zeros(len(cand), float)
    score[use_idx] = score_use
    parts_s[use_idx] = evr_shape
    parts_g[use_idx] = evr_gate
    parts_I[use_idx] = evr_I
    parts_p[use_idx] = p_alive

    if len(use_idx) < len(cand):
        miss = np.ones(len(cand), dtype=bool)
        miss[use_idx] = False
        local = model.uncertainty_al(cand[miss])
        score[miss] = (
            0.25 * local / max(float(local.max()), 1e-12) * max(float(score_use.max()), 1e-12)
        )

    return score, {
        "evr_shape": parts_s,
        "evr_gate": parts_g,
        "evr_I": parts_I,
        "p_alive": parts_p,
        "probe_unc_shape_mean": np.full(len(cand), float(u_z0.mean())),
        "probe_unc_I_mean": np.full(len(cand), float(u_I0.mean())),
        "probe_unc_gate_mean": np.full(len(cand), float(u_g0.mean())),
    }
