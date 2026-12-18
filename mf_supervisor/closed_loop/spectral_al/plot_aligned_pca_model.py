# -*- coding: utf-8 -*-
"""
Shape model v1 (agreed strategy):
  Gate  = alive peak-over-baseline (h>=thr, rel>=thr)
  Amp   = Imax = max(Y)
  Shift = lmax (baselined peak) — peak shifted to 0
  Shape = PCA(k) on alive spectra: s = Y/Imax, aligned to peak@0

Heads (GP, all pool in train):
  - log Imax on ALL
  - lmax on ALIVE teachers
  - z_PCA on ALIVE teachers
  - soft gate p_alive (GP on 0/1 alive)

Recon:
  S_al = PCA^{-1}(z); unalign by lmax; Yhat = Imax * (p*S + (1-p)*S_dead)

Outputs: metrics board, dashboard, grids all points (true vs pred, intensity ON).
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from closed_loop.spectral_al.config import SpectralALConfig  # noqa: E402
from closed_loop.spectral_al.data import load_dataset  # noqa: E402
from closed_loop.spectral_al.models import predict_gp  # noqa: E402
from closed_loop.spectral_al.plot_rbf_unc_trajectory import _unique_bayes_indices  # noqa: E402
from closed_loop.spectral_al.shape_intensity import (  # noqa: E402
    alive_mask_peak_baseline,
    peak_over_linear_baseline,
)

PER_PAGE = 16
PCA_K = 5
# Cover absolute 300–800 nm for lmax in ~380–520:
#   300-520 = -220 .. ; 800-380 = +420 .. → pad generously
REL_LO = -220.0
REL_HI = 450.0
REL_STEP = 1.0


def _pool_indices(ids, kinds, base_kinds: tuple[str, ...] | None = None) -> list[int]:
    """All screening base (ihs + doe_sparse + chemixtry) + unique Bayes."""
    if base_kinds is None:
        from closed_loop.spectral_al.config import SpectralALConfig

        base_kinds = SpectralALConfig().base_kinds
    base = [i for i, k in enumerate(kinds) if k in base_kinds]
    bayes = _unique_bayes_indices(ids, kinds)
    seen, out = set(), []
    for i in base + bayes:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _fit_gp(X, y, seed: int = 0, alpha: float = 1e-4):
    # Same Matérn ARD path as handoff / AlignedPCASurrogate (models.fit_gp).
    from closed_loop.spectral_al.models import fit_gp

    return fit_gp(X, y, alpha=alpha, seed=seed)


def _r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _cos(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    n1, n2 = float(np.linalg.norm(y)), float(np.linalg.norm(yhat))
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    return float(np.dot(y, yhat) / (n1 * n2))


def rel_grid() -> np.ndarray:
    return np.arange(REL_LO, REL_HI + 0.5 * REL_STEP, REL_STEP)


def align_imax_peak(
    wl: np.ndarray,
    y: np.ndarray,
    lmax: float,
    imax: float,
    grid: np.ndarray,
) -> np.ndarray:
    """s = Y/Imax on relative wavelength grid with peak at 0."""
    y = np.asarray(y, float)
    wl = np.asarray(wl, float)
    imax = max(float(imax), 1e-12)
    s = np.where(np.isfinite(y), y, 0.0) / imax
    wl_rel = wl - float(lmax)
    # fill outside with edge extrapolation flat 0 for missing coverage
    out = np.interp(grid, wl_rel, s, left=np.nan, right=np.nan)
    # nan on edges → 0 (no coverage after shift)
    return np.where(np.isfinite(out), out, 0.0)


def unalign_to_wl(
    grid: np.ndarray,
    s_aligned: np.ndarray,
    lmax: float,
    wl: np.ndarray,
) -> np.ndarray:
    """Map aligned shape back to absolute wl grid (peak at lmax).

    Edge fill = nearest aligned value (not hard zero) to avoid step artifacts
    when the relative window is slightly short.
    """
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


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cfg = SpectralALConfig()
    out = cfg.out_dir / "al_rounds" / "aligned_pca_shape"
    out.mkdir(parents=True, exist_ok=True)
    grid = rel_grid()

    print("=== load ===")
    ds = load_dataset(cfg, rebuild=False)
    X_all = np.asarray(ds["X"], float)
    Y_all = np.asarray(ds["Y"], float)
    wl_full = np.asarray(ds["wl"], float)
    ids = list(ds["ids"])
    kinds = list(ds["kinds"])
    pool = _pool_indices(ids, kinds)

    m = (wl_full >= 300.0) & (wl_full <= 800.0)
    wl = wl_full[m]
    Yw = np.where(np.isfinite(Y_all[:, m]), Y_all[:, m], 0.0)

    X = X_all[pool]
    Y = Yw[pool]
    ids_p = [ids[i] for i in pool]
    kinds_p = [kinds[i] for i in pool]

    print("=== gate + Imax + lmax ===")
    alive, imax, lmax, hpeak = extract_meta(wl, Y, cfg)
    print(
        f"gate=alive (h>={cfg.alive_height_thr}, rel>={cfg.alive_rel_thr}, "
        f"Amax>={getattr(cfg, 'alive_amax_thr', 0.35)})  "
        f"alive={int(alive.sum())}/{len(alive)}"
    )

    # aligned shapes for ALL (dead also aligned if lmax finite — used only for dead mean template)
    S_al = np.zeros((len(Y), len(grid)))
    for i in range(len(Y)):
        lm = lmax[i] if np.isfinite(lmax[i]) else 400.0
        S_al[i] = align_imax_peak(wl, Y[i], lm, imax[i], grid)

    alive_idx = np.where(alive)[0]
    dead_idx = np.where(~alive)[0]
    assert len(alive_idx) >= 10, "too few alive"

    print(f"=== PCA k={PCA_K} on alive aligned Imax-norm ===")
    pca = PCA(n_components=min(PCA_K, len(alive_idx) - 1), random_state=0)
    Z_alive = pca.fit_transform(S_al[alive_idx])
    evr = pca.explained_variance_ratio_
    print(f"explained var: {evr.sum():.3f}  per={np.round(evr, 3)}")
    # sanity: corr PC1 vs lmax
    if Z_alive.shape[1] >= 1:
        c1 = float(np.corrcoef(Z_alive[:, 0], lmax[alive_idx])[0, 1])
        print(f"corr(PC1, lmax) on alive = {c1:.3f}  (want ~0)")

    Z_all = np.full((len(Y), pca.n_components_), np.nan)
    Z_all[alive_idx] = Z_alive

    print("=== fit GPs (all in train) ===")
    # amp on all
    gp_I, sx_I = _fit_gp(X, np.log(np.maximum(imax, 1e-12)), seed=0)
    # gate
    gp_g, sx_g = _fit_gp(X, alive.astype(float), seed=1, alpha=1e-3)
    # lmax + z on alive only
    gp_l, sx_l = _fit_gp(X[alive_idx], lmax[alive_idx], seed=2)
    gps_z = []
    for j in range(pca.n_components_):
        gps_z.append(_fit_gp(X[alive_idx], Z_alive[:, j], seed=10 + j, alpha=1e-3))

    # predict on all X
    mu_logI, _ = predict_gp(gp_I, sx_I, X)
    I_pred = np.exp(mu_logI)
    mu_g, _ = predict_gp(gp_g, sx_g, X)
    p_alive = np.clip(mu_g, 0.0, 1.0)
    mu_l, _ = predict_gp(gp_l, sx_l, X)
    lmax_pred = mu_l
    Z_pred = np.zeros((len(X), pca.n_components_))
    for j, (gp, sx) in enumerate(gps_z):
        mu, _ = predict_gp(gp, sx, X)
        Z_pred[:, j] = mu

    S_rec_al = pca.inverse_transform(Z_pred)
    # dead template: mean max-norm dead on absolute wl, or zeros
    if len(dead_idx):
        S_dead = np.zeros_like(Y[0])
        for i in dead_idx:
            S_dead += Y[i] / max(imax[i], 1e-12)
        S_dead /= len(dead_idx)
    else:
        S_dead = np.zeros_like(Y[0])

    Yhat = np.zeros_like(Y)
    for i in range(len(Y)):
        s_alive = unalign_to_wl(grid, S_rec_al[i], float(lmax_pred[i]), wl)
        # normalize reconstructed alive shape to max~1 for Imax scaling
        mx = float(np.max(s_alive)) if np.max(s_alive) > 1e-12 else 1.0
        s_alive = s_alive / mx
        p = float(p_alive[i])
        s_mix = p * s_alive + (1.0 - p) * S_dead
        Yhat[i] = float(I_pred[i]) * s_mix

    # also oracle-aligned recon metrics on alive (true lmax/Imax + PCA encode/decode)
    S_pca_alive = pca.inverse_transform(Z_alive)

    rows = []
    for i in range(len(Y)):
        cos = _cos(Y[i], Yhat[i])
        # aligned cosine using true align vs pca recon of shape only (alive)
        cos_al = float("nan")
        if alive[i]:
            # find row in alive_idx
            j = int(np.where(alive_idx == i)[0][0])
            cos_al = _cos(S_al[i], S_pca_alive[j])
        rows.append(
            {
                "id": ids_p[i],
                "kind": kinds_p[i],
                "alive": bool(alive[i]),
                "Imax": float(imax[i]),
                "Imax_pred": float(I_pred[i]),
                "lmax": float(lmax[i]) if np.isfinite(lmax[i]) else float("nan"),
                "lmax_pred": float(lmax_pred[i]),
                "p_alive": float(p_alive[i]),
                "h_peak": float(hpeak[i]) if np.isfinite(hpeak[i]) else float("nan"),
                "cos": cos,
                "cos_aligned_pca": cos_al,
                "R2": _r2(Y[i], Yhat[i]),
                "rmse": float(np.sqrt(np.mean((Y[i] - Yhat[i]) ** 2))),
                "Amax_abserr": float(abs(imax[i] - I_pred[i])),
                "lmax_abserr": float(abs(lmax[i] - lmax_pred[i])) if alive[i] and np.isfinite(lmax[i]) else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_aligned_pca.csv", index=False)

    al = df.alive
    print(
        f"cos all/alive/dead = {df.cos.mean():.3f} / "
        f"{df.loc[al,'cos'].mean():.3f} / {df.loc[~al,'cos'].mean():.3f}"
    )
    print(
        f"aligned PCA recon cos (alive encode/decode) = {df.loc[al,'cos_aligned_pca'].mean():.4f}"
    )
    print(
        f"Imax|err| all/alive = {df.Amax_abserr.mean():.3f} / {df.loc[al,'Amax_abserr'].mean():.3f}"
    )
    print(f"lmax|err| alive = {df.loc[al,'lmax_abserr'].mean():.2f} nm")

    # ---------- metrics board ----------
    fig = plt.figure(figsize=(14.0, 9.0), dpi=140)
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    ax.text(
        0.0,
        1.0,
        "Aligned-PCA — heads split\n"
        f"Gate: h>={cfg.alive_height_thr} rel>={cfg.alive_rel_thr} "
        f"Amax>={getattr(cfg, 'alive_amax_thr', 0.35)}\n"
        f"SHAPE PCA k={pca.n_components_} EVR={evr.sum():.3f}\n"
        f"corr(PC1,lmax)={c1:.3f}\n"
        f"alive={int(al.sum())}/{len(df)}\n\n"
        "SHAPE (primary)\n"
        f"  PCA-cos alive: {df.loc[al,'cos_aligned_pca'].mean():.4f}\n\n"
        "AMP / SHIFT (separate GPs)\n"
        f"  Imax|e| all/alive: {df.Amax_abserr.mean():.3f} / "
        f"{df.loc[al,'Amax_abserr'].mean():.3f}\n"
        f"  lmax|e| alive: {df.loc[al,'lmax_abserr'].mean():.2f} nm\n\n"
        "Full-Y cos (secondary)\n"
        f"  {df.cos.mean():.3f} / {df.loc[al,'cos'].mean():.3f} / "
        f"{df.loc[~al,'cos'].mean():.3f}",
        va="top",
        family="monospace",
        fontsize=9,
        transform=ax.transAxes,
    )

    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(df.loc[~al, "Imax"], df.loc[~al, "Imax_pred"], s=14, c="#95a5a6", label="dead", alpha=0.8)
    ax.scatter(df.loc[al, "Imax"], df.loc[al, "Imax_pred"], s=16, c="#c0392b", label="alive", alpha=0.85)
    lim = max(df.Imax.max(), df.Imax_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("Imax true")
    ax.set_ylabel("Imax pred")
    ax.set_title("Amplitude head")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(df.loc[al, "lmax"], df.loc[al, "lmax_pred"], s=16, c="#2980b9", alpha=0.85)
    lo = float(np.nanmin(df.loc[al, "lmax"])) - 5
    hi = float(np.nanmax(df.loc[al, "lmax"])) + 5
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("lmax true")
    ax.set_ylabel("lmax pred")
    ax.set_title("Shift head (alive)")
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(df.loc[al, "cos"], bins=20, color="#c0392b", alpha=0.75, label="alive")
    ax.hist(df.loc[~al, "cos"], bins=20, color="#95a5a6", alpha=0.55, label="dead")
    ax.set_xlabel("cosine(true, pred Y)")
    ax.set_title("Full-spectrum cos")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    # PC1 vs lmax
    ax.scatter(lmax[alive_idx], Z_alive[:, 0], s=18, c="#8e44ad", alpha=0.85)
    ax.set_xlabel("lmax")
    ax.set_ylabel("PC1 score")
    ax.set_title(f"Sanity: PC1 vs lmax (corr={c1:.3f})")
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(grid, pca.mean_, "k-", lw=2, label="PCA mean")
    for j in range(min(3, pca.n_components_)):
        ax.plot(grid, pca.mean_ + 0.3 * pca.components_[j], lw=1.2, label=f"mean+0.3 PC{j+1}")
    ax.axvline(0, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("λ − λ_max (nm)")
    ax.set_title("Aligned PCA modes")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Metrics — Imax-norm + peak@0 + PCA shape (alive gate)", fontsize=13)
    fig.savefig(out / "metrics_board.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'metrics_board.png'}")

    # ---------- dashboard ----------
    fig = plt.figure(figsize=(14.5, 10.0), dpi=140)
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    ax.text(
        0.02,
        0.98,
        "MODEL (heads split)\n"
        "  SHAPE: PCA z (Imax-norm peak@0)\n"
        "  AMP:   GP(log Imax) — not PCA\n"
        "  SHIFT: GP(lmax) — not PCA\n"
        "  gate:  p_alive\n"
        "  train: ALL in-sample\n\n"
        f"alive {int(al.sum())}/{len(df)}\n"
        f"SHAPE PCA-cos={df.loc[al,'cos_aligned_pca'].mean():.4f}\n"
        f"full-Y cos={df.loc[al,'cos'].mean():.3f}\n"
        f"AMP |e|={df.loc[al,'Amax_abserr'].mean():.3f}\n"
        f"SHIFT MAE={df.loc[al,'lmax_abserr'].mean():.1f} nm",
        va="top",
        family="monospace",
        fontsize=9.5,
        transform=ax.transAxes,
    )
    ax.set_title("KPI", loc="left")

    ax = fig.add_subplot(gs[0, 1])
    for kind, c in (("ihs", "#7f8c8d"), ("chemixtry", "#2980b9"), ("bayes", "#c0392b")):
        msk = df.kind == kind
        ax.scatter(df.loc[msk, "Imax"], df.loc[msk, "Imax_pred"], s=14, c=c, alpha=0.8, label=kind)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("Imax true")
    ax.set_ylabel("Imax pred")
    ax.set_title("Imax")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(df.p_alive, df.alive.astype(float), s=14, alpha=0.5)
    ax.set_xlabel("p_alive pred")
    ax.set_ylabel("alive true")
    ax.set_title("Gate head")
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 0])
    for kind, c in (("ihs", "#7f8c8d"), ("chemixtry", "#2980b9"), ("bayes", "#c0392b")):
        msk = (df.kind == kind).to_numpy()
        if msk.any():
            ax.plot(wl, Y[msk].mean(0), color=c, lw=1.6, label=f"{kind} true")
            ax.plot(wl, Yhat[msk].mean(0), color=c, ls="--", lw=1.3)
    ax.set_title("Mean true/pred by kind")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("nm")

    ax = fig.add_subplot(gs[1, 1])
    if al.any():
        ax.plot(wl, Y[al.to_numpy()].mean(0), "k-", lw=2, label="alive true")
        ax.plot(wl, Yhat[al.to_numpy()].mean(0), color="#c0392b", ls="--", lw=2, label="alive pred")
    if (~al).any():
        ax.plot(wl, Y[(~al).to_numpy()].mean(0), color="#95a5a6", lw=1.5, label="dead true")
        ax.plot(wl, Yhat[(~al).to_numpy()].mean(0), color="#95a5a6", ls="--", lw=1.5, label="dead pred")
    ax.set_title("Alive vs dead mean")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("nm")

    ax = fig.add_subplot(gs[1, 2])
    resid = Yhat - Y
    ax.plot(wl, resid.mean(0), color="#7f8c8d", label="all")
    if al.any():
        ax.plot(wl, resid[al.to_numpy()].mean(0), color="#c0392b", label="alive")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_title("Residual pred−true")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("nm")

    # examples
    alive_i = np.where(al.to_numpy())[0]
    dead_i = np.where(~al.to_numpy())[0]
    order_a = alive_i[np.argsort(df.loc[al, "cos"].to_numpy())]
    picks = {
        "alive worst": order_a[:3] if len(order_a) >= 3 else order_a,
        "alive best": order_a[-3:][::-1] if len(order_a) >= 3 else order_a,
        "dead sample": dead_i[:3] if len(dead_i) >= 3 else dead_i,
    }
    for col, (tag, idxs) in enumerate(picks.items()):
        ax = fig.add_subplot(gs[2, col])
        for j, i in enumerate(np.asarray(idxs).ravel()[:3]):
            off = j * 0.2
            ax.plot(wl, Y[i] + off, "k-", lw=1.2)
            ax.plot(wl, Yhat[i] + off, color="#c0392b", ls="--", lw=1.2)
            ax.text(
                wl[-1],
                float(Y[i, -1] + off),
                f"  {df.iloc[i].id} cos={df.iloc[i].cos:.2f}",
                fontsize=7,
                va="center",
            )
        ax.set_title(tag)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("nm")

    fig.suptitle(
        f"Dashboard — Imax-norm + peak@0 PCA | gate=alive | n={len(df)} in train",
        fontsize=13,
        y=0.995,
    )
    fig.savefig(out / "dashboard.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'dashboard.png'}")

    # ---------- grids all ----------
    grid_dir = out / "grids_all"
    grid_dir.mkdir(parents=True, exist_ok=True)
    # alive first then dead, by id
    order = list(alive_i[np.argsort([ids_p[i] for i in alive_i])]) + list(
        dead_i[np.argsort([ids_p[i] for i in dead_i])]
    )
    n_pages = int(math.ceil(len(order) / PER_PAGE))
    for p in range(n_pages):
        chunk = order[p * PER_PAGE : (p + 1) * PER_PAGE]
        fig, axes = plt.subplots(4, 4, figsize=(14.0, 10.5), dpi=120, sharex=True)
        axes = axes.ravel()
        for ax_i, ax in enumerate(axes):
            if ax_i >= len(chunk):
                ax.axis("off")
                continue
            i = chunk[ax_i]
            ax.plot(wl, Y[i], "k-", lw=1.4, label="true")
            ax.plot(wl, Yhat[i], color="#c0392b", ls="--", lw=1.3, label="pred")
            r = df.iloc[i]
            tag = "ALIVE" if r.alive else "dead"
            ax.set_title(
                f"{r.id} [{r.kind}] {tag}\n"
                f"cos={r.cos:.3f} I {r.Imax:.2f}->{r.Imax_pred:.2f}  "
                f"lmax {r.lmax:.0f}->{r.lmax_pred:.0f} p={r.p_alive:.2f}",
                fontsize=7.5,
            )
            ax.grid(True, alpha=0.3)
            if ax_i == 0:
                ax.legend(frameon=False, fontsize=7)
            ax.set_ylabel("A")
        for ax in axes[max(0, len(chunk) - 4) : len(chunk)]:
            ax.set_xlabel("nm")
        fig.suptitle(
            f"Aligned-PCA true vs pred — page {p+1}/{n_pages} (Imax-norm, peak@0, alive gate)",
            fontsize=12,
        )
        fig.tight_layout()
        path = grid_dir / f"page_{p+1:02d}_of_{n_pages:02d}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")

    np.savez_compressed(
        out / "aligned_pca_arrays.npz",
        wl=wl,
        grid=grid,
        Y=Y,
        Yhat=Yhat,
        S_al=S_al,
        alive=alive,
        imax=imax,
        lmax=lmax,
        Z_pred=Z_pred,
    )
    print(f"done in {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
