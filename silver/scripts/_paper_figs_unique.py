# -*- coding: utf-8 -*-
"""Publication figures — journal look, unique recipes, I_target=1.2."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, MultipleLocator

from closed_loop.objective import ObjectiveConfig, SpectrumObjective, TargetSpec
from closed_loop.spectrum import load_spectrum_mean

sys.stdout.reconfigure(encoding="utf-8")

OUT = Path("campaign_runs/paper_figs")
OUT.mkdir(parents=True, exist_ok=True)

# --- journal palette ---
INK = "#1a1a1a"
SOFT = "#6e6e6e"
RULE = "#c8c8c8"
ACCENT = "#c45c26"  # warm accent for best / best-so-far
POINT = "#3d5a80"  # steel blue
FILL = "#eef2f6"

CMAP = LinearSegmentedColormap.from_list(
    "paper",
    ["#f7f4ef", "#c9d6e3", "#6b8cae", "#2f4c6e", "#1a2f45"],
)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 180,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

target = TargetSpec(
    lambda_nm=411.0,
    lambda_tol_nm=2.0,
    intensity=1.2,
    intensity_tol=0.15,
    intensity_at="peak",
    intensity_min=0.9,
    fwhm=70.0,
    fwhm_tol=10.0,
    fwhm_max=80.0,
    w_lambda=1.5,
    w_intensity=1.5,
    w_fwhm=0.7,
)
obj = SpectrumObjective(
    ObjectiveConfig(mode="target", target=target, window_nm=(340.0, 750.0), match_success=0.95)
)

pts = pd.read_csv("campaign_runs/points.csv").sort_values("n").reset_index(drop=True)
xcols = ["x_Ag", "x_ASC", "x_KOH", "x_CTAB"]
pts["xkey"] = pts[xcols].round(6).astype(str).agg("|".join, axis=1)
uniq = pts.groupby("xkey", sort=False).head(1).copy().reset_index(drop=True)

rows = []
for _, r in uniq.iterrows():
    path = Path(str(r.sample_path))
    feats = obj.evaluate(path)
    m = feats.metrics
    rows.append(
        {
            "n": int(r.n),
            "phase": str(r.phase),
            "x_Ag": float(r.x_Ag),
            "x_ASC": float(r.x_ASC),
            "x_KOH": float(r.x_KOH),
            "x_CTAB": float(r.x_CTAB),
            "xkey": r.xkey,
            "sample_path": str(path),
            "y_old": float(r.y),
            "y_new": float(feats.y) if np.isfinite(feats.y) else np.nan,
            "gates_ok": bool(feats.gates_ok),
            "lambda_max": float(m.get("lambda_max", np.nan)),
            "intensity_max": float(m.get("intensity_max", np.nan)),
            "fwhm": float(m.get("fwhm", np.nan)),
        }
    )

u = pd.DataFrame(rows).sort_values("n").reset_index(drop=True)
u["k"] = np.arange(1, len(u) + 1)
u["best_new"] = u.y_new.cummax()
u["is_ihs"] = u.phase.astype(str).str.lower().eq("ihs")
if not u.is_ihs.any():
    u["is_ihs"] = u.n <= 30
u.to_csv(OUT / "unique_rescored_I1p2.csv", index=False)

best = u.loc[u.y_new.idxmax()]
k_ihs_end = int(u.loc[u.is_ihs, "k"].max()) if u.is_ihs.any() else 0
print(f"N={len(u)} best_k={int(best.k)} y={best.y_new:.4f}")


def save(fig, stem: str) -> None:
    for ext in ("png", "pdf"):
        path = OUT / f"{stem}.{ext}"
        tmp = OUT / f"{stem}.__tmp__.{ext}"
        fig.savefig(tmp, format=ext, facecolor="white")
        tmp.replace(path)
        print("wrote", path)


# ===================== FIG 1 convergence =====================
fig, ax = plt.subplots(figsize=(6.0, 3.55))
if k_ihs_end:
    ax.axvspan(0.5, k_ihs_end + 0.5, color=FILL, zorder=0, lw=0)
    ax.axvline(k_ihs_end + 0.5, color=RULE, lw=0.7, zorder=1)

# points
ax.scatter(
    u.k,
    u.y_new,
    s=28,
    c=POINT,
    alpha=0.78,
    edgecolors="white",
    linewidths=0.4,
    zorder=3,
)
# best-so-far
ax.plot(u.k, u.best_new, color=ACCENT, lw=1.7, solid_capstyle="round", zorder=4)
# success line — thin, no label clutter
ax.axhline(0.95, color=SOFT, ls=(0, (3, 2.5)), lw=0.8, zorder=2)
# best marker: dark core + accent ring
ax.scatter([best.k], [best.y_new], s=36, c=INK, zorder=5, edgecolors="none")
ax.scatter(
    [best.k],
    [best.y_new],
    s=78,
    facecolors="none",
    edgecolors=ACCENT,
    linewidths=1.5,
    zorder=6,
)

ax.set_xlabel("Unique experiment")
ax.set_ylabel("Match score")
ax.set_xlim(0.5, len(u) + 0.5)
ax.set_ylim(-0.04, 1.06)
ax.xaxis.set_major_locator(MultipleLocator(10))
ax.yaxis.set_major_locator(MultipleLocator(0.2))
ax.tick_params(axis="both", which="both", length=3.2)
# tiny phase tags — outside plot, quiet
if k_ihs_end:
    ax.text(
        (1 + k_ihs_end) / 2,
        -0.14,
        "IHS",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        color=SOFT,
        fontsize=8,
        clip_on=False,
    )
    ax.text(
        (k_ihs_end + 1 + len(u)) / 2,
        -0.14,
        "Bayesian optimization",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        color=SOFT,
        fontsize=8,
        clip_on=False,
    )
fig.subplots_adjust(bottom=0.22)
save(fig, "fig1_convergence")
plt.close(fig)

# ===================== FIG 2 spectrum =====================
wl, mean = load_spectrum_mean(Path(best.sample_path))
m = (wl >= 340) & (wl <= 750)
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.fill_between(wl[m], 0, mean[m], color=POINT, alpha=0.08, lw=0)
ax.plot(wl[m], mean[m], color=POINT, lw=1.8, solid_capstyle="round")
ax.axvline(411.0, color=SOFT, ls=(0, (3, 2.5)), lw=0.85)
ax.scatter([best.lambda_max], [best.intensity_max], s=28, c=INK, zorder=5, edgecolors="none")
ax.scatter(
    [best.lambda_max],
    [best.intensity_max],
    s=64,
    facecolors="none",
    edgecolors=ACCENT,
    linewidths=1.4,
    zorder=6,
)
ax.set_xlim(340, 750)
ax.set_ylim(0, max(1.35, float(best.intensity_max) * 1.12))
ax.set_xlabel("Wavelength / nm")
ax.set_ylabel("Absorbance")
ax.xaxis.set_major_locator(MultipleLocator(50))
ax.yaxis.set_major_locator(MultipleLocator(0.2))
save(fig, "fig2_best_spectrum")
plt.close(fig)

# ===================== FIG 3 composition =====================
fig, ax = plt.subplots(figsize=(4.8, 4.2))
order = np.argsort(u.y_new.values)  # low → high so best on top
uu = u.iloc[order]
sc = ax.scatter(
    uu.x_KOH,
    uu.x_CTAB,
    c=uu.y_new,
    cmap=CMAP,
    vmin=0,
    vmax=1,
    s=42,
    edgecolors="white",
    linewidths=0.45,
    zorder=3,
)
# best = same dark colormap fill, only accent ring (no hollow core)
ax.scatter(
    [best.x_KOH],
    [best.x_CTAB],
    c=[best.y_new],
    cmap=CMAP,
    vmin=0,
    vmax=1,
    s=56,
    edgecolors=ACCENT,
    linewidths=1.7,
    zorder=6,
)
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Match score")
cb.outline.set_visible(False)
cb.ax.tick_params(length=2.5, width=0.6)
ax.set_xlabel(r"KOH / µL min$^{-1}$")
ax.set_ylabel(r"CTAB / µL min$^{-1}$")
ax.set_xlim(-0.8, 28.5)
ax.set_ylim(-0.8, 26.5)
ax.xaxis.set_major_locator(MultipleLocator(5))
ax.yaxis.set_major_locator(MultipleLocator(5))
save(fig, "fig3_composition")
plt.close(fig)

# ===================== FIG 4 spectral feature space =====================
# Replaces odd 1.3→1.2 rescore scatter: λ_max vs peak intensity toward target
fig, ax = plt.subplots(figsize=(4.6, 4.0))
order = np.argsort(u.y_new.values)
uu = u.iloc[order]
# soft target guides
ax.axvline(411.0, color=RULE, lw=0.8, ls=(0, (3, 2.5)), zorder=1)
ax.axhline(1.2, color=RULE, lw=0.8, ls=(0, (3, 2.5)), zorder=1)
sc = ax.scatter(
    uu.lambda_max,
    uu.intensity_max,
    c=uu.y_new,
    cmap=CMAP,
    vmin=0,
    vmax=1,
    s=42,
    edgecolors="white",
    linewidths=0.45,
    zorder=3,
)
ax.scatter(
    [best.lambda_max],
    [best.intensity_max],
    c=[best.y_new],
    cmap=CMAP,
    vmin=0,
    vmax=1,
    s=56,
    edgecolors=ACCENT,
    linewidths=1.7,
    zorder=6,
)
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Match score")
cb.outline.set_visible(False)
cb.ax.tick_params(length=2.5, width=0.6)
ax.set_xlabel(r"$\lambda_{\mathrm{max}}$ / nm")
ax.set_ylabel("Peak absorbance")
# full unique-point range (no cropping)
pad_x = 12.0
pad_y = 0.08
ax.set_xlim(float(u.lambda_max.min()) - pad_x, float(u.lambda_max.max()) + pad_x)
ax.set_ylim(max(0.0, float(u.intensity_max.min()) - pad_y), float(u.intensity_max.max()) + pad_y)
ax.xaxis.set_major_locator(MultipleLocator(50))
ax.yaxis.set_major_locator(MultipleLocator(0.2))
save(fig, "fig4_spectral_space")
# remove obsolete rescore figure if present
for obsolete in ("fig4_rescore_scatter.png", "fig4_rescore_scatter.pdf"):
    p = OUT / obsolete
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass
plt.close(fig)

# ===================== FIG 4b FWHM vs intensity =====================
# Adaptive window around the lined-up FWHM cluster
fig, ax = plt.subplots(figsize=(4.6, 4.0))
fwhm = u.fwhm.replace([np.inf, -np.inf], np.nan)
core_mask = fwhm.notna() & (u.y_new >= 0.5) & (fwhm <= 120.0)
core = fwhm[core_mask]
if len(core) < 5:
    core = fwhm[fwhm.notna() & (fwhm <= 120.0)]
span = float(core.max() - core.min())
pad = max(4.0, 0.15 * span)
x_lo = min(float(core.min()), 70.0, float(best.fwhm)) - pad
x_hi = max(float(core.max()), 70.0, float(best.fwhm), float(target.fwhm_max or 80)) + pad
x_lo = max(40.0, x_lo)
in_view = fwhm.notna() & (fwhm >= x_lo) & (fwhm <= x_hi)
uu = u.loc[in_view].sort_values("y_new")

ax.axvline(70.0, color=RULE, lw=0.8, ls=(0, (3, 2.5)), zorder=1)
ax.axhline(1.2, color=RULE, lw=0.8, ls=(0, (3, 2.5)), zorder=1)
if target.fwhm_max is not None and x_lo < float(target.fwhm_max) < x_hi:
    ax.axvspan(x_lo, float(target.fwhm_max), color=FILL, zorder=0, lw=0)

sc = ax.scatter(
    uu.fwhm,
    uu.intensity_max,
    c=uu.y_new,
    cmap=CMAP,
    vmin=0,
    vmax=1,
    s=50,
    edgecolors="white",
    linewidths=0.45,
    zorder=3,
)
ax.scatter(
    [best.fwhm],
    [best.intensity_max],
    c=[best.y_new],
    cmap=CMAP,
    vmin=0,
    vmax=1,
    s=64,
    edgecolors=ACCENT,
    linewidths=1.7,
    zorder=6,
)
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Match score")
cb.outline.set_visible(False)
cb.ax.tick_params(length=2.5, width=0.6)
ax.set_xlabel("FWHM / nm")
ax.set_ylabel("Peak absorbance")
ax.set_xlim(x_lo, x_hi)
y_view = uu.intensity_max
pad_y = 0.08 * max(0.5, float(y_view.max() - y_view.min()))
ax.set_ylim(max(0.0, float(y_view.min()) - pad_y), float(y_view.max()) + pad_y)
x_span = x_hi - x_lo
step = 5 if x_span <= 50 else (10 if x_span <= 100 else 20)
ax.xaxis.set_major_locator(MultipleLocator(step))
ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
ax.grid(True, which="major", color=RULE, lw=0.55, alpha=0.65, zorder=0)
ax.set_axisbelow(True)
print(f"fig4b adaptive FWHM xlim=({x_lo:.1f}, {x_hi:.1f}) step={step} n_in_view={len(uu)}")
save(fig, "fig4b_fwhm_space")
plt.close(fig)

# ===================== FIG 5 top-3 spectra =====================
top = u.sort_values("y_new", ascending=False).head(3)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55), sharey=True)
for i, (ax, (_, r)) in enumerate(zip(axes, top.iterrows())):
    wl, mean = load_spectrum_mean(Path(r.sample_path))
    mm = (wl >= 340) & (wl <= 700)
    ax.fill_between(wl[mm], 0, mean[mm], color=POINT, alpha=0.07, lw=0)
    ax.plot(wl[mm], mean[mm], color=POINT, lw=1.5)
    ax.axvline(411, color=SOFT, ls=(0, (3, 2.5)), lw=0.75)
    ax.set_xlim(340, 700)
    ax.set_ylim(0, 1.35)
    ax.set_xlabel("Wavelength / nm")
    ax.text(
        0.95,
        0.92,
        f"{r.y_new:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=ACCENT if i == 0 else SOFT,
        fontsize=9,
    )
    ax.xaxis.set_major_locator(MultipleLocator(100))
axes[0].set_ylabel("Absorbance")
fig.subplots_adjust(wspace=0.08)
save(fig, "fig5_top5_spectra")
plt.close(fig)

print("done")
