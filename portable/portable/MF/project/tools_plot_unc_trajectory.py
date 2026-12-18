# -*- coding: utf-8 -*-
"""
Unc trajectory for Aligned-PCA — same idea as handoff plot_aligned_pca_unc_al.py,
but imports from closed_loop (notebook Bayes B algorithm).

Fit AlignedPCASurrogate on base + Bayes[:n], probe unc vs n_bayes.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Pin MKL before importing spectral_al / scipy (Windows 0xC06D007F otherwise).
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from closed_loop.spectral_al.acquisition import make_probe
from closed_loop.spectral_al.aligned_pca_surrogate import AlignedPCASurrogate
from closed_loop.spectral_al.config import SpectralALConfig
from closed_loop.spectral_al.data import load_dataset


def _unique_bayes_indices(ids, kinds) -> list[int]:
    out: list[int] = []
    seen: set[str] = set()
    for i, (rid, kind) in enumerate(zip(ids, kinds)):
        if str(kind).lower() != "bayes":
            continue
        key = str(rid)
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    # chronological by BayesN
    def _key(i: int) -> int:
        m = re.search(r"(\d+)", str(ids[i]))
        return int(m.group(1)) if m else i

    return sorted(out, key=_key)


def _plot(df: pd.DataFrame, out: Path, t0: float) -> Path:
    z0 = float(df.unc_z_mean.iloc[0])
    a0 = float(df.unc_al_mean.iloc[0])
    i0 = float(df.unc_I_mean.iloc[0])
    g0 = float(df.unc_gate_mean.iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    ax = axes[0, 0]
    ax.plot(df.n_bayes, df.unc_z_mean, "o-", color="#8e44ad", ms=2.5, label="mean")
    ax.set_ylabel("unc_z = ΣVar(z)")
    ax.set_title(f"shape  {z0:.2f} → {df.unc_z_mean.iloc[-1]:.2f}  ({df.unc_z_mean.iloc[-1]/z0:.2%})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(df.n_bayes, df.unc_I_mean, "o-", color="#e67e22", ms=2.5, label="dual amp")
    ax.set_ylabel("unc_I = Var(log I) dual")
    ax.set_title(f"amp  {i0:.3f} → {df.unc_I_mean.iloc[-1]:.3f}  ({df.unc_I_mean.iloc[-1]/i0:.2%})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(df.n_bayes, df.unc_al_mean, "o-", color="#c0392b", ms=2.5, label="unc_al")
    ax.plot(df.n_bayes, df.unc_gate_mean, "s--", color="#16a085", ms=2.0, label="unc_gate")
    ax.set_xlabel("n_bayes")
    ax.set_ylabel("AL / gate unc")
    ax.set_title(
        f"unc_al  {a0:.2f} → {df.unc_al_mean.iloc[-1]:.2f}  ({df.unc_al_mean.iloc[-1]/a0:.2%})  |  "
        f"gate {g0:.3f} → {df.unc_gate_mean.iloc[-1]:.3f}"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(df.n_bayes, df.unc_z_mean / z0, "-", color="#8e44ad", lw=1.6, label="z / z0")
    ax.plot(df.n_bayes, df.unc_al_mean / a0, "-", color="#c0392b", lw=1.6, label="al / al0")
    ax.plot(df.n_bayes, df.unc_I_mean / i0, "-", color="#e67e22", lw=1.4, label="I / I0")
    ax.axhline(0.5, color="0.5", ls=":", lw=1)
    ax.set_xlabel("n_bayes")
    ax.set_ylabel("relative to n=0")
    ax.set_title("relative probe unc (AlignedPCASurrogate)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Aligned-PCA AL unc (mf_closed_loop)  |  to {df.last_id.iloc[-1]}  |  {time.time()-t0:.0f}s",
        fontsize=11,
    )
    fig.tight_layout()
    png = out / "aligned_pca_unc_al.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print("saved", png)
    return png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    t0 = time.time()
    cfg = SpectralALConfig()
    if args.fast:
        cfg.evr_probe_n = 80
        cfg.candidate_sobol = 240

    out = cfg.out_dir / "al_rounds" / "aligned_pca_shape"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "aligned_pca_unc_al.csv"

    print("=== load dataset (closed_loop Aligned-PCA) ===")
    ds = load_dataset(cfg, rebuild=args.rebuild)
    X = np.asarray(ds["X"], float)
    Y = np.asarray(ds["Y"], float)
    wl = np.asarray(ds["wl"], float)
    ids = list(ds["ids"])
    kinds = list(ds["kinds"])

    base_idx = [i for i, k in enumerate(kinds) if k in cfg.base_kinds]
    bayes_idx = _unique_bayes_indices(ids, kinds)
    bayes_ids = [ids[i] for i in bayes_idx]
    print(f"base={len(base_idx)}  bayes={len(bayes_idx)}  stride={args.stride}")

    ag_min = max(float(np.quantile(X[:, 0], 0.05)), 0.05)
    probe = make_probe(
        X,
        n=cfg.evr_probe_n,
        seed=cfg.random_seed + 199,
        min_dist=cfg.min_input_dist,
        ag_min=ag_min,
    )
    print(f"probe={len(probe)}")

    ns = list(range(0, len(bayes_idx) + 1, max(args.stride, 1)))
    if ns[-1] != len(bayes_idx):
        ns.append(len(bayes_idx))

    rows: list[dict] = []
    for n in ns:
        train = base_idx + bayes_idx[:n]
        model = AlignedPCASurrogate.fit(X[train], Y[train], wl, cfg=cfg)
        uz = model.uncertainty_shape(probe)
        uI = model.uncertainty_intensity(probe)
        ug = model.uncertainty_gate(probe)
        ua = model.uncertainty_al(probe)
        last = "IHS+chemixtry" if n == 0 else bayes_ids[n - 1]
        rows.append(
            {
                "n_bayes": n,
                "n_train": len(train),
                "n_shape_teachers": int(model.n_teachers),
                "n_pca": int(model.pca.n_components_),
                "last_id": last,
                "unc_z_mean": float(np.mean(uz)),
                "unc_z_median": float(np.median(uz)),
                "unc_I_mean": float(np.mean(uI)),
                "unc_gate_mean": float(np.mean(ug)),
                "unc_al_mean": float(np.mean(ua)),
            }
        )
        if n % max(10, args.stride) == 0 or n in (0, ns[-1]):
            r = rows[-1]
            print(
                f"n={n:3d}  z={r['unc_z_mean']:.3f}  I={r['unc_I_mean']:.3f}  "
                f"al={r['unc_al_mean']:.3f}  {last}"
            )

    df = pd.DataFrame(rows).drop_duplicates("n_bayes", keep="last").sort_values("n_bayes")
    df.to_csv(csv_path, index=False)
    print("saved", csv_path)
    png = _plot(df, out, t0)
    z0, z1 = float(df.unc_z_mean.iloc[0]), float(df.unc_z_mean.iloc[-1])
    print(f"DONE {time.time()-t0:.1f}s  unc_z {z0:.3f}->{z1:.3f} ({z1/z0:.2%})")
    print("PNG", png)


if __name__ == "__main__":
    main()
