# -*- coding: utf-8 -*-
"""
Bayes AL next point — Aligned-PCA surrogate (SEPARATE from hierarchical next_point.py).

Does not modify the old EVR/hierarchical pipeline. Writes to:
  artifacts/al_rounds/aligned_pca/round_NNN/
and mirrors paste into:
  artifacts/al_rounds/round_NNN/
so dataset loading still finds recipes.

Usage:
  portable\\BAR2\\runtime\\python\\python.exe -u campaigns\\spectral_al\\next_point_aligned_pca.py
  ... --acq local_unc
  ... --no-rebuild
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from closed_loop.spectral_al.acquisition import (  # noqa: E402
    filter_candidates,
    input_diversity,
    make_probe,
    score_hybrid,
    sobol_candidates,
    sobol_candidates_alive_prior,
)
from closed_loop.spectral_al.aligned_pca_surrogate import (  # noqa: E402
    AlignedPCASurrogate,
    score_aligned_evr,
)
from closed_loop.spectral_al.config import SpectralALConfig  # noqa: E402
from closed_loop.spectral_al.data import load_dataset  # noqa: E402
from closed_loop.spectral_al.next_point import (  # noqa: E402
    FREE,
    MIN_ON_FRAC_TOTAL,
    filter_export_consistent,
    filter_min_on_components,
    free_to_absolute_flows,
    measured_bayes_ids,
    relative_export,
    survives_relative_export,
)


def load_unmeasured_proposals(al_rounds: Path, share: Path) -> np.ndarray:
    """Unmeasured proposals from both hierarchical and aligned_pca round folders."""
    done = measured_bayes_ids(share)
    rows = []
    patterns = [
        al_rounds.glob("round_*/next_point.json"),
        (al_rounds / "aligned_pca").glob("round_*/next_point.json"),
    ]
    for it in patterns:
        for p in sorted(it):
            try:
                bid = int(p.parent.name.split("_")[1])
            except Exception:
                continue
            if bid in done:
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                rows.append([float(d[f"x_{n}"]) for n in FREE])
            except Exception:
                continue
    return np.asarray(rows, float) if rows else np.zeros((0, len(FREE)))


def suggest_once(
    *,
    acq: str = "global_evr",
    no_rebuild: bool = False,
    alpha_shape: float = 1.0,
    alpha_I: float = 0.5,
    alpha_gate: float = 0.25,
    fast: bool | None = None,
    candidate_sobol: int | None = None,
    evr_probe_n: int | None = None,
    artifacts_dir: str | Path | None = None,
    share_dir: str | Path | None = None,
):
    """
    Fit AlignedPCASurrogate on current dataset and propose one next paste.

    ``fast=True`` (or env SPECTRAL_AL_FAST=1): smaller Sobol/probe for CI / smoke tests.
    Always safe to call from a subprocess (worker sets MPLBACKEND=Agg).

    ``artifacts_dir``: folder for round_NNN (default
    ``campaign_runs/spectral_al_artifacts/al_rounds/aligned_pca``).
    When set, ``cfg.out_dir`` is pinned to that tree's artifact root so recipes
    and dataset cache stay isolated from the default AL track.

    ``share_dir``: folder with IHS_/Bayes*_Absorbance*.txt for training
    (default ``C:\\share``). Pass a separate folder to isolate a campaign.
    """
    import os

    class _Args:
        pass

    args = _Args()
    args.acq = acq
    args.no_rebuild = no_rebuild
    args.alpha_shape = alpha_shape
    args.alpha_I = alpha_I
    args.alpha_gate = alpha_gate

    cfg = SpectralALConfig()
    if share_dir is None:
        env_share = os.environ.get("SPECTRAL_SHARE_DIR", "").strip()
        share_dir = env_share or None
    if share_dir:
        cfg.share_dir = Path(share_dir).expanduser().resolve()

    if fast is None:
        fast = os.environ.get("SPECTRAL_AL_FAST", "").strip() in ("1", "true", "yes")
    if fast:
        cfg.candidate_sobol = int(candidate_sobol or 240)
        cfg.evr_probe_n = int(evr_probe_n or 120)
        print(f"[fast] candidate_sobol={cfg.candidate_sobol} evr_probe_n={cfg.evr_probe_n}")
    else:
        if candidate_sobol is not None:
            cfg.candidate_sobol = int(candidate_sobol)
        if evr_probe_n is not None:
            cfg.evr_probe_n = int(evr_probe_n)

    if artifacts_dir:
        out_ap = Path(artifacts_dir).expanduser().resolve()
        if out_ap.name != "aligned_pca":
            out_ap = out_ap / "aligned_pca"
        out_root = out_ap.parent
        # Keep load_dataset recipe lookup + cache inside this artifact tree.
        cfg.out_dir = out_root.parent
    else:
        out_root = cfg.out_dir / "al_rounds"
        out_ap = out_root / "aligned_pca"
    out_ap.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.share_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=== aligned-PCA next_point (legacy hierarchical untouched) ===")
    print(f"acq={args.acq}  rebuild={not args.no_rebuild}")
    print(f"share_dir={cfg.share_dir}")
    print(f"out_dir={cfg.out_dir}")
    ds = load_dataset(cfg, rebuild=not args.no_rebuild)
    X = np.asarray(ds["X"], float)
    Y = np.asarray(ds["Y"], float)
    wl = np.asarray(ds["wl"], float)
    n_bayes = sum(1 for k in ds["kinds"] if k == "bayes")
    print(f"n_train={len(X)}  bayes_in_train={n_bayes}  wl={wl.min():.0f}-{wl.max():.0f}")

    measured = measured_bayes_ids(cfg.share_dir)
    max_meas = max(measured) if measured else 0
    # Advance past unmeasured proposals already on disk (aligned_pca + classic mirrors),
    # so a second run yields Bayes N+2 instead of overwriting N+1.
    max_prop = max_meas
    for base in (out_ap, out_root):
        for p in base.glob("round_*/next_point.json"):
            try:
                bid = int(p.parent.name.split("_")[1])
            except Exception:
                continue
            if bid not in measured:
                max_prop = max(max_prop, bid)
    round_id = max_prop + 1
    round_dir = out_ap / f"round_{round_id:03d}"
    if round_dir.exists():
        print(f"overwrite aligned_pca/round_{round_id:03d}")
    else:
        print(
            f"open aligned_pca/round_{round_id:03d} "
            f"(measured max={max_meas}, pending_max={max_prop})"
        )
    round_dir.mkdir(parents=True, exist_ok=True)

    # mirror folder for dataset recipe loader
    mirror = out_root / f"round_{round_id:03d}"
    mirror.mkdir(parents=True, exist_ok=True)

    print("=== fit AlignedPCASurrogate ===")
    model = AlignedPCASurrogate.fit(X, Y, wl, cfg=cfg)
    print(
        f"alive teachers={model.n_teachers}/{len(X)}  "
        f"PCA_k={model.pca.n_components_}  "
        f"EVR={float(model.pca.explained_variance_ratio_.sum()):.3f}"
    )

    print("=== candidates ===")
    pending = load_unmeasured_proposals(out_root, cfg.share_dir)
    X_block = X
    if len(pending):
        X_block = np.vstack([X, pending])
        print(f"block {len(pending)} unmeasured proposal(s)")

    n_pool = max(cfg.candidate_sobol, 1200)
    seed_c = cfg.random_seed + round_id + 17 * n_bayes + 333  # offset vs hierarchical
    n_prior = int(round(n_pool * float(cfg.cand_alive_prior_frac)))
    n_sobol = max(n_pool - n_prior, 200)
    X_alive = X[model.alive_mask] if int(model.alive_mask.sum()) >= 3 else X
    cand = np.vstack(
        [
            sobol_candidates(n_sobol, X.shape[1], seed=seed_c),
            sobol_candidates_alive_prior(n_prior, X_alive, seed=seed_c + 91),
        ]
    )
    print(f"pool: sobol={n_sobol} + alive_prior={n_prior}")

    cand = filter_candidates(cand, X_block, cfg.min_input_dist)
    ag_min = max(float(np.quantile(X[:, 0], 0.05)), 0.05)
    cand = cand[cand[:, 0] >= ag_min]
    print(f"after min_dist/Ag>={ag_min:.3f}: {len(cand)}")
    cand = filter_min_on_components(cand, min_frac=MIN_ON_FRAC_TOTAL)
    print(f"after min-on: {len(cand)}")
    n_before = len(cand)
    cand = filter_export_consistent(cand, min_frac=MIN_ON_FRAC_TOTAL)
    print(f"after paste round-trip: {len(cand)} (dropped {n_before - len(cand)})")
    if len(cand) == 0:
        print("no candidates — abort")
        return {"ok": False, "error": "no candidates"}

    n_on = (cand > 1e-6).sum(axis=1)
    print(f"candidate n_on mean={n_on.mean():.2f}")

    unc_local = model.uncertainty_al(
        cand,
        alpha_shape=args.alpha_shape,
        alpha_I=args.alpha_I,
        alpha_gate=args.alpha_gate,
    )

    probe = make_probe(
        X,
        n=cfg.evr_probe_n,
        seed=cfg.random_seed + 199,
        min_dist=cfg.min_input_dist,
        ag_min=ag_min,
    )
    print(f"probe size={len(probe)}")

    if args.acq == "local_unc":
        primary = unc_local
        evr_parts = {
            "evr_shape": np.zeros(len(cand)),
            "evr_gate": np.zeros(len(cand)),
            "evr_I": np.zeros(len(cand)),
            "p_alive": model.alive_weight(cand),
            "probe_unc_shape_mean": np.full(len(cand), float(model.uncertainty_shape(probe).mean())),
            "probe_unc_I_mean": np.full(len(cand), float(model.uncertainty_intensity(probe).mean())),
        }
        print("primary = local aligned unc_al")
    else:
        primary, evr_parts = score_aligned_evr(
            model,
            cand,
            probe,
            alpha_shape=args.alpha_shape,
            alpha_I=args.alpha_I,
            alpha_gate=args.alpha_gate,
            gamma_dead=cfg.evr_gamma_dead,
        )
        print(
            f"primary = aligned EVR  "
            f"probe_uz={float(evr_parts['probe_unc_shape_mean'][0]):.3f}  "
            f"probe_uI={float(evr_parts['probe_unc_I_mean'][0]):.3f}"
        )

    # novelty proxy: local shape unc (no fancy posterior samples yet)
    nov = model.uncertainty_shape(cand) * np.clip(model.alive_weight(cand), 0.15, 1.0)
    div = input_diversity(cand, X_block)
    score = score_hybrid(
        nov,
        primary,
        div,
        alpha=cfg.hybrid_alpha_novelty,
        beta=cfg.hybrid_beta_evr,
        gamma=cfg.hybrid_gamma_div,
    )
    p_cand = model.alive_weight(cand)

    def _paste_n_on(xx: np.ndarray) -> int:
        """How many free reagents stay on after integer paste (excl. ASC/TEOS)."""
        rel = relative_export(xx, min_frac=MIN_ON_FRAC_TOTAL)
        if rel is None or not survives_relative_export(xx):
            return 0
        return sum(1 for n in FREE if float(rel.get(n, 0.0)) > 0.5)

    # Prefer likely-alive, non-degenerate paste (≥3 free reagents on).
    # Reject Ag-only / 1-component pastes that survived soft filters.
    order = np.argsort(-score)
    j = int(order[0])
    chosen = False
    for thr in (0.50, 0.35, 0.25, 0.15):
        for ii in order[:80]:
            ii = int(ii)
            if float(p_cand[ii]) < thr:
                continue
            if _paste_n_on(cand[ii]) < 3:
                continue
            j = ii
            chosen = True
            if j != int(order[0]):
                print(
                    f"alive+paste filter p>={thr} n_on>=3: "
                    f"prefer cand {j} over raw argmax {int(order[0])}"
                )
            break
        if chosen:
            break
    if not chosen:
        # last resort: any paste-valid among top scores
        for ii in order[:120]:
            ii = int(ii)
            if _paste_n_on(cand[ii]) >= 3:
                j = ii
                print(f"fallback paste n_on>=3: cand {j}")
                break
    x = cand[j]
    if _paste_n_on(x) < 3:
        print("ERROR: no candidate with paste n_on>=3 — abort")
        return {"ok": False, "error": "paste n_on<3"}

    Yhat, Ystd, I_mu, I_std, w_alive = model.predict_spectrum(x[None, :])
    A_hat, A_std = Yhat[0], Ystd[0]
    total_free = 900.0
    flows = free_to_absolute_flows(x, total_free=total_free)

    row = {
        "round": round_id,
        "model": "aligned_pca",
        "acq_mode": args.acq,
        "score": float(score[j]),
        "evr_primary": float(primary[j]),
        "evr_shape": float(evr_parts["evr_shape"][j]),
        "evr_gate": float(evr_parts["evr_gate"][j]),
        "evr_I": float(evr_parts["evr_I"][j]),
        "unc_al_local": float(unc_local[j]),
        "unc_z": float(model.uncertainty_shape(x[None, :])[0]),
        "unc_I": float(model.uncertainty_intensity(x[None, :])[0]),
        "novelty": float(nov[j]),
        "div_input": float(div[j]),
        "dist_input_nn": float(np.linalg.norm(X - x[None, :], axis=1).min()),
        "n_on": int((x > 1e-6).sum()),
        "I_pred": float(I_mu[0]),
        "I_std": float(I_std[0]),
        "alive_weight": float(w_alive[0]),
        "p_alive_evr": float(evr_parts["p_alive"][j]),
        "n_shape_teachers": int(model.n_teachers),
        "pca_k": int(model.pca.n_components_),
        "probe_unc_shape_mean": float(evr_parts["probe_unc_shape_mean"][0]),
        "probe_unc_I_mean": float(evr_parts["probe_unc_I_mean"][0]),
        **{f"x_{n}": float(x[k]) for k, n in enumerate(FREE)},
        **{f"flow_{k}": v for k, v in flows.items()},
    }
    pd.DataFrame([row]).to_csv(round_dir / "next_point.csv", index=False)
    (round_dir / "next_point.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    top5 = np.argsort(-score)[:5]
    rows5 = []
    for rank, jj in enumerate(top5):
        xx = cand[jj]
        ff = free_to_absolute_flows(xx, total_free=total_free)
        Iw, _ = model.predict_intensity(xx[None, :])
        ww = model.alive_weight(xx[None, :])
        rows5.append(
            {
                "rank": rank,
                "score": float(score[jj]),
                "evr_primary": float(primary[jj]),
                "evr_shape": float(evr_parts["evr_shape"][jj]),
                "unc_al_local": float(unc_local[jj]),
                "n_on": int((xx > 1e-6).sum()),
                "I_pred": float(Iw[0]),
                "alive_weight": float(ww[0]),
                "dist_nn": float(np.linalg.norm(X - xx[None, :], axis=1).min()),
                **{f"x_{n}": float(xx[k]) for k, n in enumerate(FREE)},
                **{f"flow_{k}": v for k, v in ff.items() if k in FREE or k in ("ASC", "sum")},
            }
        )
    pd.DataFrame(rows5).to_csv(round_dir / "top5.csv", index=False)

    # plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(model.wl, A_hat, "C0-", lw=1.8, label="pred A")
    axes[0].fill_between(
        model.wl,
        np.maximum(A_hat - 1.96 * A_std, 0.0),
        A_hat + 1.96 * A_std,
        color="C0",
        alpha=0.25,
        label="±95% proxy",
    )
    axes[0].set_xlim(325, 700)
    axes[0].set_xlabel("nm")
    axes[0].set_ylabel("A")
    axes[0].set_title(f"Aligned-PCA Bayes {round_id} — pred absorbance")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    S_mu = A_hat / max(float(I_mu[0]), 1e-12)
    axes[1].plot(model.wl, S_mu, "C0-", lw=1.8)
    axes[1].set_xlim(325, 700)
    axes[1].set_xlabel("nm")
    axes[1].set_ylabel("s ~ A/I")
    axes[1].set_title(f"I^={I_mu[0]:.2f}  p_alive={w_alive[0]:.2f}  unc_z={row['unc_z']:.2f}")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(round_dir / "next_pred_spectrum.png", dpi=150)
    plt.close(fig)

    from closed_loop.spectral_al.paste import PUMP_ORDER

    rel = relative_export(x, min_frac=MIN_ON_FRAC_TOTAL)
    if rel is None or not survives_relative_export(x):
        print("ERROR: chosen point failed paste round-trip")
        return {"ok": False, "error": "paste round-trip"}
    vel = [int(rel[k]) for k in PUMP_ORDER]
    paste = (
        f"selected_velocities = [{', '.join(str(v) for v in vel)}]  "
        f"# bayes {round_id} aligned_pca"
    )
    (round_dir / "selected_velocities.txt").write_text(paste + "\n", encoding="utf-8")

    # mirror for data.py recipe lookup (tag model)
    shutil.copy2(round_dir / "selected_velocities.txt", mirror / "selected_velocities.txt")
    shutil.copy2(round_dir / "next_point.json", mirror / "next_point.json")
    # note file so hierarchical folder is not mistaken as hierarchical pick
    (mirror / "SOURCE_aligned_pca.txt").write_text(
        f"Generated by next_point_aligned_pca.py for Bayes {round_id}\n"
        f"Full artifacts: {round_dir}\n",
        encoding="utf-8",
    )

    print("\n========== NEXT POINT aligned-PCA (bayes %d) ==========" % round_id)
    print(paste)
    print("free-norm:", {n: round(float(x[k]), 4) for k, n in enumerate(FREE)})
    print(
        "acq=%s  n_on=%d  EVR=%.4f (shape=%.4f I=%.4f)  local=%.3f"
        % (
            args.acq,
            row["n_on"],
            row["evr_primary"],
            row["evr_shape"],
            row["evr_I"],
            row["unc_al_local"],
        )
    )
    print(
        "I_pred=%.3f+/-%.3f  p_alive=%.2f  score=%.3f  dist_nn=%.3f"
        % (row["I_pred"], row["I_std"], row["alive_weight"], row["score"], row["dist_input_nn"])
    )
    print("saved ->", round_dir)
    print("mirror paste ->", mirror)
    print("DONE %.1fs" % (time.time() - t0))
    print("After measuring: put Bayes spectrum on share, re-run this script.")

    return {
        "ok": True,
        "selected_velocities": [float(v) for v in vel],
        "round": int(round_id),
        "score": float(row.get("score", 0.0)),
        "round_dir": str(round_dir),
        # probe unc (for closed-loop plateau stop; handoff global_evr track)
        "probe_unc_shape_mean": float(row.get("probe_unc_shape_mean", float("nan"))),
        "probe_unc_I_mean": float(row.get("probe_unc_I_mean", float("nan"))),
        "unc_al_local": float(row.get("unc_al_local", float("nan"))),
        "evr_primary": float(row.get("evr_primary", float("nan"))),
        "acq": str(row.get("acq", args.acq)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Next Bayes point via aligned-PCA surrogate")
    ap.add_argument("--acq", choices=("global_evr", "local_unc"), default="global_evr")
    ap.add_argument("--no-rebuild", action="store_true")
    ap.add_argument("--alpha-shape", type=float, default=1.0)
    ap.add_argument("--alpha-I", type=float, default=0.5)
    ap.add_argument("--alpha-gate", type=float, default=0.25)
    args = ap.parse_args()
    out = suggest_once(
        acq=args.acq,
        no_rebuild=args.no_rebuild,
        alpha_shape=args.alpha_shape,
        alpha_I=args.alpha_I,
        alpha_gate=args.alpha_gate,
    )
    if not out.get("ok"):
        raise SystemExit(out.get("error") or "suggest_once failed")



if __name__ == "__main__":
    main()
