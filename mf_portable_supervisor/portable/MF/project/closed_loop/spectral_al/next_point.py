# -*- coding: utf-8 -*-
"""
Bayesian AL — one next experiment.

Fits hierarchical model on ALL current data, scores candidates by
**global EVR** (expected drop of probe unc_shape/gate/I), not local unc(x).

Usage:
  python campaigns/spectral_al/next_point.py
"""
from __future__ import annotations

import json
import re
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
    score_global_evr,
    score_hybrid,
    score_lmc_fantasy_rerank,
    score_uncertainty_hierarchical,
    sobol_candidates,
    sobol_candidates_alive_prior,
)
from closed_loop.spectral_al.config import SpectralALConfig  # noqa: E402
from closed_loop.spectral_al.data import load_dataset  # noqa: E402
from closed_loop.spectral_al.hierarchical import HierarchicalSpectralModel  # noqa: E402
from closed_loop.spectral_al.metrics import make_weights  # noqa: E402


FREE = ("Ag", "Cit", "PVP", "PEG", "KOH", "CTAB")
# If a free component is "on", its share of total pump flow (incl. ASC=Ag) must be >= this.
MIN_ON_FRAC_TOTAL = 0.10


def free_to_absolute_flows(x_free: np.ndarray, total_free: float = 900.0) -> dict[str, float]:
    """
    free-norm fractions → μL/min-style flows.
    ASC locked = Ag (1:1). TEOS=0. total_free ≈ sum of free channels (IHS ~900).
    """
    x = np.asarray(x_free, float)
    x = np.maximum(x, 0.0)
    x = x / x.sum()
    flows = {n: float(x[i] * total_free) for i, n in enumerate(FREE)}
    flows["ASC"] = flows["Ag"]
    flows["TEOS"] = 0.0
    flows["sum"] = float(sum(flows[k] for k in ("TEOS", "Ag", "ASC", "Cit", "PVP", "PEG", "KOH", "CTAB")))
    return flows


def component_frac_of_total(x_free: np.ndarray) -> np.ndarray:
    """
    Fraction of *total* pump flow (free + ASC, ASC=Ag) for each free component.
    total = sum(free) + Ag = 1 + x_Ag  in free-norm units.
    So frac_i = x_i / (1 + x_Ag); for Ag channel itself pumps Ag+ASC → 2*x_Ag/(1+x_Ag).
    Constraint applies to each *included reagent line* that is on: Cit/PVP/PEG/KOH/CTAB
    and Ag (as Ag line; ASC mirrors Ag).
    """
    x = np.asarray(x_free, float)
    x = np.maximum(x, 0.0)
    s = x.sum()
    if s <= 0:
        return x
    x = x / s
    tot = 1.0 + x[0]  # + ASC
    return x / tot


def satisfies_min_on_frac(x_free: np.ndarray, min_frac: float = MIN_ON_FRAC_TOTAL, eps: float = 1e-6) -> bool:
    """
    Every free component is either off (~0) or >= min_frac of total flow.
    Ag uses its free share x_Ag/tot (the Ag pump line); ASC is locked equal and not a free choice.
    """
    x = np.asarray(x_free, float)
    x = np.maximum(x, 0.0)
    if x.sum() <= 0:
        return False
    x = x / x.sum()
    fr = component_frac_of_total(x)
    for i, f in enumerate(fr):
        if x[i] <= eps:
            continue  # off
        if f < min_frac - 1e-9:
            return False
    return True


def filter_min_on_components(cand: np.ndarray, min_frac: float = MIN_ON_FRAC_TOTAL) -> np.ndarray:
    keep = [i for i in range(len(cand)) if satisfies_min_on_frac(cand[i], min_frac=min_frac)]
    return cand[np.array(keep, int)] if keep else cand[:0]


def relative_export(x_free: np.ndarray, min_frac: float = MIN_ON_FRAC_TOTAL) -> dict[str, float] | None:
    """Integer chemixtry-style relative flows, or None if export violates min_frac."""
    from closed_loop.spectral_al.paste import free_to_relative

    free = {n: float(x_free[k]) for k, n in enumerate(FREE)}
    return free_to_relative(
        free, asc_ratio=1.0, round_unit=1.0, min_nonzero_fraction=min_frac, export_scale=1000.0
    )


def survives_relative_export(
    x_free: np.ndarray, min_frac: float = MIN_ON_FRAC_TOTAL, eps: float = 1e-6
) -> bool:
    """
    True iff free-norm point keeps the same on/off pattern after integer relative export.
    Prevents paste from silently zeroing a channel the model scored as 'on'.
    """
    x = np.asarray(x_free, float)
    x = np.maximum(x, 0.0)
    if x.sum() <= 0:
        return False
    x = x / x.sum()
    if not satisfies_min_on_frac(x, min_frac=min_frac, eps=eps):
        return False
    rel = relative_export(x, min_frac=min_frac)
    if rel is None:
        return False
    # optional free reagents that were on in free-norm must stay on in paste
    for i, name in enumerate(FREE):
        if name == "Ag":
            continue
        if x[i] > eps and float(rel.get(name, 0.0)) <= 0.0:
            return False
    return True


def filter_export_consistent(cand: np.ndarray, min_frac: float = MIN_ON_FRAC_TOTAL) -> np.ndarray:
    keep = [i for i in range(len(cand)) if survives_relative_export(cand[i], min_frac=min_frac)]
    return cand[np.array(keep, int)] if keep else cand[:0]


def measured_bayes_ids(share: Path) -> set[int]:
    ids = set()
    for p in share.glob("Bayes*_Absorbance__*.txt"):
        m = re.search(r"Bayes(\d+)_Absorbance", p.name, re.I)
        if m:
            ids.add(int(m.group(1)))
    return ids


def load_unmeasured_proposals(al_rounds: Path, share: Path) -> np.ndarray:
    """
    Exclude only proposals that are NOT yet measured.
    Policy: when user asks for a point, previous round is assumed measured and in train.
    """
    done = measured_bayes_ids(share)
    rows = []
    for p in sorted(al_rounds.glob("round_*/next_point.json")):
        try:
            bid = int(p.parent.name.split("_")[1])
        except Exception:
            continue
        if bid in done:
            continue  # measured → already in dataset / X
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append([float(d[f"x_{n}"]) for n in FREE])
        except Exception:
            continue
    return np.asarray(rows, float) if rows else np.zeros((0, len(FREE)))


def main():
    cfg = SpectralALConfig()
    cfg.batch_size = 1
    out = cfg.out_dir / "al_rounds"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=== rebuild dataset (incl. measured Bayes*; Ocean parse cache) ===")
    ds = load_dataset(cfg, rebuild=True)
    X, Y, wl, ids = ds["X"], ds["Y"], ds["wl"], ds["ids"]
    n_bayes = sum(1 for k in ds["kinds"] if k == "bayes")
    print(f"n_train={len(X)}  bayes_in_train={n_bayes}  wl={wl.min():.0f}-{wl.max():.0f}")

    measured = measured_bayes_ids(cfg.share_dir)
    # Sequential AL: next id = max measured + 1 (overwrite stale batch round_NNN if present).
    # Do NOT jump to max(round_*) — leftover batch folders (e.g. 022–077) are not the queue.
    max_meas = max(measured) if measured else 0
    round_id = max_meas + 1
    round_dir = out / f"round_{round_id:03d}"
    if round_dir.exists():
        print(f"overwrite stale round_{round_id:03d} after retrain on measured 1..{max_meas}")
    else:
        print(f"open round_{round_id:03d} (measured max={max_meas})")
    round_dir.mkdir(parents=True, exist_ok=True)

    print("=== fit hierarchical on ALL measured data ===")
    model = HierarchicalSpectralModel.fit(
        X,
        Y,
        wl,
        I_thr=0.15,
        height_thr=cfg.alive_height_thr,
        rel_thr=cfg.alive_rel_thr,
        steps=150,
        seed=cfg.random_seed,
        rbf_centers=24,
        rank=3,
    )
    n_alive = int(model.alive_mask.sum())
    print(
        f"alive train: {n_alive}/{len(X)}  "
        f"(peak gate h>={cfg.alive_height_thr}, rel>={cfg.alive_rel_thr}; soft I_thr={model.I_thr})"
    )

    print("=== candidates ===")
    pending = load_unmeasured_proposals(out, cfg.share_dir)
    # never block on the round we are (re)writing
    X_block = X
    if len(pending):
        print(f"note: {len(pending)} other unmeasured proposal(s) still on disk")

    n_pool = max(cfg.candidate_sobol, 1200)
    seed_c = cfg.random_seed + round_id + 17 * n_bayes
    n_prior = int(round(n_pool * float(cfg.cand_alive_prior_frac)))
    n_sobol = max(n_pool - n_prior, 200)
    X_alive = X[model.alive_mask] if int(model.alive_mask.sum()) >= 3 else X
    cand_parts = [
        sobol_candidates(n_sobol, X.shape[1], seed=seed_c),
        sobol_candidates_alive_prior(n_prior, X_alive, seed=seed_c + 91),
    ]
    cand = np.vstack(cand_parts)
    print(
        f"pool: sobol={n_sobol} + alive_prior={n_prior}  "
        f"(alive_prior from {len(X_alive)} alive rows)"
    )

    cand = filter_candidates(cand, X_block, cfg.min_input_dist)
    ag_min = float(np.quantile(X[:, 0], 0.05))
    ag_min = max(ag_min, 0.05)
    cand = cand[cand[:, 0] >= ag_min]
    print(f"after min_dist={cfg.min_input_dist}, Ag>={ag_min:.3f}: {len(cand)}")
    cand = filter_min_on_components(cand, min_frac=MIN_ON_FRAC_TOTAL)
    print(f"after min-on {MIN_ON_FRAC_TOTAL:.0%} of total flow: {len(cand)}")
    n_before_export = len(cand)
    cand = filter_export_consistent(cand, min_frac=MIN_ON_FRAC_TOTAL)
    print(
        f"after paste round-trip (no silent zeroing): {len(cand)}"
        + (f"  dropped {n_before_export - len(cand)}" if n_before_export != len(cand) else "")
    )
    if len(cand) == 0:
        print("no candidates — relax min_input_dist / ag_min / min_on / export consistency")
        return

    n_on = (cand > 1e-6).sum(axis=1)
    print(
        f"candidate n_on: mean={n_on.mean():.2f}  "
        + ", ".join(f"{k}/6={(n_on == k).sum()}" for k in range(2, 7))
    )

    w_lspr = make_weights(wl, "lspr_tail", (cfg.lspr_lo, cfg.lspr_hi), (cfg.tail_lo, cfg.tail_hi))
    unc_local = score_uncertainty_hierarchical(
        model, cand, w_lspr, alpha_gate=0.4, alpha_I=0.3, alpha_shape=1.0
    )

    probe = make_probe(
        X,
        n=cfg.evr_probe_n,
        seed=cfg.random_seed + 99,
        min_dist=cfg.min_input_dist,
        ag_min=ag_min,
    )
    print(f"global EVR probe size={len(probe)}  acq_mode={cfg.acq_mode}")

    if cfg.acq_mode == "local_unc":
        primary = unc_local
        evr_parts = {
            "evr_shape": np.zeros(len(cand)),
            "evr_gate": np.zeros(len(cand)),
            "evr_I": np.zeros(len(cand)),
            "p_alive": model.alive_weight(cand),
        }
        print("using LEGACY local unc_al as primary")
    else:
        primary, evr_parts = score_global_evr(
            model,
            cand,
            probe,
            w_lspr,
            alpha_gate=cfg.evr_alpha_gate,
            alpha_I=cfg.evr_alpha_I,
            alpha_shape=cfg.evr_alpha_shape,
            gamma_dead=cfg.evr_gamma_dead,
        )
        print(
            f"EVR primary: shape={cfg.evr_alpha_shape} gate={cfg.evr_alpha_gate} "
            f"I={cfg.evr_alpha_I} gamma_dead={cfg.evr_gamma_dead}"
        )

    nov = model.novelty_signal(cand, n_samples=8, seed=cfg.random_seed + round_id)
    div = input_diversity(cand, X_block)
    score_approx = score_hybrid(
        nov,
        primary,
        div,
        alpha=cfg.hybrid_alpha_novelty,
        beta=cfg.hybrid_beta_evr,
        gamma=cfg.hybrid_gamma_div,
    )
    j_approx = int(np.argmax(score_approx))

    lmc_meta: dict = {}
    score = score_approx
    primary_final = primary
    if (
        cfg.acq_mode == "global_evr"
        and cfg.evr_lmc_enabled
        and cfg.evr_lmc_topk > 0
    ):
        print(
            f"=== LMC fantasy rerank top-{cfg.evr_lmc_topk} "
            f"(steps={cfg.evr_lmc_steps}) ==="
        )
        lmc_score, lmc_meta = score_lmc_fantasy_rerank(
            model,
            X,
            Y,
            wl,
            cand,
            score_approx,
            probe,
            w_lspr,
            topk=cfg.evr_lmc_topk,
            steps=cfg.evr_lmc_steps,
            seed=cfg.random_seed,
            alpha_gate=cfg.evr_alpha_gate,
            alpha_I=cfg.evr_alpha_I,
            alpha_shape=cfg.evr_alpha_shape,
            height_thr=cfg.alive_height_thr,
            rel_thr=cfg.alive_rel_thr,
            I_thr=0.15,
        )
        # winner among fantasized; fallback to approx if all failed
        if np.isfinite(lmc_score).any():
            score = lmc_score
            primary_final = lmc_score
            j = int(np.nanargmax(lmc_score))
            print(
                f"LMC winner cand={j} EVR_lmc={lmc_score[j]:.4f}  "
                f"(approx winner was {j_approx})"
            )
        else:
            j = j_approx
            print("LMC fantasy failed — keep approx winner")
        # persist fantasy table
        if lmc_meta.get("rows"):
            pd.DataFrame(lmc_meta["rows"]).to_csv(
                round_dir / "evr_lmc_topk.csv", index=False
            )
    else:
        j = j_approx

    x = cand[j]
    S_mu, S_std, I_mu, I_std, w_alive = model.predict_spectrum(x[None, :])
    A_hat = S_mu[0] * max(float(I_mu[0]), 0.0)
    A_lo = np.maximum(A_hat - 1.96 * S_std[0] * max(float(I_mu[0]), 0.0), 0.0)
    A_hi = A_hat + 1.96 * S_std[0] * max(float(I_mu[0]), 0.0)

    total_free = 900.0
    flows = free_to_absolute_flows(x, total_free=total_free)

    row = {
        "round": round_id,
        "acq_mode": cfg.acq_mode,
        "score": float(score[j]) if np.isfinite(score[j]) else float(score_approx[j]),
        "score_approx": float(score_approx[j]),
        "approx_winner": int(j_approx),
        "lmc_rerank": bool(lmc_meta.get("rows")),
        "evr_primary": float(primary_final[j]) if np.isfinite(primary_final[j]) else float(primary[j]),
        "evr_shape": float(evr_parts["evr_shape"][j]),
        "evr_gate": float(evr_parts["evr_gate"][j]),
        "evr_I": float(evr_parts["evr_I"][j]),
        "unc_al_local": float(unc_local[j]),
        "novelty": float(nov[j]),
        "div_input": float(div[j]),
        "dist_input_nn": float(np.linalg.norm(X - x[None, :], axis=1).min()),
        "n_on": int((x > 1e-6).sum()),
        "I_pred": float(I_mu[0]),
        "I_std": float(I_std[0]),
        "alive_weight": float(w_alive[0]),
        "p_alive_evr": float(evr_parts["p_alive"][j]),
        **{f"x_{n}": float(x[k]) for k, n in enumerate(FREE)},
        **{f"flow_{k}": v for k, v in flows.items()},
    }
    # attach LMC row if this cand was fantasized
    for r in lmc_meta.get("rows", []):
        if int(r["cand_idx"]) == j:
            row["evr_lmc"] = float(r["evr_lmc"])
            row["evr_lmc_shape"] = float(r["evr_shape"])
            row["d_shape_alive"] = float(r["d_shape_alive"])
            row["d_shape_dead"] = float(r["d_shape_dead"])
            break
    pd.DataFrame([row]).to_csv(round_dir / "next_point.csv", index=False)
    (round_dir / "next_point.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    # top-5: prefer LMC-ranked if available
    rank_score = score if np.isfinite(score).any() else score_approx
    top5 = np.argsort(-np.where(np.isfinite(rank_score), rank_score, -1e99))[:5]
    rows5 = []
    for rank, jj in enumerate(top5):
        xx = cand[jj]
        ff = free_to_absolute_flows(xx, total_free=total_free)
        Iw, _ = model.predict_intensity(xx[None, :])
        ww = model.alive_weight(xx[None, :])
        rows5.append({
            "rank": rank,
            "score": float(rank_score[jj]) if np.isfinite(rank_score[jj]) else float("nan"),
            "score_approx": float(score_approx[jj]),
            "evr_primary": float(primary[jj]),
            "evr_shape": float(evr_parts["evr_shape"][jj]),
            "unc_al_local": float(unc_local[jj]),
            "n_on": int((xx > 1e-6).sum()),
            "I_pred": float(Iw[0]),
            "alive_weight": float(ww[0]),
            "dist_nn": float(np.linalg.norm(X - xx[None, :], axis=1).min()),
            **{f"x_{n}": float(xx[k]) for k, n in enumerate(FREE)},
            **{f"flow_{k}": v for k, v in ff.items() if k in FREE or k in ("ASC", "sum")},
        })
    pd.DataFrame(rows5).to_csv(round_dir / "top5.csv", index=False)

    # plot predicted spectrum
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(wl, A_hat, "C0-", lw=1.8, label="pred A")
    axes[0].fill_between(wl, A_lo, A_hi, color="C0", alpha=0.25, label="±95% (shape)")
    axes[0].set_xlim(325, 700)
    axes[0].set_xlabel("nm")
    axes[0].set_ylabel("A")
    axes[0].set_title(f"Round {round_id} next — predicted absorbance")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(wl, S_mu[0], "C0-", lw=1.8)
    axes[1].fill_between(wl, S_mu[0] - 1.96 * S_std[0], S_mu[0] + 1.96 * S_std[0], color="C0", alpha=0.25)
    axes[1].set_xlim(325, 700)
    axes[1].set_xlabel("nm")
    axes[1].set_ylabel("s")
    axes[1].set_title(f"shape  I^={I_mu[0]:.2f}  w_alive={w_alive[0]:.2f}")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(round_dir / "next_pred_spectrum.png", dpi=150)
    plt.close(fig)

    # chemixtry-style relative flows (integer), same order as screening paste
    from closed_loop.spectral_al.paste import PUMP_ORDER

    rel = relative_export(x, min_frac=MIN_ON_FRAC_TOTAL)
    if rel is None or not survives_relative_export(x):
        print("ERROR: chosen point failed paste round-trip — should have been filtered")
        return
    vel = [int(rel[k]) for k in PUMP_ORDER]
    paste = f"selected_velocities = [{', '.join(str(v) for v in vel)}]  # bayes {round_id}"
    (round_dir / "selected_velocities.txt").write_text(paste + "\n", encoding="utf-8")

    print("\n========== NEXT POINT (bayes %d) ==========" % round_id)
    print(paste)
    print("free-norm:", {n: round(float(x[k]), 4) for k, n in enumerate(FREE)})
    print(
        "acq=%s  n_on=%d  EVR=%.4f (approx_shape=%.4f)  local_unc=%.2f  approx_win=%s"
        % (
            cfg.acq_mode,
            row["n_on"],
            row["evr_primary"],
            row["evr_shape"],
            row["unc_al_local"],
            row.get("approx_winner"),
        )
    )
    if "evr_lmc" in row:
        print(
            "LMC fantasy: EVR_lmc=%.4f  d_shape alive/dead=%.4f / %.4f"
            % (row["evr_lmc"], row.get("d_shape_alive", float("nan")), row.get("d_shape_dead", float("nan")))
        )
    print(
        "I_pred=%.3f+/-%.3f  alive_w=%.2f  score=%.3f  dist_nn=%.3f"
        % (row["I_pred"], row["I_std"], row["alive_weight"], row["score"], row["dist_input_nn"])
    )
    print("saved ->", round_dir)
    print("DONE %.1fs" % (time.time() - t0))
    print("After measuring: add spectrum, rebuild dataset, re-run this script.")


if __name__ == "__main__":
    main()
