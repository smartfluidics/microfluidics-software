# -*- coding: utf-8 -*-
"""
Simple shape diagnosis vs the classic bright LSPR family (~400 nm spike).

Verdict:
  WEAK  — too dim / no real peak (not a "new shape", just empty-ish)
  SAME  — same family as Bayes16/29/32-like references
  NEW   — qualitatively different form

Usage:
  python -u campaigns/spectral_al/shape_diagnosis.py
  python -u campaigns/spectral_al/shape_diagnosis.py Bayes47 Bayes90
  python -u campaigns/spectral_al/shape_diagnosis.py --all-bayes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from closed_loop.spectral_al.config import SpectralALConfig  # noqa: E402
from closed_loop.spectral_al.data import load_dataset  # noqa: E402
from closed_loop.spectral_al.models import rbf_design, spectra_to_coeffs  # noqa: E402
from closed_loop.spectral_al.shape_intensity import (  # noqa: E402
    intensity_from_spectra,
    peak_over_linear_baseline,
    shape_from_spectra,
)

# classic bright LSPR clan (hand-picked known "same animal")
REF_IDS = ("Bayes16", "Bayes29", "Bayes32", "Bayes45", "Bayes53", "Bayes61")

# thresholds (keep dumb & explicit)
A400_WEAK = 0.25
HEIGHT_WEAK = 0.08
LMAX_LO, LMAX_HI = 385.0, 420.0  # classic window
COS_SAME = 0.97  # vs best ref shape → SAME if above
COS_NEW = 0.95  # below → strong NEW signal (with other cues)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def diagnose_one(
    *,
    kid: str,
    y: np.ndarray,
    wl: np.ndarray,
    U_ref: np.ndarray,
    S_ref: np.ndarray,
    Phi: np.ndarray,
    i400: int,
) -> dict:
    y = np.where(np.isfinite(y), y, 0.0)
    amax = float(np.nanmax(y))
    a400 = float(y[i400])
    pk = peak_over_linear_baseline(y, wl)
    height = float(pk["height"])
    lmax = float(pk["lmax"])

    C = spectra_to_coeffs(y[None, :], Phi, ridge=1e-4)[0]
    u = _unit(C)
    s = _unit(shape_from_spectra(y[None, :])[0])

    cos_u = float(np.max(U_ref @ u))
    cos_s = float(np.max(S_ref @ s))
    cos_best = max(cos_u, cos_s)

    in_classic_lmax = LMAX_LO <= lmax <= LMAX_HI
    weak = (a400 < A400_WEAK) or (height < HEIGHT_WEAK) or (amax < A400_WEAK)

    reasons = []
    if weak:
        verdict = "WEAK"
        reasons.append(f"dim/no peak (A400={a400:.2f}, h={height:.2f})")
    else:
        # scoring: start SAME, flip to NEW on clear cues
        new_votes = 0
        if cos_best < COS_NEW:
            new_votes += 2
            reasons.append(f"far from refs cos={cos_best:.3f}<{COS_NEW}")
        elif cos_best < COS_SAME:
            new_votes += 1
            reasons.append(f"borderline cos={cos_best:.3f}")
        else:
            reasons.append(f"close to refs cos={cos_best:.3f}")

        if not in_classic_lmax:
            new_votes += 2
            reasons.append(f"lmax={lmax:.0f} outside {LMAX_LO:.0f}-{LMAX_HI:.0f}")
        else:
            reasons.append(f"lmax={lmax:.0f} in classic window")

        # broad / tailed: shape mass above 500 nm
        m_tail = wl >= 500.0
        tail_frac = float(np.clip(y[m_tail], 0, None).sum() / max(np.clip(y, 0, None).sum(), 1e-12))
        if tail_frac > 0.35 and a400 > 0.4:
            new_votes += 1
            reasons.append(f"heavy tail frac={tail_frac:.2f}")

        if new_votes >= 2:
            verdict = "NEW"
        elif new_votes == 1 and cos_best < COS_SAME:
            verdict = "NEW?"  # soft
        else:
            verdict = "SAME"

    return {
        "id": kid,
        "verdict": verdict,
        "A400": a400,
        "Amax": amax,
        "height": height,
        "lmax": lmax,
        "cos_to_ref": cos_best,
        "cos_u": cos_u,
        "cos_s": cos_s,
        "reason": "; ".join(reasons),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="Bayes ids to diagnose (default: demo set)")
    ap.add_argument("--all-bayes", action="store_true")
    ap.add_argument("--csv", type=str, default="", help="optional output csv path")
    args = ap.parse_args()

    cfg = SpectralALConfig()
    ds = load_dataset(cfg, rebuild=False)
    Y = np.asarray(ds["Y"], float)
    wl = np.asarray(ds["wl"], float)
    ids = list(ds["ids"])
    kinds = list(ds["kinds"])
    by_id = {str(i): k for k, i in enumerate(ids)}

    m = (wl >= 300.0) & (wl <= 800.0)
    wl_w = wl[m]
    Yw = np.where(np.isfinite(Y[:, m]), Y[:, m], 0.0)
    i400 = int(np.argmin(np.abs(wl_w - 400.0)))
    Phi = rbf_design(wl_w, n_centers=24, width_factor=1.0, normalize=True)

    # build reference bank
    ref_idx = []
    for rid in REF_IDS:
        if rid in by_id:
            ref_idx.append(by_id[rid])
    if len(ref_idx) < 3:
        # fallback: brightest alive-ish by A400
        a400_all = Yw[:, i400]
        ref_idx = list(np.argsort(-a400_all)[:6])
    ref_idx = np.asarray(ref_idx, int)

    C_ref = spectra_to_coeffs(Yw[ref_idx], Phi, ridge=1e-4)
    U_ref = np.vstack([_unit(c) for c in C_ref])
    S_ref = np.vstack([_unit(s) for s in shape_from_spectra(Yw[ref_idx])])

    if args.all_bayes:
        targets = [i for i, k in zip(ids, kinds) if k == "bayes"]
    elif args.ids:
        targets = args.ids
    else:
        targets = [
            "Bayes16", "Bayes32", "Bayes45",  # should SAME
            "Bayes47", "Bayes69", "Bayes79", "Bayes81",  # often NEW-ish
            "Bayes1", "Bayes33",  # WEAK
        ]

    rows = []
    print("refs:", ", ".join(ids[i] for i in ref_idx))
    print(f"{'id':12s} {'verdict':6s}  A400   lmax   cos    reason")
    print("-" * 100)
    for kid in targets:
        if kid not in by_id:
            print(f"{kid:12s} MISSING")
            continue
        j = by_id[kid]
        row = diagnose_one(
            kid=kid,
            y=Yw[j],
            wl=wl_w,
            U_ref=U_ref,
            S_ref=S_ref,
            Phi=Phi,
            i400=i400,
        )
        rows.append(row)
        print(
            f"{row['id']:12s} {row['verdict']:6s}  {row['A400']:.2f}  {row['lmax']:5.0f}  "
            f"{row['cos_to_ref']:.3f}  {row['reason']}"
        )

    out = cfg.out_dir / "al_rounds" / "rbf_amp_shape" / "shape_diagnosis.csv"
    if args.csv:
        out = Path(args.csv)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)

    # one-line rule reminder
    print(
        "\nRULE: WEAK if A400<0.25 or h<0.08; "
        "NEW if (>=2 cues): cos<0.95, lmax outside 385-420, heavy tail; "
        "else SAME."
    )


if __name__ == "__main__":
    main()
