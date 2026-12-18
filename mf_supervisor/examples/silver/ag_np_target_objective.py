# -*- coding: utf-8 -*-
"""Silver Ag NP: TargetSpec by peak position (λ) and width (FWHM).

Runs without hardware — builds a synthetic peak and scores it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from closed_loop import ObjectiveConfig, SpectrumObjective, TargetSpec
from closed_loop.spectrum import peak_features


def make_silver_objective() -> SpectrumObjective:
    """Same TargetSpec as the live Ag NP Bayes campaign."""
    return SpectrumObjective(
        ObjectiveConfig(
            mode="target",
            target=TargetSpec(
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
            ),
            window_nm=(340.0, 750.0),
            match_success=0.95,
        )
    )


def synthetic_peak(lmax: float = 411.0, height: float = 1.2, fwhm: float = 70.0):
    wl = np.linspace(340.0, 750.0, 821)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    y = height * np.exp(-0.5 * ((wl - lmax) / sigma) ** 2)
    return wl, y


def main() -> None:
    obj = make_silver_objective()
    wl, y = synthetic_peak()
    feats = peak_features(wl, y, window=(340.0, 750.0))
    from closed_loop.objective import compute_match_score

    score, terms, gates_ok, reason = compute_match_score(
        lambda_max=float(feats["lambda_max"]),
        intensity_peak=float(feats["intensity_max"]),
        intensity_at_lambda=float(feats["intensity_max"]),
        fwhm=float(feats["fwhm"]),
        target=obj.config.target,
    )
    print("peak metrics:", {k: feats[k] for k in ("lambda_max", "intensity_max", "fwhm", "valid")})
    print("match_score:", round(float(score), 4), "gates_ok=", gates_ok, "terms=", terms)
    if reason:
        print("reason:", reason)
    print("target: λ=411±2, FWHM=70±10 (max 80), I=1.2 (min 0.9)")


if __name__ == "__main__":
    main()
