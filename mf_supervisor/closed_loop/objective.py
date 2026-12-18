# -*- coding: utf-8 -*-
"""Objective: spectrum → features → scalar y for the optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .spectrum import intensity_at_wavelength, load_spectrum_mean, peak_features


KNOWN_METRICS = ("lambda_max", "intensity_max", "fwhm", "intensity_at_lambda", "match_score")


@dataclass
class SpectrumFeatures:
    """Full feature bag from one sample spectrum."""

    path: str
    wavelengths: Any
    mean_spectrum: Any
    metrics: dict[str, float]
    y: float
    primary: str
    valid: bool
    reason: str = ""
    gates_ok: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "metrics": dict(self.metrics),
            "y": self.y,
            "primary": self.primary,
            "valid": self.valid,
            "gates_ok": self.gates_ok,
            "reason": self.reason,
        }


@dataclass
class TargetSpec:
    """
    Desired spectrum shape / thresholds.

    Soft terms (enter match_score ∈ [0,1], maximized by BO):
      - lambda_nm ± lambda_tol_nm  (peak position)
      - intensity target ± intensity_tol (at λ or at peak)
      - fwhm target ± fwhm_tol

    Hard gates (if failed → valid=False or gates_ok=False):
      - intensity_min
      - fwhm_max
    """

    lambda_nm: float | None = None
    lambda_tol_nm: float = 15.0
    # intensity
    intensity: float | None = None  # soft target value
    intensity_tol: float | None = None  # default 0.15*|I| or 0.05
    intensity_at: str = "peak"  # "peak" | "lambda"
    intensity_min: float | None = None  # hard lower bound
    # fwhm
    fwhm: float | None = None  # soft target
    fwhm_tol: float | None = None
    fwhm_max: float | None = None  # hard upper bound
    # weights for soft terms (renormalized over active terms)
    w_lambda: float = 1.0
    w_intensity: float = 1.0
    w_fwhm: float = 1.0
    # if True, hard-gate failures make the point invalid for BO
    hard_fail_invalid: bool = False


@dataclass
class ObjectiveConfig:
    """
    mode:
      - ``maximize`` — y = primary metric (legacy)
      - ``target``   — y = match_score toward TargetSpec (always maximize score)

    maximize flag: for ``maximize`` mode only. In ``target`` mode score is always maximized.
    """

    mode: str = "maximize"  # maximize | target
    metrics: Sequence[str] = ("lambda_max", "intensity_max", "fwhm")
    primary: str = "intensity_max"
    maximize: bool = True
    window_nm: tuple[float, float] | None = (380.0, 700.0)
    min_intensity: float | None = None  # legacy hard gate on peak
    require_finite_fwhm: bool = False
    target: TargetSpec | None = None
    # stop helper: treat score >= this as "found" (also set StopCriteria.target_y)
    match_success: float = 0.85

    def __post_init__(self):
        mode = str(self.mode).strip().lower()
        if mode not in ("maximize", "target"):
            raise ValueError("mode must be 'maximize' or 'target'")
        self.mode = mode
        mets = list(self.metrics)
        if mode == "target":
            if self.target is None:
                raise ValueError("mode='target' requires ObjectiveConfig.target=TargetSpec(...)")
            for m in ("match_score", "lambda_max", "intensity_max", "fwhm", "intensity_at_lambda"):
                if m not in mets:
                    mets.append(m)
            self.primary = "match_score"
            self.maximize = True
        mets_t = tuple(str(m) for m in mets)
        bad = [m for m in mets_t if m not in KNOWN_METRICS]
        if bad:
            raise ValueError(f"unknown metrics {bad}; known={KNOWN_METRICS}")
        if self.primary not in mets_t:
            raise ValueError(f"primary {self.primary!r} must be in metrics {mets_t}")
        self.metrics = mets_t


def _soft_match(value: float, target: float, tol: float) -> float:
    """Gaussian soft match in [0,1]."""
    if not np.isfinite(value) or not np.isfinite(target):
        return 0.0
    tol = max(float(tol), 1e-12)
    z = (float(value) - float(target)) / tol
    return float(np.exp(-0.5 * z * z))


def _soft_threshold_ge(value: float, minimum: float, softness: float | None = None) -> float:
    """1 if value>=minimum, smooth ramp below."""
    if not np.isfinite(value):
        return 0.0
    soft = float(softness) if softness is not None else max(0.05 * abs(minimum), 1e-6)
    if value >= minimum:
        return 1.0
    return _soft_match(value, minimum, soft)


def _soft_threshold_le(value: float, maximum: float, softness: float | None = None) -> float:
    if not np.isfinite(value):
        return 0.0
    soft = float(softness) if softness is not None else max(0.05 * abs(maximum), 1e-6)
    if value <= maximum:
        return 1.0
    return _soft_match(value, maximum, soft)


def compute_match_score(
    *,
    lambda_max: float,
    intensity_peak: float,
    intensity_at_lambda: float,
    fwhm: float,
    target: TargetSpec,
) -> tuple[float, dict[str, float], bool, str]:
    """
    Returns (score, term_dict, gates_ok, reason).
    score = weighted mean of active soft terms in [0,1].
    """
    terms: dict[str, float] = {}
    weights: dict[str, float] = {}
    gates_ok = True
    reasons: list[str] = []

    I_use = intensity_peak if target.intensity_at == "peak" else intensity_at_lambda

    if target.intensity_min is not None:
        if not (np.isfinite(I_use) and I_use >= float(target.intensity_min)):
            gates_ok = False
            reasons.append(f"I={I_use} < intensity_min={target.intensity_min}")
        terms["gate_Imin"] = _soft_threshold_ge(I_use, float(target.intensity_min))
        weights["gate_Imin"] = float(target.w_intensity)

    if target.fwhm_max is not None:
        if not (np.isfinite(fwhm) and fwhm <= float(target.fwhm_max)):
            gates_ok = False
            reasons.append(f"fwhm={fwhm} > fwhm_max={target.fwhm_max}")
        terms["gate_fwhm"] = _soft_threshold_le(fwhm, float(target.fwhm_max))
        weights["gate_fwhm"] = float(target.w_fwhm)

    if target.lambda_nm is not None:
        tol = float(target.lambda_tol_nm)
        terms["lambda"] = _soft_match(lambda_max, float(target.lambda_nm), tol)
        weights["lambda"] = float(target.w_lambda)

    if target.intensity is not None:
        tol = target.intensity_tol
        if tol is None:
            tol = max(0.15 * abs(float(target.intensity)), 0.05)
        terms["intensity"] = _soft_match(I_use, float(target.intensity), float(tol))
        weights["intensity"] = float(target.w_intensity)

    if target.fwhm is not None:
        tol = target.fwhm_tol
        if tol is None:
            tol = max(0.15 * abs(float(target.fwhm)), 1.0)
        terms["fwhm"] = _soft_match(fwhm, float(target.fwhm), float(tol))
        weights["fwhm"] = float(target.w_fwhm)

    if not weights:
        # only gates maybe — use product of gate soft terms or 0
        if terms:
            score = float(np.mean(list(terms.values())))
        else:
            score = 0.0
            reasons.append("empty TargetSpec")
    else:
        num = sum(weights[k] * terms[k] for k in weights)
        den = sum(weights.values()) or 1.0
        score = float(num / den)

    return score, terms, gates_ok, "; ".join(reasons)


class SpectrumObjective:
    """Universal spectrum → y. Supports maximize-primary and target-match modes."""

    def __init__(self, config: ObjectiveConfig | None = None):
        self.config = config or ObjectiveConfig()

    def evaluate(self, sample_path: str | Path) -> SpectrumFeatures:
        cfg = self.config
        path = Path(sample_path)
        try:
            wl, mean = load_spectrum_mean(path)
        except Exception as e:
            return SpectrumFeatures(
                path=str(path),
                wavelengths=None,
                mean_spectrum=None,
                metrics={m: float("nan") for m in cfg.metrics},
                y=float("nan"),
                primary=cfg.primary,
                valid=False,
                reason=f"parse_error: {e}",
            )

        feats = peak_features(wl, mean, window=cfg.window_nm)
        metrics: dict[str, float] = {
            m: float(feats.get(m, float("nan")))
            for m in ("lambda_max", "intensity_max", "fwhm")
            if m in cfg.metrics or True
        }
        # always keep core peak metrics available
        metrics["lambda_max"] = float(feats.get("lambda_max", float("nan")))
        metrics["intensity_max"] = float(feats.get("intensity_max", float("nan")))
        metrics["fwhm"] = float(feats.get("fwhm", float("nan")))

        lam_ref = None
        if cfg.target is not None and cfg.target.lambda_nm is not None:
            lam_ref = float(cfg.target.lambda_nm)
        elif np.isfinite(metrics["lambda_max"]):
            lam_ref = float(metrics["lambda_max"])
        if lam_ref is not None:
            metrics["intensity_at_lambda"] = intensity_at_wavelength(wl, mean, lam_ref)
        else:
            metrics["intensity_at_lambda"] = float("nan")

        valid = bool(feats.get("valid", False))
        reason = ""
        gates_ok = True

        if cfg.min_intensity is not None:
            imax = metrics["intensity_max"]
            if not (imax == imax) or imax < float(cfg.min_intensity):
                valid = False
                reason = f"intensity_max {imax} < min_intensity {cfg.min_intensity}"

        if cfg.require_finite_fwhm and not np.isfinite(metrics["fwhm"]):
            valid = False
            reason = reason or "fwhm is not finite"

        if cfg.mode == "target":
            assert cfg.target is not None
            score, terms, gates_ok, gate_reason = compute_match_score(
                lambda_max=metrics["lambda_max"],
                intensity_peak=metrics["intensity_max"],
                intensity_at_lambda=metrics["intensity_at_lambda"],
                fwhm=metrics["fwhm"],
                target=cfg.target,
            )
            metrics["match_score"] = float(score)
            for k, v in terms.items():
                metrics[f"term_{k}"] = float(v)
            y = float(score)
            if cfg.target.hard_fail_invalid and not gates_ok:
                valid = False
                reason = reason or gate_reason
            primary = "match_score"
        else:
            y = float(metrics[cfg.primary])
            primary = cfg.primary
            if y != y:
                valid = False
                reason = reason or f"primary {cfg.primary} is NaN"

        # only keep configured metric keys + extras we added for debugging
        out_metrics = {m: float(metrics[m]) for m in cfg.metrics if m in metrics}
        for k, v in metrics.items():
            if k.startswith("term_") or k in out_metrics:
                out_metrics[k] = float(v)

        return SpectrumFeatures(
            path=str(path),
            wavelengths=wl,
            mean_spectrum=mean,
            metrics=out_metrics,
            y=y,
            primary=primary,
            valid=valid,
            reason=reason,
            gates_ok=gates_ok,
        )
