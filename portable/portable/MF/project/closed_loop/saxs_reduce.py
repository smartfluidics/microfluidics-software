# -*- coding: utf-8 -*-
"""
2D SAXS frame → 1D I(q) reduction (lab / Hub preview).

Aligned with the modular correction sequence of Pauw et al.
(J. Appl. Cryst. 2017, PMC5713144) and pyFAI azimuthal average:

  MK  mask invalid / beamstop / gaps
  DC  optional dark
  BG  buffer: 1D point-match subtract on I(q) (autosaxs subtract),
      or legacy 2D pixel subtract when geometry.background_mode = "2d"
  SP  solid-angle Ω ∝ cos³(2θ) for untilted flat detector
  PO  optional polarization
  AV  azimuthal average:
        I_bin = Σ signal / Σ (Ω·P)
        σ     = √(Σ signal) / Σ (Ω·P)   (Poisson, photon-counting)

Beam center is NEVER the intensity centroid of the sample image
(beam is behind the stop — centroid follows the halo). Use:
  - geometry.beam_center from config, or
  - auto beamstop dark-disk fit, or
  - geometric detector center (last resort).

q = 4π/λ · sin(θ),  2θ = arctan(r_mm / SDD),  default unit nm⁻¹ (bio-SAXS).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_saxs_image(path: str | Path) -> np.ndarray:
    from PIL import Image

    arr = np.asarray(Image.open(Path(path)), dtype=float)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def find_background_path(sample_path: str | Path) -> Path | None:
    """Sibling empty/buffer TIFF next to the sample shot."""
    p = Path(sample_path)
    stem, suf = p.stem, p.suffix
    candidates = [
        p.with_name(f"{stem}_background{suf}"),
        p.with_name(f"{stem}_bg{suf}"),
        p.with_name(f"{stem}_empty{suf}"),
        p.with_name(f"{stem}_buffer{suf}"),
    ]
    # exp_001.tif → exp_001_background.tif already covered; also bare background
    if "_background" not in stem.lower():
        candidates.append(p.with_name(stem.replace("exp_", "exp_") + f"_background{suf}"))
    for c in candidates:
        if c.is_file():
            return c
    return None


# ---------------------------------------------------------------------------
# Beam center (NOT sample centroid)
# ---------------------------------------------------------------------------

def geometric_center(shape: tuple[int, ...]) -> tuple[float, float]:
    return 0.5 * (shape[1] - 1), 0.5 * (shape[0] - 1)


def estimate_beamstop_center(
    img: np.ndarray,
    *,
    search_radius_frac: float = 0.25,
    dark_percentile: float = 15.0,
) -> tuple[float, float] | None:
    """
    Approximate PONI / beam center as the center of the darkest disk
    near the detector middle (beamstop shadow). Returns None if unclear.
    """
    img = np.asarray(img, dtype=float)
    h, w = img.shape
    gcx, gcy = geometric_center(img.shape)
    yy, xx = np.indices(img.shape, dtype=float)
    rr = np.hypot(xx - gcx, yy - gcy)
    r_search = search_radius_frac * min(h, w)
    roi = np.isfinite(img) & (rr <= r_search)
    if not np.any(roi):
        return None
    vals = img[roi]
    # treat gaps (<0) as already dark; for stop use low positive counts
    work = np.where(img < 0, np.nan, img)
    thr = float(np.nanpercentile(work[roi], dark_percentile))
    dark = roi & np.isfinite(work) & (work <= thr)
    if int(np.count_nonzero(dark)) < 20:
        return None
    # intensity-inverse weights → center of dark patch
    wts = np.clip(thr - work, 0, None)
    wts = np.where(dark, wts + 1.0, 0.0)
    s = float(np.sum(wts))
    if s <= 0:
        return None
    cx = float(np.sum(wts * xx) / s)
    cy = float(np.sum(wts * yy) / s)
    return cx, cy


def resolve_beam_center(
    img: np.ndarray,
    geom: dict[str, Any],
) -> tuple[tuple[float, float], str]:
    bc = geom.get("beam_center")
    if bc is not None and len(bc) >= 2 and bc[0] is not None and bc[1] is not None:
        return (float(bc[0]), float(bc[1])), "config"
    auto = estimate_beamstop_center(img)
    if auto is not None:
        return auto, "beamstop"
    return geometric_center(img.shape), "geometric"


# ---------------------------------------------------------------------------
# Mask / geometry helpers
# ---------------------------------------------------------------------------

def build_mask(
    img: np.ndarray,
    *,
    center: tuple[float, float],
    beamstop_radius_pix: float = 0.0,
    dummy_max: float = -0.5,
) -> np.ndarray:
    """Valid = True. Masks NaN, Pilatus gaps (≤ dummy_max), beamstop disk."""
    mask = np.isfinite(img) & (img > float(dummy_max))
    if beamstop_radius_pix and beamstop_radius_pix > 0:
        yy, xx = np.indices(img.shape, dtype=float)
        rr = np.hypot(xx - center[0], yy - center[1])
        mask &= rr >= float(beamstop_radius_pix)
    return mask


def pixel_geometry(
    shape: tuple[int, int],
    center: tuple[float, float],
    *,
    pixel_size_mm: float,
    sample_detector_mm: float,
) -> dict[str, np.ndarray]:
    """Per-pixel radius [mm], 2θ [rad], solid angle weight ∝ cos³(2θ)."""
    yy, xx = np.indices(shape, dtype=float)
    r_pix = np.hypot(xx - center[0], yy - center[1])
    r_mm = r_pix * float(pixel_size_mm)
    sdd = float(sample_detector_mm)
    # scattering angle 2θ from sample to pixel
    two_theta = np.arctan(r_mm / sdd)
    cos_t = np.cos(two_theta)
    # solid angle of a flat pixel relative to on-axis pixel:
    # Ω / Ω0 = cos³(2θ)  (Pauw / common SAXS approx for untilted detector)
    omega = np.clip(cos_t, 1e-6, None) ** 3
    return {
        "r_pix": r_pix,
        "r_mm": r_mm,
        "two_theta": two_theta,
        "omega": omega,
    }


def polarization_factor(
    two_theta: np.ndarray,
    phi: np.ndarray,
    *,
    factor: float | None,
) -> np.ndarray:
    """
    Synchrotron polarization correction.
    factor: +1 horizontal, -1 vertical, 0 unpolarized/random, None → ones.
    P = 0.5*(1+cos²2θ) - 0.5*factor*cos(2φ)*sin²2θ
    """
    if factor is None:
        return np.ones_like(two_theta, dtype=float)
    f = float(factor)
    c2 = np.cos(two_theta) ** 2
    s2 = np.sin(two_theta) ** 2
    return np.clip(0.5 * (1.0 + c2) - 0.5 * f * np.cos(2.0 * phi) * s2, 1e-6, None)


def radius_to_q(
    r_mm: np.ndarray,
    *,
    sample_detector_mm: float,
    wavelength_A: float,
    unit: str = "nm^-1",
) -> np.ndarray:
    """q from radius in mm. unit: 'nm^-1' (default, bio-SAXS) or 'A^-1'."""
    two_theta = np.arctan(np.asarray(r_mm, dtype=float) / float(sample_detector_mm))
    theta = 0.5 * two_theta
    # λ in Å → q in Å⁻¹; convert if needed
    q_A = (4.0 * np.pi / float(wavelength_A)) * np.sin(theta)
    u = str(unit).lower().replace("å", "a").replace("−", "-")
    if u in ("nm^-1", "nm-1", "1/nm"):
        return q_A * 10.0  # 1 Å⁻¹ = 10 nm⁻¹
    return q_A


# ---------------------------------------------------------------------------
# Core integration (pyFAI-style weighted average)
# ---------------------------------------------------------------------------

def azimuthal_average(
    signal: np.ndarray,
    *,
    r_pix: np.ndarray,
    norm: np.ndarray,
    mask: np.ndarray,
    n_bins: int | None = None,
    r_min_pix: float = 0.0,
    r_max_pix: float | None = None,
    min_pixels: int = 8,
) -> dict[str, Any]:
    """
    I_bin = Σ signal / Σ norm
    σ_bin = √(Σ max(signal,0)) / Σ norm   (Poisson on counts)
    """
    signal = np.asarray(signal, dtype=float)
    norm = np.asarray(norm, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(signal) & np.isfinite(norm) & (norm > 0)

    if r_max_pix is None:
        # full corners — outer bins simply have fewer pixels
        r_max_pix = float(np.nanmax(r_pix[mask])) if np.any(mask) else float(np.nanmax(r_pix))
    r_min_pix = max(0.0, float(r_min_pix))
    r_max_pix = float(r_max_pix)
    if r_max_pix <= r_min_pix + 1:
        r_max_pix = r_min_pix + 16.0

    if n_bins is None:
        # ~1 bin per pixel radius → sharp Bragg peaks not bin-smeared
        n_bins = max(100, min(1200, int(2 * (r_max_pix - r_min_pix))))
    n_bins = int(max(32, n_bins))

    edges = np.linspace(r_min_pix, r_max_pix, n_bins + 1)
    r_mid = 0.5 * (edges[:-1] + edges[1:])

    sel = mask & (r_pix >= r_min_pix) & (r_pix <= r_max_pix)
    idx = np.digitize(r_pix[sel], edges) - 1
    ok = (idx >= 0) & (idx < n_bins)
    bins = idx[ok]
    sig = signal[sel][ok]
    nrm = norm[sel][ok]

    sum_s = np.bincount(bins, weights=sig, minlength=n_bins).astype(float)
    sum_n = np.bincount(bins, weights=nrm, minlength=n_bins).astype(float)
    sum_s2 = np.bincount(bins, weights=np.clip(sig, 0, None), minlength=n_bins).astype(float)
    counts = np.bincount(bins, minlength=n_bins)

    I = np.full(n_bins, np.nan, dtype=float)
    dI = np.full(n_bins, np.nan, dtype=float)
    good = (counts >= int(min_pixels)) & (sum_n > 0)
    I[good] = sum_s[good] / sum_n[good]
    dI[good] = np.sqrt(np.maximum(sum_s2[good], 0.0)) / sum_n[good]

    return {
        "r_pix": r_mid,
        "I": I,
        "dI": dI,
        "n": counts,
        "r_min": r_min_pix,
        "r_max": r_max_pix,
        "n_bins": n_bins,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _fit_curve_form(x: np.ndarray, y: np.ndarray, form: str):
    """Fit I(q) in a window. Forms match autosaxs subtract: linear, Porod, Porod-plus-linear."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 4:
        return None
    form_l = str(form).lower().replace("_", "-").replace("+", "-")
    if form_l in ("porod",):
        basis = x ** -4
        denom = float(np.dot(basis, basis))
        if denom <= 0:
            return None
        a = float(np.dot(basis, y) / denom)

        def pred(xx):
            xx = np.asarray(xx, dtype=float)
            return a * np.power(np.clip(xx, 1e-12, None), -4)

        return pred
    if form_l in ("porod-plus-linear", "porod-linear"):
        A = np.vstack([np.power(x, -4), np.ones_like(x), x]).T
    else:
        A = np.vstack([np.ones_like(x), x]).T
    try:
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    except Exception:
        return None

    def pred(xx):
        xx = np.asarray(xx, dtype=float)
        if coef.size == 3:
            return coef[0] * np.power(np.clip(xx, 1e-12, None), -4) + coef[1] + coef[2] * xx
        return coef[0] + coef[1] * xx

    return pred


def subtract_point_match(
    x: np.ndarray,
    sample: np.ndarray,
    buffer: np.ndarray,
    *,
    q_min: float | None = None,
    q_max: float | None = None,
    sample_form: str = "Porod-plus-linear",
    buffer_form: str = "linear",
    point_match_factor: float = 0.995,
) -> dict[str, Any]:
    """
    autosaxs subtract, method point_match.

    scale satisfies factor * I_sample_fit(q_max) = scale * I_buffer_fit(q_max)
    on the high-q tail. q window defaults to the upper 30% of the curve.
    """
    x = np.asarray(x, dtype=float)
    sample = np.asarray(sample, dtype=float)
    buffer = np.asarray(buffer, dtype=float)
    finite = np.isfinite(x) & np.isfinite(sample) & np.isfinite(buffer)
    if int(np.count_nonzero(finite)) < 8:
        return {"I": sample, "scale": 1.0, "q_min": None, "q_max": None, "ok": False}
    if q_max is not None:
        q_max = float(q_max)
    else:
        q_max = float(np.nanmax(x[finite]))
    if q_min is not None:
        q_min = float(q_min)
    else:
        q_min = float(np.nanquantile(x[finite], 0.70))
    if q_min >= q_max:
        q_min = float(np.nanquantile(x[finite], 0.50))
    window = finite & (x >= q_min) & (x <= q_max) & (sample > 0) & (buffer > 0)
    scale = 1.0
    ok = False
    if int(np.count_nonzero(window)) >= 4:
        fs = _fit_curve_form(x[window], sample[window], sample_form)
        fb = _fit_curve_form(x[window], buffer[window], buffer_form)
        if fs is not None and fb is not None:
            num = float(point_match_factor) * float(np.asarray(fs(q_max)).reshape(-1)[0])
            den = float(np.asarray(fb(q_max)).reshape(-1)[0])
            if np.isfinite(num) and np.isfinite(den) and den > 0 and num > 0:
                scale = num / den
                ok = True
        if not ok:
            ratio = sample[window] / np.clip(buffer[window], 1e-12, None)
            med = float(np.median(ratio))
            if np.isfinite(med) and med > 0:
                scale = med
                ok = True
    subtracted = sample - float(scale) * buffer
    return {
        "I": subtracted,
        "scale": float(scale),
        "q_min": float(q_min),
        "q_max": float(q_max),
        "ok": ok,
    }


def reduce_saxs_frame(
    path: str | Path,
    *,
    geometry: dict[str, Any] | None = None,
    n_bins: int | None = None,
    max_points: int = 300,
    background_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Reduce one TIFF to a Hub/analysis 1D curve.

    geometry keys:
      beam_center [x,y], beamstop_radius_pix,
      pixel_size_mm (0.172), sample_detector_mm, wavelength_A,
      q_unit ('nm^-1'|'A^-1'), polarization_factor (-1..+1|null),
      subtract_background (bool), background_mode ('1d'|'2d'|'off'),
      exposure_s, dark_path
    """
    geom = dict(geometry or {})
    path = Path(path)
    img = load_saxs_image(path)

    dark_path = geom.get("dark_path")
    if dark_path:
        try:
            img = img - load_saxs_image(dark_path)
        except Exception:
            pass

    do_bg = bool(geom.get("subtract_background", True))
    mode = str(geom.get("background_mode") or ("1d" if do_bg else "off")).lower()
    if not do_bg:
        mode = "off"
    bg_path = Path(background_path) if background_path else None
    if mode in ("1d", "2d") and bg_path is None:
        bg_path = find_background_path(path)
    bg_img = None
    bg_used = None
    if mode in ("1d", "2d") and bg_path is not None and bg_path.is_file():
        try:
            loaded_bg = load_saxs_image(bg_path)
            if loaded_bg.shape == img.shape:
                bg_img = loaded_bg
                bg_used = str(bg_path)
        except Exception:
            bg_img = None
            bg_used = None
    # Legacy pixel subtract. Default is 1D point-match after integration.
    if mode == "2d" and bg_img is not None:
        img = img - bg_img

    center, center_src = resolve_beam_center(img, geom)
    stop_r = float(geom.get("beamstop_radius_pix") or 0.0)
    mask = build_mask(img, center=center, beamstop_radius_pix=stop_r)

    pix_mm = float(geom.get("pixel_size_mm") or 0.172)
    sdd = geom.get("sample_detector_mm")
    lam = geom.get("wavelength_A")
    use_q = sdd is not None and lam is not None and float(sdd) > 0 and float(lam) > 0

    if use_q:
        geo = pixel_geometry(img.shape, center, pixel_size_mm=pix_mm, sample_detector_mm=float(sdd))
        yy, xx = np.indices(img.shape, dtype=float)
        phi = np.arctan2(yy - center[1], xx - center[0])
        pol = polarization_factor(
            geo["two_theta"], phi, factor=geom.get("polarization_factor")
        )
        # signal = counts (already dark/bg subtracted); norm = Ω · P
        # exposure scaling optional
        exposure = float(geom.get("exposure_s") or 1.0)
        signal = img / max(exposure, 1e-9)
        norm = geo["omega"] * pol
        r_for_bins = geo["r_pix"]
    else:
        # no SDD/λ: still average by radius, unit-norm (preview only)
        yy, xx = np.indices(img.shape, dtype=float)
        r_for_bins = np.hypot(xx - center[0], yy - center[1])
        signal = img
        norm = np.ones_like(img, dtype=float)
        geo = {"r_pix": r_for_bins, "r_mm": r_for_bins * pix_mm}

    r_min = max(float(geom.get("r_min_pix") or 0.0), stop_r)
    avg = azimuthal_average(
        signal,
        r_pix=r_for_bins,
        norm=norm,
        mask=mask,
        n_bins=n_bins,
        r_min_pix=r_min,
        r_max_pix=geom.get("r_max_pix"),
        min_pixels=int(geom.get("min_pixels") or 8),
    )

    r_pix = np.asarray(avg["r_pix"], dtype=float)
    I = np.asarray(avg["I"], dtype=float)
    dI = np.asarray(avg["dI"], dtype=float)

    q_unit = str(geom.get("q_unit") or "A^-1")
    if use_q:
        r_mm = r_pix * pix_mm
        x = radius_to_q(
            r_mm,
            sample_detector_mm=float(sdd),
            wavelength_A=float(lam),
            unit=q_unit,
        )
        x_kind = "q_nm" if "nm" in q_unit.replace("−", "-").lower() else "q_Ainv"
        x_label = "q / nm⁻¹" if x_kind == "q_nm" else "q / Å⁻¹"
    else:
        x = r_pix
        x_kind = "r_pix"
        x_label = "r, pix"

    subtract_meta = None
    if mode == "1d" and bg_img is not None:
        if use_q:
            exposure = float(geom.get("exposure_s") or 1.0)
            bg_signal = bg_img / max(exposure, 1e-9)
        else:
            bg_signal = bg_img
        bg_mask = build_mask(bg_img, center=center, beamstop_radius_pix=stop_r)
        bg_avg = azimuthal_average(
            bg_signal,
            r_pix=r_for_bins,
            norm=norm,
            mask=bg_mask,
            n_bins=int(avg["n_bins"]),
            r_min_pix=float(avg["r_min"]),
            r_max_pix=float(avg["r_max"]),
            min_pixels=int(geom.get("min_pixels") or 8),
        )
        sub = subtract_point_match(
            x,
            I,
            np.asarray(bg_avg["I"], dtype=float),
            q_min=geom.get("subtract_q_min"),
            q_max=geom.get("subtract_q_max"),
        )
        I = np.asarray(sub["I"], dtype=float)
        subtract_meta = {
            "method": "point_match",
            "scale": round(float(sub["scale"]), 6),
            "q_min": None if sub["q_min"] is None else round(float(sub["q_min"]), 6),
            "q_max": None if sub["q_max"] is None else round(float(sub["q_max"]), 6),
            "ok": bool(sub["ok"]),
        }

    good = np.isfinite(I) & (I > 0) & np.isfinite(x)
    x, I, dI = x[good], I[good], dI[good]
    if x.size > max_points:
        idx = np.linspace(0, x.size - 1, max_points).astype(int)
        x, I, dI = x[idx], I[idx], dI[idx]

    # rough invariants for Hub meta (Guinier window heuristic on first 15% of q)
    guinier = _guinier_estimate(x, I) if x_kind.startswith("q") and x.size > 10 else {}
    peaks = find_peaks_1d(x, I) if x_kind.startswith("q") else []

    return {
        "x": [round(float(v), 6) for v in x],
        "I": [round(float(v), 6) for v in I],
        "dI": [round(float(v), 6) for v in dI],
        "x_kind": x_kind,
        "x_label": x_label,
        "y_label": "Intensity / a.u.",
        "center_xy": [round(center[0], 2), round(center[1], 2)],
        "center_source": center_src,
        "n_bins": int(avg["n_bins"]),
        "integral": round(
            float((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(I, x))
            if x.size > 1
            else float(np.nansum(I)),
            4,
        ),
        "background": bg_used if mode == "2d" or subtract_meta else None,
        "subtract": subtract_meta,
        "guinier": guinier,
        "peaks": peaks,
        "geometry": {
            "pixel_size_mm": pix_mm,
            "sample_detector_mm": float(sdd) if sdd is not None else None,
            "wavelength_A": float(lam) if lam is not None else None,
            "beamstop_radius_pix": stop_r,
            "q_unit": q_unit if use_q else None,
            "solid_angle": bool(use_q),
            "polarization_factor": geom.get("polarization_factor"),
        },
        "method": (
            "pawu2017+pyFAI-norm: MK→DC→SP→PO→AV"
            + ("; BG point_match" if subtract_meta else "")
            + ("; BG 2d" if mode == "2d" and bg_used else "")
        ),
    }


def _guinier_estimate(q: np.ndarray, I: np.ndarray) -> dict[str, float]:
    """Very rough Rg / I0 from low-q linear ln I vs q² (diagnostic only)."""
    q = np.asarray(q, dtype=float)
    I = np.asarray(I, dtype=float)
    m = (q > 0) & (I > 0) & np.isfinite(q) & np.isfinite(I)
    q, I = q[m], I[m]
    if q.size < 8:
        return {}
    # use lowest ~12 points but require q·Rg later self-consistent cut
    n = min(20, max(8, q.size // 8))
    qq, II = q[:n], I[:n]
    x = qq ** 2
    y = np.log(II)
    A = np.vstack([np.ones_like(x), x]).T
    try:
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    except Exception:
        return {}
    ln_I0, slope = float(coef[0]), float(coef[1])
    if slope >= 0:
        return {"I0": float(np.exp(ln_I0))}
    Rg = float(np.sqrt(-3.0 * slope))
    return {
        "I0": round(float(np.exp(ln_I0)), 4),
        "Rg": round(Rg, 4),
        "qRg_max": round(float(qq[-1] * Rg), 3),
    }


# ---------------------------------------------------------------------------
# Synthetic sphere projector (for tests / Hub demo)
# ---------------------------------------------------------------------------

def sphere_form_factor_Iq(q: np.ndarray, R: float, I0: float = 1.0) -> np.ndarray:
    """I(q) = I0 · [3 (sin(x)-x cos(x))/x³]², x=qR. q and R in reciprocal units."""
    q = np.asarray(q, dtype=float)
    x = q * float(R)
    out = np.empty_like(q, dtype=float)
    small = np.abs(x) < 1e-6
    out[small] = I0
    xs = x[~small]
    f = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / (xs ** 3)
    out[~small] = I0 * f ** 2
    return out


def mesophase_Iq(
    q_A: np.ndarray,
    *,
    q0: float = 0.070,
    lattice: str = "2Dhex",
    I_bg0: float = 28.0,
    porod_n: float = 1.55,
    peak_amps: tuple[float, ...] | None = None,
    peak_fwhm: float = 0.0016,
) -> np.ndarray:
    """
    Publication-like ordered SAXS: continuum + *narrow* Lorentzian Bragg peaks.

    Default ``2Dhex`` → q/q0 = 1, √3, 2 → (100),(110),(200).
    ``peak_fwhm`` in Å⁻¹ (~0.0015–0.002 like sharp mesostructure papers).
    """
    q = np.asarray(q_A, dtype=float)
    q_safe = np.clip(q, 1e-3, None)
    I = I_bg0 * (q_safe / q0) ** (-porod_n) + 6.0
    # Lorentzian HWHM = FWHM/2 — sharper core than Gaussian of same FWHM
    gamma = max(float(peak_fwhm), 1e-5) * 0.5

    if lattice.lower() in ("2dhex", "hex", "2d-h"):
        ratios = (1.0, np.sqrt(3.0), 2.0)
        labels = ("100", "110", "200")
        amps = peak_amps or (1200.0, 220.0, 110.0)
    elif lattice.lower() in ("fcc", "3d-fc"):
        ratios = (1.0, np.sqrt(4.0 / 3.0), np.sqrt(8.0 / 3.0))
        labels = ("111", "200", "220")
        amps = peak_amps or (1000.0, 240.0, 130.0)
    else:
        ratios = (1.0, np.sqrt(2.0), np.sqrt(3.0))
        labels = ("110", "200", "211")
        amps = peak_amps or (1100.0, 250.0, 140.0)

    peaks_meta = []
    for ratio, amp, lab in zip(ratios, amps, labels):
        qi = float(q0 * ratio)
        I = I + float(amp) * (gamma ** 2) / ((q - qi) ** 2 + gamma ** 2)
        peaks_meta.append({"q": qi, "label": lab, "hkl": lab})
    mesophase_Iq.last_peaks = peaks_meta  # type: ignore[attr-defined]
    return I


def project_Iq_to_detector(
    shape: tuple[int, int],
    *,
    center: tuple[float, float],
    pixel_size_mm: float,
    sample_detector_mm: float,
    wavelength_A: float,
    model: str = "mesophase",
    R_nm: float = 8.0,
    I0: float = 5e4,
    q0_A: float = 0.070,
    lattice: str = "2Dhex",
    peak_fwhm: float = 0.0016,
    beamstop_radius_pix: float = 15.0,
    gap_period: int | None = 195,
    noise: float = 1.2,
    seed: int = 0,
) -> np.ndarray:
    """Forward-project isotropic I(q) onto a flat Pilatus-like grid."""
    h, w = shape
    yy, xx = np.indices((h, w), dtype=float)
    r_mm = np.hypot(xx - center[0], yy - center[1]) * pixel_size_mm
    q_A = radius_to_q(
        r_mm,
        sample_detector_mm=sample_detector_mm,
        wavelength_A=wavelength_A,
        unit="A^-1",
    )
    if str(model).lower() in ("sphere", "formfactor", "guinier"):
        img = sphere_form_factor_Iq(q_A * 10.0, R_nm, I0=I0)
    else:
        img = mesophase_Iq(q_A, q0=q0_A, lattice=lattice, peak_fwhm=peak_fwhm)
    two_theta = np.arctan(r_mm / sample_detector_mm)
    img = img * (np.cos(two_theta) ** 3)
    r_pix = np.hypot(xx - center[0], yy - center[1])
    img = np.where(r_pix < beamstop_radius_pix, 0.0, img)
    rng = np.random.default_rng(seed)
    img = img + rng.normal(0.0, noise, img.shape)
    img = np.clip(img, 0, None)
    if gap_period:
        img[::gap_period, :] = -1
        img[:, ::gap_period] = -1
    return img.astype(np.float32)


def find_peaks_1d(
    q: np.ndarray,
    I: np.ndarray,
    *,
    max_peaks: int = 5,
    min_prominence_frac: float = 0.12,
) -> list[dict[str, float | str]]:
    """Peak picker on continuum-subtracted curve (publication-style labels)."""
    q = np.asarray(q, dtype=float)
    I = np.asarray(I, dtype=float)
    if q.size < 12:
        return []
    # rolling minimum continuum (wide window) → residual peaks
    win = max(5, len(I) // 25)
    continuum = np.empty_like(I)
    for i in range(len(I)):
        lo = max(0, i - win)
        hi = min(len(I), i + win + 1)
        continuum[i] = float(np.min(I[lo:hi]))
    resid = I - continuum
    cand = []
    for i in range(2, len(I) - 2):
        if resid[i] >= resid[i - 1] and resid[i] >= resid[i + 1] and resid[i] > resid[i - 2] and resid[i] > resid[i + 2]:
            prom = float(resid[i])
            if prom > min_prominence_frac * max(float(I[i]), 1.0) and prom > 0.05 * float(np.max(resid)):
                cand.append((prom, float(q[i]), float(I[i]), i))
    cand.sort(reverse=True)
    out = []
    for k, (prom, qq, II, idx) in enumerate(cand[:max_peaks]):
        out.append({"q": round(qq, 5), "I": round(II, 3), "index": int(idx), "rank": k + 1})
    out.sort(key=lambda d: float(d["q"]))
    if out:
        q0 = float(out[0]["q"])
        hex_map = [(1.0, "100"), (np.sqrt(3.0), "110"), (2.0, "200"), (np.sqrt(7.0), "210")]
        for pk in out:
            ratio = float(pk["q"]) / q0 if q0 > 0 else 0.0
            best = min(hex_map, key=lambda t: abs(t[0] - ratio))
            if abs(best[0] - ratio) < 0.1:
                pk["label"] = best[1]
                pk["hkl"] = best[1]
            else:
                pk["label"] = f"{float(pk['q']):.3f}"
    return out
