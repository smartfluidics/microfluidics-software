# -*- coding: utf-8 -*-
"""Spectrum I/O and peak metrics (format-agnostic helpers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _f(s: str) -> float:
    return float(str(s).strip().replace(",", "."))


def parse_spectrum_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load wavelengths + scan matrix from Ocean-like txt.

    Supports:
      - our ResponseDevice format (header + tab wavelengths + timestamp rows)
      - classic OceanView ``>>>>>Begin Spectral Data<<<<<`` blocks
    Returns
      wl: (n_pix,)
      scans: (n_scans, n_pix)
    """
    path = Path(path)
    # utf-8 first; OceanView exports often cp1251
    text = None
    for enc in ("utf-8", "cp1251", "latin-1"):
        try:
            text = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"cannot decode {path}")
    lines = text.splitlines()

    i0 = next((i for i, ln in enumerate(lines) if ">>>>>Begin Spectral Data<<<<<" in ln), None)
    if i0 is not None:
        wl = np.array([_f(v) for v in lines[i0 + 1].split("\t") if v.strip() != ""], dtype=float)
        scans = []
        for ln in lines[i0 + 2 :]:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            vals = [_f(p) for p in parts[3:] if p.strip() != ""]
            if vals:
                scans.append(vals)
    else:
        # Our format: first line that starts with tab / has many numeric fields = wavelengths
        wl = None
        wl_idx = None
        for i, ln in enumerate(lines):
            if "Kind:" in ln or "Integration" in ln or "Ocean Optics" in ln:
                continue
            parts = ln.split("\t")
            # wavelength row: often starts with empty first cell then many floats
            nums = []
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                try:
                    nums.append(_f(p))
                except ValueError:
                    nums = []
                    break
            if len(nums) >= 8:
                # Heuristic: wavelength row values are typically 200–1100 and monotonic
                arr = np.asarray(nums, dtype=float)
                if np.all(np.diff(arr) >= -1e-6) and 100.0 < arr[0] < 1200.0:
                    wl = arr
                    wl_idx = i
                    break
        if wl is None or wl_idx is None:
            raise ValueError(f"no wavelength row found in {path}")
        scans = []
        for ln in lines[wl_idx + 1 :]:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            # timestamp, unix, then intensities — or bare intensities
            start = 0
            if len(parts) >= 3:
                try:
                    _f(parts[0])  # might be bare
                    # if first looks like date string, skip 2
                    if "-" in parts[0] or ":" in parts[0]:
                        start = 2
                except ValueError:
                    start = 2
            vals = []
            for p in parts[start:]:
                p = p.strip()
                if not p:
                    continue
                try:
                    vals.append(_f(p))
                except ValueError:
                    pass
            if len(vals) >= max(8, len(wl) // 4):
                scans.append(vals)

    if not scans:
        raise ValueError(f"no spectral scans in {path}")
    n = len(wl)
    fixed = []
    for s in scans:
        if len(s) < n:
            s = s + [np.nan] * (n - len(s))
        fixed.append(s[:n])
    return np.asarray(wl, dtype=float), np.asarray(fixed, dtype=float)


def load_spectrum_mean(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Wavelengths + mean absorbance/intensity over scans."""
    wl, scans = parse_spectrum_file(path)
    mean = np.nanmean(scans, axis=0)
    return wl, mean


def fwhm_nm(wl: np.ndarray, y: np.ndarray, peak_idx: int) -> float:
    """Full width at half-maximum around peak_idx (nm). NaN if undefined."""
    wl = np.asarray(wl, dtype=float)
    y = np.asarray(y, dtype=float)
    if peak_idx < 0 or peak_idx >= len(y) or not np.isfinite(y[peak_idx]):
        return float("nan")
    half = 0.5 * float(y[peak_idx])
    # left
    i_l = peak_idx
    while i_l > 0 and y[i_l] >= half:
        i_l -= 1
    if i_l == peak_idx:
        left = wl[peak_idx]
    elif y[i_l] >= half:
        left = wl[0]
    else:
        # interpolate between i_l and i_l+1
        y0, y1 = float(y[i_l]), float(y[i_l + 1])
        w0, w1 = float(wl[i_l]), float(wl[i_l + 1])
        if abs(y1 - y0) < 1e-15:
            left = w1
        else:
            left = w0 + (half - y0) * (w1 - w0) / (y1 - y0)
    # right
    i_r = peak_idx
    while i_r < len(y) - 1 and y[i_r] >= half:
        i_r += 1
    if i_r == peak_idx:
        right = wl[peak_idx]
    elif y[i_r] >= half:
        right = wl[-1]
    else:
        y0, y1 = float(y[i_r - 1]), float(y[i_r])
        w0, w1 = float(wl[i_r - 1]), float(wl[i_r])
        if abs(y1 - y0) < 1e-15:
            right = w0
        else:
            right = w0 + (half - y0) * (w1 - w0) / (y1 - y0)
    return float(right - left)


def intensity_at_wavelength(
    wl: np.ndarray,
    y: np.ndarray,
    lambda_nm: float,
    *,
    half_window_nm: float = 2.0,
) -> float:
    """Mean intensity in [λ−w, λ+w]; NaN if no points in window."""
    wl = np.asarray(wl, dtype=float)
    y = np.asarray(y, dtype=float)
    lo = float(lambda_nm) - float(half_window_nm)
    hi = float(lambda_nm) + float(half_window_nm)
    mask = np.isfinite(wl) & np.isfinite(y) & (wl >= lo) & (wl <= hi)
    if not np.any(mask):
        # nearest pixel fallback
        if not np.any(np.isfinite(wl) & np.isfinite(y)):
            return float("nan")
        idx = int(np.nanargmin(np.abs(wl - float(lambda_nm))))
        return float(y[idx])
    return float(np.nanmean(y[mask]))


def peak_features(
    wl: np.ndarray,
    y: np.ndarray,
    *,
    window: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """
    Peak metrics on mean spectrum.

    Returns dict with lambda_max, intensity_max, fwhm (+ indices / window).
    """
    wl = np.asarray(wl, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(wl) & np.isfinite(y)
    if window is not None:
        lo, hi = float(window[0]), float(window[1])
        mask &= (wl >= lo) & (wl <= hi)
    if not np.any(mask):
        return {
            "lambda_max": float("nan"),
            "intensity_max": float("nan"),
            "fwhm": float("nan"),
            "peak_idx": -1,
            "window": window,
            "valid": False,
        }
    idx_local = int(np.nanargmax(y[mask]))
    idxs = np.flatnonzero(mask)
    peak_idx = int(idxs[idx_local])
    return {
        "lambda_max": float(wl[peak_idx]),
        "intensity_max": float(y[peak_idx]),
        "fwhm": fwhm_nm(wl, y, peak_idx),
        "peak_idx": peak_idx,
        "window": window,
        "valid": True,
    }
