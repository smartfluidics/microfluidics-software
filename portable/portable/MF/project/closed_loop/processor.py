# -*- coding: utf-8 -*-
"""
Post-measure spectrum processor (handoff shape metrics).

Does **not** replace SpectrumObjective; adds alive / peak / shape cues into metrics.
Safe for Jupyter: pure numpy, no Tk, no seabreeze.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .spectrum import load_spectrum_mean
from .spectral_al.shape_intensity import peak_over_linear_baseline


def process_spectrum(
    sample_path: str | Path,
    *,
    window_nm: tuple[float, float] = (325.0, 850.0),
    alive_height_thr: float = 0.20,
    alive_rel_thr: float = 0.50,
    alive_amax_thr: float = 0.35,
) -> dict[str, Any]:
    """
    Load Ocean mean spectrum → peak / alive flags.

    Returns dict suitable for merging into campaign metrics.
    """
    path = Path(sample_path)
    if not path.is_file():
        return {"proc_ok": False, "proc_reason": f"missing:{path}"}

    try:
        wl, y = load_spectrum_mean(path)
    except Exception as e:
        return {"proc_ok": False, "proc_reason": f"parse:{e}"}

    wl = np.asarray(wl, float)
    y = np.asarray(y, float)
    m = (wl >= float(window_nm[0])) & (wl <= float(window_nm[1]))
    if not np.any(m):
        return {"proc_ok": False, "proc_reason": "empty_window"}
    wl_w, y_w = wl[m], np.where(np.isfinite(y[m]), y[m], 0.0)

    pk = peak_over_linear_baseline(y_w, wl_w)
    amax = float(np.nanmax(y_w))
    height = float(pk.get("height", np.nan))
    rel = float(pk.get("rel", np.nan)) if "rel" in pk else (
        height / max(amax, 1e-12) if np.isfinite(height) else float("nan")
    )
    lmax = float(pk.get("lmax", np.nan))
    alive = bool(
        np.isfinite(height)
        and height >= alive_height_thr
        and (not np.isfinite(rel) or rel >= alive_rel_thr)
        and amax >= alive_amax_thr
    )
    return {
        "proc_ok": True,
        "proc_alive": alive,
        "proc_amax": amax,
        "proc_height": height,
        "proc_rel": rel,
        "proc_lmax": lmax,
        "proc_window": f"{window_nm[0]:.0f}-{window_nm[1]:.0f}",
    }
