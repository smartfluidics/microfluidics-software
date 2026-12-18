# -*- coding: utf-8 -*-
"""Ocean spectrum txt parser (OceanView + closed-loop ResponseDevice)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def parse_ocean_txt(path: Path, ref_wl=None):
    """
    Return ``(wl, scans)``.

    Prefer ``closed_loop.spectrum.parse_spectrum_file`` (handles both classic
    OceanView ``>>>>>Begin Spectral Data<<<<<`` dumps and the short
    ResponseDevice format written by ``ocean.py`` / lab).

    ``ref_wl`` is kept for callers that already resolved a wavelength grid
    when a legacy file omits the header entirely.
    """
    path = Path(path)
    try:
        from closed_loop.spectrum import parse_spectrum_file

        wl, scans = parse_spectrum_file(path)
        return np.asarray(wl, float), np.asarray(scans, float)
    except Exception:
        pass

    with open(path, encoding="cp1251", errors="replace") as f:
        lines = f.read().splitlines()
    i0 = next((i for i, l in enumerate(lines) if ">>>>>Begin Spectral Data<<<<<" in l), None)
    if i0 is None:
        if ref_wl is None:
            raise ValueError(f"No spectral marker in {path.name} and no ref_wl")
        wl = np.asarray(ref_wl, float)
        scans = []
        for ln in lines:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            # skip wavelength-only rows (many floats, no timestamp)
            if len(parts) >= 3 and ("-" in parts[0] or ":" in parts[0]):
                vals = []
                for p in parts[2:]:
                    p = p.strip()
                    if not p:
                        continue
                    try:
                        vals.append(float(p.replace(",", ".")))
                    except ValueError:
                        if p.lower() == "nan":
                            vals.append(float("nan"))
                if vals:
                    scans.append(vals)
    else:
        wl = np.array(
            [float(v.replace(",", ".")) for v in lines[i0 + 1].split("\t") if v.strip() != ""]
        )
        scans = []
        for ln in lines[i0 + 2 :]:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            vals = [float(p.replace(",", ".")) for p in parts[3:] if p.strip() != ""]
            scans.append(vals)
    if not scans:
        raise ValueError(f"no scans in {path}")
    n = len(scans[0])
    if n != len(wl) and len(wl) > n:
        wl = wl[:n]
    scans = [
        s[: len(wl)] + [np.nan] * max(0, len(wl) - len(s)) if len(s) < len(wl) else s[: len(wl)]
        for s in scans
    ]
    return wl, np.asarray(scans, dtype=float)
