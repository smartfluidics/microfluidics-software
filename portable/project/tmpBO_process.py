# -*- coding: utf-8 -*-
"""Ocean Optics → median spectrum helpers (from tmpBO/Ag/process_to_median.py)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

GRID = np.arange(400.0, 840.0 + 0.001, 0.5)


def fmt_sig9(x: float) -> str:
    if x == 0:
        return "0"
    return f"{x:.9g}"


def experiment_name(path: Path) -> str:
    m = re.match(r"(.+?)_Absorbance__", path.name)
    if not m:
        raise ValueError(f"Cannot parse experiment name from {path.name}")
    return m.group(1).replace("С", "C")


def parse_ocean_txt(path: Path, ref_wl=None):
    with open(path, encoding="cp1251", errors="replace") as f:
        lines = f.read().splitlines()
    i0 = next((i for i, l in enumerate(lines) if ">>>>>Begin Spectral Data<<<<<" in l), None)
    if i0 is None:
        if ref_wl is None:
            raise ValueError(f"No spectral marker in {path.name} and no ref_wl")
        wl = ref_wl
        scans = []
        for ln in lines:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            vals = [float(p.replace(",", ".")) for p in parts[3:] if p.strip() != ""]
            scans.append(vals)
    else:
        wl = np.array([float(v.replace(",", ".")) for v in lines[i0 + 1].split("\t") if v.strip() != ""])
        scans = []
        for ln in lines[i0 + 2:]:
            if not ln.strip():
                continue
            parts = ln.split("\t")
            vals = [float(p.replace(",", ".")) for p in parts[3:] if p.strip() != ""]
            scans.append(vals)
    n = len(scans[0])
    if n != len(wl) and len(wl) > n:
        wl = wl[:n]
    scans = [
        s[: len(wl)] + [np.nan] * max(0, len(wl) - len(s)) if len(s) < len(wl) else s[: len(wl)]
        for s in scans
    ]
    return wl, np.asarray(scans, dtype=float)


def median_on_grid(wl, scans):
    med = np.median(scans, axis=0)
    ok = np.isfinite(med) & np.isfinite(wl)
    wl_ok, med_ok = wl[ok], med[ok]
    order = np.argsort(wl_ok)
    wl_ok, med_ok = wl_ok[order], med_ok[order]
    return np.interp(GRID, wl_ok, med_ok)


def sig9_round(arr):
    out = np.empty_like(arr)
    for i, v in enumerate(arr):
        out[i] = float(f"{v:.9g}")
    return out
