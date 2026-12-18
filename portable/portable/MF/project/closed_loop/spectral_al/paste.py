# -*- coding: utf-8 -*-
"""Chemixtry-style paste: free fractions ↔ integer selected_velocities."""
from __future__ import annotations

import re
from pathlib import Path

PUMP_ORDER = ["TEOS", "Ag", "ASC", "Cit", "PVP", "PEG", "KOH", "CTAB"]
FREE = ("Ag", "Cit", "PVP", "PEG", "KOH", "CTAB")
_DESIGN_NAME = re.compile(r"^[A-Za-z]+\d+$")


def parse_chemixtry_designs(path: str | Path) -> dict[str, list[float]]:
    """Parse `Name = [v0, ... v7]` from chemixtry.txt."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    marker = "Сводный список"
    if marker in text:
        text = text[text.rfind(marker) :]
    designs: dict[str, list[float]] = {}
    for m in re.finditer(r"(?m)^([A-Za-zА-Яа-я0-9]+)\s*=\s*\[([^\]]+)\]", text):
        name = m.group(1).replace("С", "C").replace("с", "c")
        if not _DESIGN_NAME.match(name):
            continue
        try:
            vals = [float(x.strip()) for x in m.group(2).split(",")]
        except ValueError:
            continue
        if len(vals) != 8:
            continue
        designs[name] = vals
    if not designs:
        raise ValueError(f"No designs parsed from {path}")
    return designs


def free_to_relative(
    free: dict[str, float],
    *,
    asc_ratio: float = 1.0,
    round_unit: float = 1.0,
    min_nonzero_fraction: float = 0.10,
    export_scale: float = 1000.0,
) -> dict[str, float] | None:
    """
    Free fractions → chemixtry-style relative flows (sum ≈ export_scale).
    ASC = asc_ratio * Ag; TEOS = 0.
    """
    scale = float(export_scale) if export_scale > 0 else 1.0
    ag_in = float(free["Ag"])
    opts = [float(free.get(k, 0.0)) for k in ("Cit", "PVP", "PEG", "KOH", "CTAB")]
    approx_total = ag_in * (1.0 + float(asc_ratio)) + sum(opts)
    if approx_total <= 1.5:
        ag = ag_in * scale
        opt_scale = scale
    else:
        ag = ag_in
        opt_scale = 1.0

    raw = {
        "TEOS": 0.0,
        "Ag": ag,
        "ASC": asc_ratio * ag,
        "Cit": float(free.get("Cit", 0.0)) * (opt_scale if approx_total <= 1.5 else 1.0),
        "PVP": float(free.get("PVP", 0.0)) * (opt_scale if approx_total <= 1.5 else 1.0),
        "PEG": float(free.get("PEG", 0.0)) * (opt_scale if approx_total <= 1.5 else 1.0),
        "KOH": float(free.get("KOH", 0.0)) * (opt_scale if approx_total <= 1.5 else 1.0),
        "CTAB": float(free.get("CTAB", 0.0)) * (opt_scale if approx_total <= 1.5 else 1.0),
    }
    if round_unit > 0:
        flows = {k: round(v / round_unit) * round_unit for k, v in raw.items()}
        flows["TEOS"] = 0.0
        flows["ASC"] = round((asc_ratio * flows["Ag"]) / round_unit) * round_unit
    else:
        flows = dict(raw)

    for _ in range(6):
        s = sum(flows.values())
        if s <= 0:
            return None
        thr = min_nonzero_fraction * s
        changed = False
        for k in PUMP_ORDER:
            if k in ("TEOS", "Ag", "ASC"):
                continue
            v = flows[k]
            if 0 < v < thr - 1e-12:
                flows[k] = 0.0
                changed = True
        flows["ASC"] = float(asc_ratio) * float(flows["Ag"])
        if round_unit > 0:
            flows["ASC"] = round(flows["ASC"] / round_unit) * round_unit
        if not changed:
            break

    s = sum(flows.values())
    if s <= 0:
        return None
    thr = min_nonzero_fraction * s
    if flows["Ag"] < thr - 1e-12 or flows["ASC"] < thr - 1e-12:
        return None
    return {k: float(flows[k]) for k in PUMP_ORDER}
