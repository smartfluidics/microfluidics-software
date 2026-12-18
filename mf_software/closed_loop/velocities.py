# -*- coding: utf-8 -*-
"""
Parse handoff / chemixtry ``selected_velocities`` pastes and rescale to MF total flow.

Paste order (handoff):
  [TEOS, Ag, ASC, Cit, PVP, PEG, KOH, CTAB]
ASC mirrors Ag; TEOS usually 0.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .spectral_al.paste import PUMP_ORDER

__all__ = [
    "PUMP_ORDER",
    "parse_selected_velocities_line",
    "velocities_to_flows",
    "load_prescribed_points",
]

_VELOCITY_RE = re.compile(
    r"selected_velocities\s*=\s*(\[[^\]]+\])",
    re.IGNORECASE,
)


def parse_selected_velocities_line(text: str) -> list[float]:
    """Parse one paste line or bare list into 8 floats (PUMP_ORDER)."""
    s = str(text).strip()
    if not s:
        raise ValueError("empty selected_velocities")
    m = _VELOCITY_RE.search(s)
    raw = m.group(1) if m else s
    # allow trailing comments already stripped by regex; still strip #…
    if "#" in raw:
        raw = raw.split("#", 1)[0].strip()
    vals = ast.literal_eval(raw)
    if not isinstance(vals, (list, tuple)) or len(vals) != len(PUMP_ORDER):
        raise ValueError(
            f"expected {len(PUMP_ORDER)} velocities {PUMP_ORDER}, got {vals!r}"
        )
    return [float(v) for v in vals]


def velocities_to_flows(
    velocities: Iterable[float],
    *,
    total_flow: float = 40.0,
) -> dict[str, float]:
    """
    Rescale paste velocities so sum(all pumps) == total_flow (default 40).

    Zeros stay zero. ASC is not re-forced here (paste already has ASC≈Ag).
    """
    vel = np.asarray(list(velocities), float)
    if vel.shape != (len(PUMP_ORDER),):
        raise ValueError(f"need {len(PUMP_ORDER)} values, got shape {vel.shape}")
    vel = np.maximum(vel, 0.0)
    s = float(vel.sum())
    if s <= 0:
        raise ValueError("velocity sum is 0 — cannot rescale to total_flow")
    scale = float(total_flow) / s
    return {name: float(v) * scale for name, v in zip(PUMP_ORDER, vel)}


def load_prescribed_points(
    path: str | Path,
    *,
    total_flow: float = 40.0,
) -> list[dict[str, Any]]:
    """
    Load a CSV of points to replay.

    Accepted formats (any one works):
      1) column ``selected_velocities`` with paste list / string
      2) columns TEOS,Ag,ASC,Cit,PVP,PEG,KOH,CTAB (raw paste units)
      3) columns flow_TEOS… or v_TEOS…
      4) next_point.csv style with flow_Ag, flow_ASC, …

    Returns list of recipe dicts ready for LabExecutor (names → µL/min @ total_flow).
    """
    path = Path(path)
    df = pd.read_csv(path)
    rows: list[dict[str, Any]] = []

    if "selected_velocities" in df.columns:
        for i, raw in enumerate(df["selected_velocities"].tolist()):
            vel = parse_selected_velocities_line(str(raw))
            flows = velocities_to_flows(vel, total_flow=total_flow)
            flows["_phase"] = "prescribed"
            flows["_prescribed_idx"] = float(i)
            rows.append(flows)
        return rows

    # explicit pump columns
    cols_lower = {c.lower(): c for c in df.columns}
    pump_cols = []
    for name in PUMP_ORDER:
        for key in (name, name.lower(), f"flow_{name}", f"flow_{name.lower()}", f"v_{name}"):
            if key in cols_lower:
                pump_cols.append(cols_lower[key])
                break
            if key in df.columns:
                pump_cols.append(key)
                break
        else:
            pump_cols.append(None)

    if sum(c is not None for c in pump_cols) >= 4:
        for i, rec in df.iterrows():
            vel = []
            for c in pump_cols:
                vel.append(float(rec[c]) if c is not None else 0.0)
            flows = velocities_to_flows(vel, total_flow=total_flow)
            flows["_phase"] = "prescribed"
            flows["_prescribed_idx"] = float(i)
            if "round" in df.columns:
                flows["_round"] = float(rec["round"])
            rows.append(flows)
        return rows

    raise ValueError(
        f"unrecognized prescribed CSV columns: {list(df.columns)}; "
        "need selected_velocities or TEOS..CTAB / flow_*"
    )
