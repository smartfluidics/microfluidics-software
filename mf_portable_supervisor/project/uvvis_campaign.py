# -*- coding: utf-8 -*-
"""
UV–Vis campaign layer: IHS warm-start + BoTorch active learning.

Design space uses relative syringe flows (then normalized to experimenter Qt).
ASC is tied to Ag (default 1:1) before normalization. Nonzero pumps ≥10% of total.
Fractions rounded to 1% of Qt on schedule export.

Public API (also re-exported from helper):
    camp = UvVisCampaign(config_path_or_dict, campaign_dir=...)
    camp.bootstrap_from_chemixtry(chemixtry_txt, raw_folder)
    camp.ingest(folder)
    camp.suggest(mode="ihs"|"bo", batch_size=10)
    camp.export_batch(path, Qt=850)
    camp.status()
"""
from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Reuse Ocean Optics → median pipeline from tmpBO (copied helpers, no path hardcode)
from tmpBO_process import (
    GRID,
    experiment_name,
    median_on_grid,
    parse_ocean_txt,
    sig9_round,
)

PUMP_ORDER = ["TEOS", "Ag", "ASC", "Cit", "PVP", "PEG", "KOH", "CTAB"]


# ---------------------------------------------------------------------------
# Config / state
# ---------------------------------------------------------------------------

@dataclass
class UvVisConfig:
    pumps: list[str] = field(default_factory=lambda: list(PUMP_ORDER))
    # Free vars as FRACTIONS of total flow Qt (ASC is not free — locked to Ag)
    free: list[str] = field(default_factory=lambda: ["Ag", "Cit", "PVP", "PEG", "KOH", "CTAB"])
    fixed: dict[str, float] = field(default_factory=lambda: {"TEOS": 0.0})
    # ASC_flow = asc_ratio * Ag_flow
    asc_ratio: float = 1.0
    # Upper bounds ONLY as fractions of total flow. Lower bound for any nonzero = min_nonzero_fraction.
    # Optional reagents may be exactly 0; Ag is always on → Ag ∈ [min_nonzero_fraction, frac_max["Ag"]].
    frac_max: dict[str, float] = field(default_factory=lambda: {
        # Ag+ASC (=Ag) can fill the whole mix → Ag up to 50% when only those two are on
        "Ag": 0.50,
        "Cit": 0.25,
        "PVP": 0.20,
        "PEG": 0.30,
        "KOH": 0.35,
        "CTAB": 0.30,
    })
    round_percent: float = 1.0  # instrument step as % of Qt
    # Any nonzero pump must be >= this fraction of total flow
    min_nonzero_fraction: float = 0.10
    # CSV relative-flow scale: fraction * export_scale (10% → 100 at scale=1000)
    export_scale: float = 1000.0
    batch_size: int = 10
    random_seed: int = 0
    min_distance: float = 0.01  # in unit hypercube of free vars
    explore_fraction: float = 0.3
    # objective on median spectrum
    lspr_window: tuple[float, float] = (380.0, 520.0)
    # quality gate — lspr_min_height filled after first IHS review if None
    lspr_min_height: float | None = 0.05
    min_scans: int = 3
    default_Qt: float = 850.0  # µL/min; experimenter may override at export
    allow_repeats: bool = False

    @property
    def bounds(self) -> dict[str, tuple[float, float]]:
        """Fraction bounds for free vars: lo=0 (or min_frac for Ag), hi=frac_max."""
        lo_ag = float(self.min_nonzero_fraction)
        out: dict[str, tuple[float, float]] = {}
        for k in self.free:
            hi = float(self.frac_max.get(k, 1.0))
            lo = lo_ag if k == "Ag" else 0.0
            out[k] = (lo, hi)
        return out

    @classmethod
    def from_mapping(cls, d: dict[str, Any]) -> "UvVisConfig":
        cfg = cls()
        for k, v in d.items():
            if not hasattr(cfg, k) and k != "bounds":
                continue
            if k == "frac_max" and isinstance(v, dict):
                cfg.frac_max = {kk: float(vv) for kk, vv in v.items()}
            elif k == "bounds" and isinstance(v, dict):
                # legacy absolute-ish bounds → treat hi as frac_max if values look like fractions
                for kk, vv in v.items():
                    hi = float(vv[1]) if not isinstance(vv, (int, float)) else float(vv)
                    if hi <= 1.0 + 1e-9:
                        cfg.frac_max[kk] = hi
            elif k == "lspr_window":
                cfg.lspr_window = (float(v[0]), float(v[1]))
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _log(campaign_dir: Path, msg: str) -> None:
    campaign_dir.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')}  {msg}"
    print(f"[UvVis] {msg}")
    with open(campaign_dir / "campaign.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# Chemistry helpers
# ---------------------------------------------------------------------------

_DESIGN_NAME = re.compile(r"^[A-Za-zА-Яа-я]\d+[A-Za-zА-Яа-я0-9]*$")  # B0, S1, C5, X1, …


def parse_chemixtry_designs(path: str | Path) -> dict[str, list[float]]:
    """Parse `Name = [v0, ... v7]` from chemixtry.txt (letter+number ids only)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    # Prefer trailing «Сводный список» block when present
    marker = "Сводный список"
    if marker in text:
        text = text[text.rfind(marker):]
    designs: dict[str, list[float]] = {}
    for m in re.finditer(
        r"(?m)^([A-Za-zА-Яа-я0-9]+)\s*=\s*\[([^\]]+)\]",
        text,
    ):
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


def flows_to_free_weights(flows: list[float] | np.ndarray, asc_ratio: float = 1.0) -> dict[str, float]:
    """Map pump flows → free fractions of total (Ag, Cit, PVP, PEG, KOH, CTAB)."""
    del asc_ratio  # ASC is not a free var; kept for call-site compat
    f = [float(x) for x in flows]
    s = sum(f) or 1.0
    by = dict(zip(PUMP_ORDER, f))
    return {
        "Ag": by["Ag"] / s,
        "Cit": by["Cit"] / s,
        "PVP": by["PVP"] / s,
        "PEG": by["PEG"] / s,
        "KOH": by["KOH"] / s,
        "CTAB": by["CTAB"] / s,
    }


def relative_to_free_fractions(rel: dict[str, float], free_names: list[str]) -> dict[str, float]:
    """Chemixtry / CSV relative row → free fractions of sum."""
    s = sum(float(rel.get(p, 0.0)) for p in PUMP_ORDER)
    if s <= 0:
        return {k: 0.0 for k in free_names}
    return {k: float(rel.get(k, 0.0)) / s for k in free_names}


def compose_free_from_unit(u: np.ndarray, cfg: UvVisConfig) -> dict[str, float] | None:
    """
    Map unit hypercube coords → free fractions of total flow.

    Ag always on. Each optional: u < 0.5 → off (0); else on with share of residual.
    Composition: 2*Ag + sum(optionals) = 1 (ASC = Ag). Lower bound for any
    nonzero channel is min_nonzero_fraction only; uppers are frac_max.
    """
    min_f = float(cfg.min_nonzero_fraction)
    optionals = [k for k in cfg.free if k != "Ag"]
    if len(u) < len(cfg.free):
        return None

    on: list[str] = []
    amount_u = [max(float(u[0]), 1e-12)]
    for i, k in enumerate(optionals):
        ui = float(u[i + 1])
        if ui >= 0.5:
            on.append(k)
            amount_u.append(max((ui - 0.5) * 2.0, 1e-12))

    n_on = len(on)
    # Ag + ASC + optionals each take at least min_f
    rem = 1.0 - min_f * (2 + n_on)
    if rem < -1e-12:
        return None

    free = {k: 0.0 for k in cfg.free}
    if rem <= 1e-15:
        free["Ag"] = min_f
        for k in on:
            free[k] = min_f
    else:
        w = np.asarray(amount_u, float)
        w = w / w.sum() * rem
        free["Ag"] = min_f + float(w[0])
        for j, k in enumerate(on):
            free[k] = min_f + float(w[j + 1])

    for k, v in free.items():
        hi = float(cfg.frac_max.get(k, 1.0))
        if v > hi + 1e-9:
            return None
    if free["Ag"] + 1e-12 < min_f:
        return None
    return free


def free_to_relative(
    free: dict[str, float],
    *,
    asc_ratio: float,
    round_unit: float = 1.0,
    min_nonzero_fraction: float = 0.10,
    export_scale: float = 1000.0,
) -> dict[str, float] | None:
    """
    Free fractions of total → chemixtry-style relative flows (sum ≈ export_scale).
    ASC = asc_ratio * Ag; TEOS = 0. Experimenter scales by Qt / sum(flows).

    Nonzero pumps must be >= min_nonzero_fraction of total; smaller values are zeroed.
    Returns None if Ag/ASC cannot satisfy the fraction after cleanup.
    """
    scale = float(export_scale) if export_scale > 0 else 1.0
    # Accept either fractions (typical) or already-scaled relative weights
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

    # Drop tiny channels; re-lock ASC each pass (sum changes when zeroing)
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
        flows["ASC"] = (
            round((asc_ratio * flows["Ag"]) / round_unit) * round_unit
            if round_unit > 0
            else asc_ratio * flows["Ag"]
        )
        if not changed:
            break

    s = sum(flows.values())
    if s <= 0:
        return None
    thr = min_nonzero_fraction * s
    if flows["Ag"] < thr - 1e-12 or flows["ASC"] < thr - 1e-12:
        return None
    for k in PUMP_ORDER:
        v = flows[k]
        if v > 0 and v < thr - 1e-12:
            return None
    return flows


def free_to_flows(
    free: dict[str, float],
    *,
    asc_ratio: float,
    Qt: float,
    round_percent: float,
    min_nonzero_fraction: float = 0.10,
    export_scale: float = 1000.0,
) -> dict[str, float]:
    """Build 8 pump flows (µL/min) from free fractions; ASC=asc_ratio*Ag; normalize to Qt; round."""
    raw = free_to_relative(
        free,
        asc_ratio=asc_ratio,
        round_unit=0.0,
        min_nonzero_fraction=min_nonzero_fraction,
        export_scale=export_scale,
    )
    if raw is None:
        raise ValueError("free weights violate min_nonzero_fraction / ASC coupling")
    s = sum(raw.values())
    if s <= 0:
        raise ValueError("free weights sum to 0")
    flows = {k: v / s * Qt for k, v in raw.items()}
    step = Qt * (round_percent / 100.0)
    if step > 0:
        flows = {k: round(v / step) * step for k, v in flows.items()}
        flows["TEOS"] = 0.0
        # keep ASC ≈ asc_ratio * Ag after rounding
        flows["ASC"] = round((asc_ratio * flows["Ag"]) / step) * step
        # drop sub-threshold channels after Qt snap
        for _ in range(4):
            s2 = sum(flows.values())
            thr = min_nonzero_fraction * Qt
            changed = False
            for k in PUMP_ORDER:
                if k in ("TEOS", "Ag", "ASC"):
                    continue
                if 0 < flows[k] < thr - 1e-12:
                    flows[k] = 0.0
                    changed = True
            flows["ASC"] = round((asc_ratio * flows["Ag"]) / step) * step
            if not changed:
                break
        s2 = sum(flows.values())
        if s2 > 0 and abs(s2 - Qt) > 1e-6:
            # residual into a non-Ag/ASC channel that stays above threshold if possible
            thr = min_nonzero_fraction * Qt
            placed = False
            for key in ("PEG", "KOH", "Cit", "PVP", "CTAB"):
                trial = flows.get(key, 0.0) + (Qt - sum(flows.values()))
                if trial <= 1e-12:
                    flows[key] = 0.0
                    placed = True
                    break
                if trial + 1e-12 >= thr:
                    flows[key] = max(0.0, round(trial / step) * step)
                    placed = True
                    break
            if not placed:
                flows["PEG"] = max(0.0, flows.get("PEG", 0.0) + (Qt - sum(flows.values())))
            drift = Qt - sum(flows.values())
            if abs(drift) > 1e-9:
                # last resort on PEG only if it remains valid or zero
                flows["PEG"] = flows.get("PEG", 0.0) + drift
                if 0 < flows["PEG"] < thr - 1e-12:
                    raise ValueError("cannot satisfy Qt snap with min_nonzero_fraction")
    return flows


def flows_to_unit(free: dict[str, float], bounds: dict[str, tuple[float, float]], free_names: list[str]) -> np.ndarray:
    x = np.zeros(len(free_names), float)
    for i, name in enumerate(free_names):
        lo, hi = bounds[name]
        x[i] = (float(free[name]) - lo) / max(hi - lo, 1e-12)
    return np.clip(x, 0.0, 1.0)


def unit_to_free(u: np.ndarray, bounds: dict[str, tuple[float, float]], free_names: list[str]) -> dict[str, float]:
    out = {}
    for i, name in enumerate(free_names):
        lo, hi = bounds[name]
        out[name] = float(lo + float(u[i]) * (hi - lo))
    return out


def rounded_key(flows: dict[str, float], round_percent: float, Qt: float) -> tuple:
    step = Qt * (round_percent / 100.0)
    if step <= 0:
        return tuple(round(flows[p], 6) for p in PUMP_ORDER)
    return tuple(int(round(flows[p] / step)) for p in PUMP_ORDER)


def relative_key(flows: dict[str, float], round_unit: float = 1.0) -> tuple:
    """Dedup key for chemixtry-style relative flows."""
    if round_unit <= 0:
        return tuple(round(flows[p], 6) for p in PUMP_ORDER)
    return tuple(int(round(flows[p] / round_unit)) for p in PUMP_ORDER)


def _maximin_pick(
    candidates_u: np.ndarray,
    n: int,
    occupied_u: np.ndarray,
    min_distance: float,
) -> list[int]:
    """Greedy maximin indices into candidates_u (unit hypercube)."""
    if len(candidates_u) == 0:
        return []
    chosen: list[int] = []
    rem = list(range(len(candidates_u)))

    def _min_dist(i: int) -> float:
        u = candidates_u[i]
        d = np.inf
        if occupied_u.size:
            d = min(d, float(np.min(np.linalg.norm(occupied_u - u[None, :], axis=1))))
        if chosen:
            d = min(d, float(np.min(np.linalg.norm(candidates_u[chosen] - u[None, :], axis=1))))
        return d

    while len(chosen) < n and rem:
        scores = [_min_dist(i) for i in rem]
        best_local = int(np.argmax(scores))
        if scores[best_local] < min_distance and (chosen or occupied_u.size):
            break
        pick = rem.pop(best_local)
        chosen.append(pick)
    return chosen


def generate_ihs_relative(
    n: int = 40,
    *,
    cfg: UvVisConfig | None = None,
    pool_size: int = 4000,
    round_unit: float = 1.0,
    occupied_relative: list[dict[str, float]] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Maximin IHS screening in fraction space → chemixtry-style relative flows.

    Free vars are fractions of total; lower bound for nonzero = min_nonzero_fraction
    only; uppers = frac_max. ASC:Ag = asc_ratio. Sum(rel) ≈ export_scale.

    occupied_relative entries may be free fractions OR full relative pump rows.
    Qt is NOT applied — scale later: flow_i = rel_i / sum * Qt.
    """
    try:
        from scipy.stats import qmc
    except Exception as e:
        raise RuntimeError(f"scipy required for IHS: {e}") from e

    cfg = cfg or UvVisConfig()
    seed = cfg.random_seed if seed is None else int(seed)
    dim = len(cfg.free)
    sampler = qmc.LatinHypercube(d=dim, seed=seed)
    U = sampler.random(n=max(pool_size, n * 50))

    frac = float(cfg.min_nonzero_fraction)
    scale = float(cfg.export_scale)
    occupied_u_list: list[np.ndarray] = []
    keys: set[tuple] = set()

    def _as_free(fr: dict[str, float]) -> dict[str, float]:
        # full pump row → fractions; else assume already free fractions / weights
        if any(k in fr for k in ("TEOS", "ASC")) or sum(float(fr.get(p, 0.0)) for p in PUMP_ORDER) > 1.5:
            return relative_to_free_fractions(fr, cfg.free)
        return {k: float(fr.get(k, 0.0)) for k in cfg.free}

    if occupied_relative:
        for fr in occupied_relative:
            free = _as_free(fr)
            occupied_u_list.append(flows_to_unit(free, cfg.bounds, cfg.free))
            rel = free_to_relative(
                free,
                asc_ratio=cfg.asc_ratio,
                round_unit=round_unit,
                min_nonzero_fraction=frac,
                export_scale=scale,
            )
            if rel is not None:
                keys.add(relative_key(rel, round_unit))
            # also key the original relative row if present (dedup vs prior CSV)
            if any(k in fr for k in PUMP_ORDER):
                keys.add(relative_key({p: float(fr.get(p, 0.0)) for p in PUMP_ORDER}, round_unit))
    occupied_u = np.asarray(occupied_u_list, float) if occupied_u_list else np.zeros((0, dim))

    cand_u: list[np.ndarray] = []
    cand_rel: list[dict[str, float]] = []
    cand_free: list[dict[str, float]] = []
    seen = set(keys)
    for u in U:
        u = np.clip(u, 0.0, 1.0)
        free = compose_free_from_unit(u, cfg)
        if free is None:
            continue
        rel = free_to_relative(
            free,
            asc_ratio=cfg.asc_ratio,
            round_unit=round_unit,
            min_nonzero_fraction=frac,
            export_scale=scale,
        )
        if rel is None:
            continue
        # fraction caps after rounding (relative / sum)
        s = sum(rel[p] for p in PUMP_ORDER)
        if s <= 0:
            continue
        ok_caps = True
        for k in cfg.free:
            hi = float(cfg.frac_max.get(k, 1.0))
            if rel[k] / s > hi + 1e-6:
                ok_caps = False
                break
        if not ok_caps:
            continue
        key = relative_key(rel, round_unit)
        if key in seen:
            continue
        seen.add(key)
        free_r = relative_to_free_fractions(rel, cfg.free)
        u_r = flows_to_unit(free_r, cfg.bounds, cfg.free)
        cand_u.append(u_r)
        cand_rel.append(rel)
        cand_free.append(free_r)

    if len(cand_u) < n:
        raise RuntimeError(f"IHS pool too small after dedup: {len(cand_u)}/{n}")

    Cu = np.asarray(cand_u, float)
    picks = _maximin_pick(Cu, n, occupied_u, cfg.min_distance)
    if len(picks) < n:
        raise RuntimeError(f"IHS maximin: only {len(picks)}/{n} with min_distance={cfg.min_distance}")

    rows = []
    tag = _now_tag()
    for i, pi in enumerate(picks):
        rel = cand_rel[pi]
        free = cand_free[pi]
        eid = f"IHS{i:03d}"
        row = {
            "id": eid,
            "batch_order": i,
            **{p: rel[p] for p in PUMP_ORDER},
            "sum": sum(rel[p] for p in PUMP_ORDER),
            **{f"w_{k}": free[k] for k in cfg.free},
            "design_tag": tag,
        }
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Spectra / gate / objective
# ---------------------------------------------------------------------------

def base_experiment_id(name: str) -> str:
    """C1_10ml_rep → C1; normalize Cyrillic C."""
    n = name.replace("С", "C").replace("с", "c")
    n = re.sub(r"_10ml(_rep)?$", "", n)
    n = re.sub(r"_rep\d*$", "", n)
    n = re.sub(r"_rep_good$", "", n)
    return n


def lspr_amax(wl: np.ndarray, A: np.ndarray, window: tuple[float, float]) -> tuple[float, float]:
    lo, hi = window
    m = (wl >= lo) & (wl <= hi) & np.isfinite(A)
    if not np.any(m):
        return float("nan"), float("nan")
    idx = int(np.nanargmax(A[m]))
    w = wl[m][idx]
    return float(A[m][idx]), float(w)


def quality_gate(
    scans: np.ndarray,
    wl: np.ndarray,
    med: np.ndarray,
    *,
    lspr_window: tuple[float, float],
    lspr_min_height: float | None,
    min_scans: int,
) -> tuple[str, str, float, float]:
    """Return (status, reason, amax, lmax)."""
    if scans.ndim != 2 or scans.shape[0] < 1:
        return "technical_failure", "no_scans", float("nan"), float("nan")
    if scans.shape[0] < min_scans:
        return "technical_failure", f"too_few_scans<{min_scans}", float("nan"), float("nan")
    if not np.isfinite(med).any():
        return "technical_failure", "median_all_nan", float("nan"), float("nan")
    amax, lmax = lspr_amax(wl, med, lspr_window)
    if not np.isfinite(amax):
        return "technical_failure", "lspr_window_empty", amax, lmax
    thr = 0.0 if lspr_min_height is None else float(lspr_min_height)
    if amax < thr:
        return "chemical_no_response", f"amax<{thr}", amax, lmax
    return "valid", "ok", amax, lmax


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------

class UvVisCampaign:
    """
    Stateful UV–Vis optimization campaign.

        camp = UvVisCampaign(cfg, campaign_dir="campaigns/ag_uvvis")
        camp.bootstrap_from_chemixtry("tmpBO/Ag/chemixtry.txt", "tmpBO/Ag/masterclass230726")
        batch = camp.suggest(mode="ihs", batch_size=10)
        camp.export_batch("next.csv", Qt=850)
        camp.ingest("path/to/new_raw_folder")
        batch = camp.suggest(mode="bo", batch_size=10)
    """

    def __init__(self, config: UvVisConfig | dict | None = None, campaign_dir: str | Path = "campaigns/uvvis"):
        if config is None:
            self.cfg = UvVisConfig()
        elif isinstance(config, UvVisConfig):
            self.cfg = config
        else:
            self.cfg = UvVisConfig.from_mapping(config)
        self.dir = Path(campaign_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._day = datetime.now().strftime("%Y%m%d")
        for sub in ("raw", "processed", "batches", f"raw/{self._day}", f"processed/{self._day}", f"batches/{self._day}"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self._experiments = self._load_json("experiments.json", {})
        self._pending = self._load_json("pending.json", [])
        self._history_batches = self._load_json("batches_index.json", [])
        self._save_json("config.json", asdict(self.cfg))
        _log(self.dir, f"open campaign at {self.dir}")

    def set_lspr_min_height(self, thr: float) -> None:
        """Set LSPR peak-height gate after reviewing first IHS spectra."""
        self.cfg.lspr_min_height = float(thr)
        self._persist()
        _log(self.dir, f"lspr_min_height := {thr}")

    # ---- persistence ----
    def _load_json(self, name: str, default):
        p = self.dir / name
        if not p.exists():
            return default
        return json.loads(p.read_text(encoding="utf-8"))

    def _save_json(self, name: str, obj) -> None:
        (self.dir / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    def _persist(self) -> None:
        self._save_json("experiments.json", self._experiments)
        self._save_json("pending.json", self._pending)
        self._save_json("batches_index.json", self._history_batches)
        self._save_json("config.json", asdict(self.cfg))

    # ---- public status ----
    def status(self) -> dict[str, Any]:
        gates = {}
        for e in self._experiments.values():
            g = e.get("gate_status", "unknown")
            gates[g] = gates.get(g, 0) + 1
        return {
            "campaign_dir": str(self.dir),
            "n_experiments": len(self._experiments),
            "n_pending": len(self._pending),
            "gate_counts": gates,
            "last_batches": self._history_batches[-5:],
            "lspr_min_height": self.cfg.lspr_min_height,
        }

    # ---- bootstrap / ingest ----
    def bootstrap_from_chemixtry(self, chemixtry_path: str | Path, raw_folder: str | Path) -> dict[str, Any]:
        designs = parse_chemixtry_designs(chemixtry_path)
        _log(self.dir, f"chemixtry designs: {sorted(designs)}")
        # attach designs as known recipes (may lack spectra yet)
        for name, flows in designs.items():
            free = flows_to_free_weights(flows, self.cfg.asc_ratio)
            flow_map = dict(zip(PUMP_ORDER, flows))
            Qt = float(sum(flows)) or self.cfg.default_Qt
            self._experiments.setdefault(name, {
                "id": name,
                "flows": flow_map,
                "free": free,
                "Qt": Qt,
                "key": list(rounded_key(flow_map, self.cfg.round_percent, Qt)),
                "sources": [],
                "gate_status": None,
                "gate_reason": None,
                "objective": None,
                "lambda_max": None,
            })
        self._persist()
        return self.ingest(raw_folder)

    def ingest(self, folder: str | Path) -> dict[str, Any]:
        folder = Path(folder)
        files = sorted(folder.glob("*_Absorbance__*.txt"))
        if not files:
            files = sorted(folder.glob("*.txt"))
        # group by base experiment id; keep latest mtime only
        groups: dict[str, list[Path]] = {}
        ref_wl = None
        for path in files:
            try:
                raw_name = experiment_name(path)
            except Exception:
                continue
            base = base_experiment_id(raw_name)
            groups.setdefault(base, []).append(path)

        added, updated, skipped = [], [], []
        for base, paths in sorted(groups.items()):
            paths = sorted(paths, key=lambda p: p.stat().st_mtime)
            path = paths[-1]  # latest
            if base not in self._experiments:
                skipped.append({"file": path.name, "reason": "no_chemixtry_match", "base": base})
                continue
            try:
                wl, scans = parse_ocean_txt(path, ref_wl=ref_wl)
                if ref_wl is None:
                    ref_wl = wl
            except Exception as e:
                rec = self._experiments[base]
                rec.update({
                    "gate_status": "technical_failure",
                    "gate_reason": f"parse:{e}",
                    "objective": None,
                })
                updated.append(base)
                continue

            med = sig9_round(median_on_grid(wl, scans))
            # store processed
            stamp = _now_tag()
            day = stamp[:8]
            (self.dir / "raw" / day).mkdir(parents=True, exist_ok=True)
            (self.dir / "processed" / day).mkdir(parents=True, exist_ok=True)
            dest_raw = self.dir / "raw" / day / f"{base}__{stamp}__{path.name}"
            shutil.copy2(path, dest_raw)
            proc_path = self.dir / "processed" / day / f"{base}_median.csv"
            header = "experiment," + ",".join(f"{g:.9g}" for g in GRID)
            row = base + "," + ",".join(f"{v:.9g}" for v in med)
            proc_path.write_text(header + "\n" + row + "\n", encoding="utf-8")

            status, reason, amax, lmax = quality_gate(
                scans, GRID, med,
                lspr_window=self.cfg.lspr_window,
                lspr_min_height=self.cfg.lspr_min_height,
                min_scans=self.cfg.min_scans,
            )
            rec = self._experiments[base]
            prev = rec.get("gate_status")
            rec.update({
                "sources": [str(dest_raw)],
                "processed": str(proc_path),
                "gate_status": status,
                "gate_reason": reason,
                "objective": None if not np.isfinite(amax) else float(amax),
                "lambda_max": None if not np.isfinite(lmax) else float(lmax),
                "n_scans": int(scans.shape[0]),
                "ingested_at": datetime.now().isoformat(timespec="seconds"),
            })
            # clear pending if this id was waiting
            self._pending = [p for p in self._pending if p.get("id") != base]
            (updated if prev else added).append(base)

        self._persist()
        summary = {"added": added, "updated": updated, "skipped": skipped}
        _log(self.dir, f"ingest {folder}: +{len(added)} ~{len(updated)} skip{len(skipped)}")
        return summary

    # ---- suggest ----
    def _occupied_unit_points(self) -> np.ndarray:
        pts = []
        for e in self._experiments.values():
            if e.get("free"):
                pts.append(flows_to_unit(e["free"], self.cfg.bounds, self.cfg.free))
        for p in self._pending:
            if p.get("free"):
                pts.append(flows_to_unit(p["free"], self.cfg.bounds, self.cfg.free))
        if not pts:
            return np.zeros((0, len(self.cfg.free)))
        return np.asarray(pts, float)

    def _occupied_keys(self) -> set[tuple]:
        keys = set()
        Qt = self.cfg.default_Qt
        for e in self._experiments.values():
            if e.get("key"):
                keys.add(tuple(e["key"]))
            elif e.get("flows"):
                keys.add(rounded_key(e["flows"], self.cfg.round_percent, float(e.get("Qt") or Qt)))
        for p in self._pending:
            if p.get("key"):
                keys.add(tuple(p["key"]))
        return keys

    def _far_enough(self, u: np.ndarray, chosen: list[np.ndarray], occupied: np.ndarray) -> bool:
        dmin = self.cfg.min_distance
        for c in chosen:
            if np.linalg.norm(u - c) < dmin:
                return False
        if occupied.size:
            if np.min(np.linalg.norm(occupied - u[None, :], axis=1)) < dmin:
                return False
        return True

    def suggest(self, mode: str = "ihs", batch_size: int | None = None) -> pd.DataFrame:
        mode = str(mode).lower().strip()
        n = int(batch_size or self.cfg.batch_size)
        if mode == "ihs":
            rows = self._suggest_ihs(n)
        elif mode in ("bo", "bayes", "al"):
            rows = self._suggest_bo(n)
        else:
            raise ValueError(f"unknown mode {mode!r}; use 'ihs' or 'bo'")

        tag = _now_tag()
        batch_id = f"{mode}_{tag}"
        for r in rows:
            r["batch_id"] = batch_id
            r["mode"] = mode
            free = {k: float(r.get(f"w_{k}", r.get(k, 0.0))) for k in self.cfg.free}
            self._pending.append({
                "id": r["id"],
                "free": free,
                "flows": {p: float(r[p]) for p in PUMP_ORDER},
                "key": r["key"],
                "batch_id": batch_id,
            })
        self._history_batches.append({"batch_id": batch_id, "mode": mode, "n": len(rows), "ids": [r["id"] for r in rows]})
        self._persist()

        df = pd.DataFrame(rows)
        day = tag[:8]
        (self.dir / "batches" / day).mkdir(parents=True, exist_ok=True)
        out = self.dir / "batches" / day / f"{batch_id}.csv"
        df.to_csv(out, index=False)
        _log(self.dir, f"suggest mode={mode} n={len(rows)} -> {out.relative_to(self.dir)}")
        self._last_batch_df = df
        return df

    def _suggest_ihs(self, n: int) -> list[dict]:
        """Maximin IHS in free space → Qt-normalized flows; no repeats, min_distance."""
        occupied_rel = []
        for e in self._experiments.values():
            if e.get("free"):
                occupied_rel.append(e["free"])
        for p in self._pending:
            if p.get("free"):
                occupied_rel.append(p["free"])

        df = generate_ihs_relative(
            n,
            cfg=self.cfg,
            pool_size=max(4000, n * 80),
            round_unit=1.0,
            occupied_relative=occupied_rel or None,
            seed=self.cfg.random_seed,
        )
        Qt = self.cfg.default_Qt
        rows: list[dict] = []
        keys = self._occupied_keys() if not self.cfg.allow_repeats else set()
        for _, r in df.iterrows():
            free = {k: float(r[f"w_{k}"]) for k in self.cfg.free}
            flows = free_to_flows(
                free,
                asc_ratio=self.cfg.asc_ratio,
                Qt=Qt,
                round_percent=self.cfg.round_percent,
                min_nonzero_fraction=self.cfg.min_nonzero_fraction,
                export_scale=self.cfg.export_scale,
            )
            key = rounded_key(flows, self.cfg.round_percent, Qt)
            if key in keys:
                continue
            keys.add(key)
            eid = f"{r['id']}_{_now_tag()[-6:]}"
            rows.append({
                "id": eid,
                "key": list(key),
                **{f"w_{k}": free[k] for k in self.cfg.free},
                **{p: flows[p] for p in PUMP_ORDER},
            })
        if len(rows) < n:
            raise RuntimeError(f"IHS: only {len(rows)}/{n} after Qt snap / dedup")
        return rows[:n]

    def _training_xy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X unit free-space, y objective, feas mask (True=chemically ok)."""
        xs, ys, feas = [], [], []
        for e in self._experiments.values():
            if not e.get("free"):
                continue
            if e.get("gate_status") == "technical_failure":
                continue
            if e.get("objective") is None or not np.isfinite(e["objective"]):
                continue
            xs.append(flows_to_unit(e["free"], self.cfg.bounds, self.cfg.free))
            ys.append(float(e["objective"]))
            feas.append(e.get("gate_status") != "chemical_no_response")
        if not xs:
            raise RuntimeError("No valid training points for BO (ingest spectra first)")
        return np.asarray(xs, float), np.asarray(ys, float), np.asarray(feas, bool)

    def _suggest_bo(self, n: int) -> list[dict]:
        X, y, feas = self._training_xy()
        # Prefer BoTorch; fall back to sklearn uncertainty if unavailable
        try:
            return self._suggest_bo_botorch(n, X, y, feas)
        except Exception as e:
            _log(self.dir, f"BoTorch path failed ({e}); using sklearn uncertainty fallback")
            return self._suggest_bo_sklearn(n, X, y, feas)

    def _suggest_bo_sklearn(self, n: int, X, y, feas) -> list[dict]:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        # Fit on all non-technical points for objective; feasibility separately
        kernel = ConstantKernel(1.0) * Matern(nu=2.5, length_scale=np.ones(X.shape[1])) + WhiteKernel(1e-5)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=self.cfg.random_seed)
        gp.fit(X[feas], y[feas]) if feas.any() else gp.fit(X, y)

        # feasibility GP on labels 0/1
        z = feas.astype(float)
        gp_f = GaussianProcessRegressor(kernel=ConstantKernel(1.0) * Matern(nu=1.5, length_scale=np.ones(X.shape[1])), random_state=self.cfg.random_seed + 1)
        gp_f.fit(X, z)

        occupied_u = self._occupied_unit_points()
        keys = self._occupied_keys() if not self.cfg.allow_repeats else set()
        rng = np.random.default_rng(self.cfg.random_seed + 7)
        n_explore = max(1, int(round(n * self.cfg.explore_fraction)))
        chosen_u: list[np.ndarray] = []
        rows: list[dict] = []
        Qt = self.cfg.default_Qt
        y_best = float(np.max(y[feas])) if feas.any() else float(np.max(y))

        # candidate pool
        C = rng.random((max(2000, n * 200), X.shape[1]))
        mu, std = gp.predict(C, return_std=True)
        p_feas = np.clip(gp_f.predict(C), 0.0, 1.0)
        # qEI-like single-point EI * feasibility * (explore uses std)
        improvement = np.maximum(0.0, mu - y_best)
        ei = improvement
        score_exploit = ei * p_feas
        score_explore = std * p_feas

        order_explore = np.argsort(-score_explore)
        order_exploit = np.argsort(-score_exploit)

        def try_add(idx_order, need):
            for j in idx_order:
                if len(rows) >= need:
                    break
                u = C[j]
                if not self._far_enough(u, chosen_u, occupied_u):
                    continue
                free = unit_to_free(u, self.cfg.bounds, self.cfg.free)
                flows = free_to_flows(
                free,
                asc_ratio=self.cfg.asc_ratio,
                Qt=Qt,
                round_percent=self.cfg.round_percent,
                min_nonzero_fraction=self.cfg.min_nonzero_fraction,
                export_scale=self.cfg.export_scale,
            )
                key = rounded_key(flows, self.cfg.round_percent, Qt)
                if key in keys:
                    continue
                keys.add(key)
                chosen_u.append(u.copy())
                eid = f"BO{len(rows):03d}_{_now_tag()[-6:]}"
                rows.append({
                    "id": eid,
                    "key": list(key),
                    **{f"w_{k}": free[k] for k in self.cfg.free},
                    **{p: flows[p] for p in PUMP_ORDER},
                })

        try_add(order_explore, n_explore)
        try_add(order_exploit, n)
        # fill remainder with explore
        try_add(order_explore, n)
        if len(rows) < n:
            raise RuntimeError(f"BO: only {len(rows)}/{n} points after constraints")
        return rows[:n]

    def _suggest_bo_botorch(self, n: int, X, y, feas) -> list[dict]:
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.acquisition.analytic import PosteriorStandardDeviation
        from botorch.acquisition.monte_carlo import qLogExpectedImprovement
        from botorch.optim import optimize_acqf
        from botorch.sampling.normal import SobolQMCNormalSampler
        from gpytorch.mlls import ExactMarginalLogLikelihood

        Xf, yf = (X[feas], y[feas]) if feas.any() and feas.sum() >= 2 else (X, y)
        train_X = torch.tensor(Xf, dtype=torch.double)
        train_Y = torch.tensor(yf, dtype=torch.double).unsqueeze(-1)
        y_mean, y_std = train_Y.mean(), train_Y.std().clamp_min(1e-6)
        Ys = (train_Y - y_mean) / y_std
        model = SingleTaskGP(train_X, Ys)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))

        feas_model = SingleTaskGP(
            torch.tensor(X, dtype=torch.double),
            torch.tensor(feas.astype(float), dtype=torch.double).unsqueeze(-1),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(feas_model.likelihood, feas_model))

        tbounds = torch.stack([torch.zeros(X.shape[1]), torch.ones(X.shape[1])]).to(dtype=torch.double)
        best_f = float(Ys.max())
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))
        n_explore = max(1, int(round(n * self.cfg.explore_fraction)))

        occupied_u = self._occupied_unit_points()
        keys = self._occupied_keys() if not self.cfg.allow_repeats else set()
        chosen_u: list[np.ndarray] = []
        rows: list[dict] = []
        Qt = self.cfg.default_Qt

        def _append_from_u(u: np.ndarray, min_pf: float) -> bool:
            nonlocal occupied_u
            with torch.no_grad():
                pf = float(feas_model.posterior(torch.tensor(u[None, :], dtype=torch.double)).mean)
            if pf < min_pf:
                return False
            if not self._far_enough(u, chosen_u, occupied_u):
                return False
            free = unit_to_free(u, self.cfg.bounds, self.cfg.free)
            flows = free_to_flows(
                free,
                asc_ratio=self.cfg.asc_ratio,
                Qt=Qt,
                round_percent=self.cfg.round_percent,
                min_nonzero_fraction=self.cfg.min_nonzero_fraction,
                export_scale=self.cfg.export_scale,
            )
            key = rounded_key(flows, self.cfg.round_percent, Qt)
            if key in keys:
                return False
            keys.add(key)
            chosen_u.append(u.copy())
            occupied_u = np.vstack([occupied_u, u]) if occupied_u.size else u[None, :]
            eid = f"BO{len(rows):03d}_{_now_tag()[-6:]}"
            rows.append({
                "id": eid,
                "key": list(key),
                **{f"w_{k}": free[k] for k in self.cfg.free},
                **{p: flows[p] for p in PUMP_ORDER},
            })
            return True

        def _propose(target_total: int, exploit: bool) -> None:
            acqf = (
                qLogExpectedImprovement(model=model, best_f=best_f, sampler=sampler)
                if exploit
                else PosteriorStandardDeviation(model=model)
            )
            attempts = 0
            while len(rows) < target_total and attempts < max((target_total - len(rows)) * 10, 10):
                attempts += 1
                cand, _ = optimize_acqf(acqf, bounds=tbounds, q=1, num_restarts=6, raw_samples=48)
                u = cand.detach().numpy().reshape(-1)
                _append_from_u(u, min_pf=0.2 if exploit else 0.05)

        _propose(n_explore, exploit=False)
        _propose(n, exploit=True)
        _propose(n, exploit=False)
        if len(rows) < n:
            return self._suggest_bo_sklearn(n, X, y, feas)
        return rows[:n]

    # ---- export ----
    def export_batch(self, path: str | Path | None = None, *, Qt: float | None = None, time_s: float = 35.0) -> Path:
        """Write ScheduleRunner-compatible CSV from last suggest() or current pending batch."""
        Qt = float(Qt if Qt is not None else self.cfg.default_Qt)
        if hasattr(self, "_last_batch_df") and self._last_batch_df is not None:
            src = self._last_batch_df
        elif self._pending:
            src = pd.DataFrame(self._pending)
        else:
            raise RuntimeError("No batch to export; call suggest() first")

        rows = []
        meta = []
        for i, r in src.iterrows():
            free = {}
            if "free" in r and isinstance(r["free"], dict):
                free = dict(r["free"])
            else:
                free = {k: float(r[f"w_{k}"]) for k in self.cfg.free if f"w_{k}" in r}
            if free:
                flows = free_to_flows(
                free,
                asc_ratio=self.cfg.asc_ratio,
                Qt=Qt,
                round_percent=self.cfg.round_percent,
                min_nonzero_fraction=self.cfg.min_nonzero_fraction,
                export_scale=self.cfg.export_scale,
            )
            else:
                flows = {p: float(r[p]) for p in PUMP_ORDER if p in r}
            # ScheduleRunner / MF.run: pump indices 0..7 + time + index only
            idx = len(rows)
            row = {str(j): flows[PUMP_ORDER[j]] for j in range(8)}
            row["time"] = time_s
            row["index"] = idx
            rows.append(row)
            meta.append({"index": idx, "id": r.get("id", f"row{idx}"), **flows})
        df = pd.DataFrame(rows)
        cols = [str(j) for j in range(8)] + ["time", "index"]
        df = df[cols]
        if path is None:
            stamp = _now_tag()
            day = stamp[:8]
            (self.dir / "batches" / day).mkdir(parents=True, exist_ok=True)
            path = self.dir / "batches" / day / f"schedule_{stamp}.csv"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        meta_path = path.with_name(path.stem + "_meta.csv")
        pd.DataFrame(meta).to_csv(meta_path, index=False)
        _log(self.dir, f"export_batch Qt={Qt} -> {path} (+ {meta_path.name})")
        return path


def load_chemixtry_designs(path: str | Path) -> dict[str, list[float]]:
    return parse_chemixtry_designs(path)
