# -*- coding: utf-8 -*-
"""
Editable chemistry / flow rules for closed-loop suggestions.

Example (Ag + ASC always on, ratio 1:1, total 40, others 0 or ≥10%):

    rules = FlowRules(
        total_flow=40.0,
        always_on=("Ag", "ASC"),
        ratios={"Ag": 1, "ASC": 1},   # 1:1; для 1:2 → {"Ag": 1, "ASC": 2}
        min_fraction_if_on=0.10,
    )
    x_fixed = rules.project({"Ag": 12, "ASC": 9, "Cit": 2, "PVP": 17})
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass
class FlowRules:
    """
    Post-process any suggested flows so lab constraints hold.

    - ``total_flow`` — сумма скоростей всех реагентов
    - ``always_on`` — всегда ≥ min_flow (обычно Ag и ASC)
    - ``ratios`` — фиксированные доли между реагентами, напр.
      ``{"Ag": 1, "ASC": 1}`` → 1:1, ``{"Ag": 1, "ASC": 2}`` → Ag:ASC = 1:2
    - ``min_fraction_if_on`` — если реагент «включён», то ≥ этой доли total
      (иначе 0). Для always_on ноль запрещён.
    - ``equal_pairs`` — устаревший алиас только для 1:1; лучше ``ratios``
    """

    total_flow: float = 40.0
    always_on: tuple[str, ...] = ("Ag", "ASC")
    always_off: tuple[str, ...] = ()  # e.g. ("TEOS",) — forced 0 (handoff)
    ratios: Mapping[str, float] = field(default_factory=lambda: {"Ag": 1.0, "ASC": 1.0})
    equal_pairs: tuple[tuple[str, str], ...] = ()
    min_fraction_if_on: float = 0.10
    # if True, values in (0, min_flow) snap to min_flow; else to 0
    snap_up_near_min: bool = False

    def min_flow(self) -> float:
        return float(self.total_flow) * float(self.min_fraction_if_on)

    def ratio_map(self) -> dict[str, float]:
        """Normalized positive ratio weights (legacy equal_pairs → 1:1)."""
        raw: dict[str, float] = {}
        if self.ratios:
            for k, v in self.ratios.items():
                fv = float(v)
                if fv > 0:
                    raw[str(k)] = fv
        for a, b in self.equal_pairs:
            raw.setdefault(str(a), 1.0)
            raw.setdefault(str(b), 1.0)
        return raw

    def _apply_ratios(self, out: dict[str, float], *, min_f: float, always: set[str]) -> None:
        """Force out[n] ∝ ratios[n] for names present in both out and ratios."""
        rm = self.ratio_map()
        names = [n for n in rm if n in out]
        if len(names) < 2:
            return
        wsum = float(sum(rm[n] for n in names))
        if wsum <= 0:
            return
        # preserve total mass of the ratio group, then redistribute by weights
        mass = float(sum(out[n] for n in names))
        if mass <= 1e-12:
            # seed from always-on floor if needed
            mass = float(sum(max(min_f, 0.0) * rm[n] for n in names if n in always))
            if mass <= 1e-12:
                mass = float(self.total_flow) * (wsum / (wsum + 1e-12)) * 0.5
        unit = mass / wsum
        for n in names:
            out[n] = unit * rm[n]
        # if any ratio member is always_on, lift unit so each always_on ≥ min_f
        lift = 0.0
        for n in names:
            if n in always and rm[n] > 0:
                need = min_f / rm[n]
                if need > unit + lift:
                    lift = need - unit
        if lift > 0:
            unit = unit + lift
            for n in names:
                out[n] = unit * rm[n]

    def project(self, flows: Mapping[str, float]) -> dict[str, float]:
        """Return a copy of flows that satisfies the rules (meta keys ``_…`` kept)."""
        meta = {k: v for k, v in flows.items() if str(k).startswith("_")}
        names = [k for k in flows.keys() if not str(k).startswith("_")]
        out = {k: max(0.0, float(flows.get(k, 0.0))) for k in names}
        if not names:
            return dict(meta)

        min_f = self.min_flow()
        always = set(self.always_on)
        off = set(self.always_off)
        ratio_names = set(self.ratio_map())

        for n in off:
            if n in out:
                out[n] = 0.0

        for _ in range(12):
            for n in off:
                if n in out:
                    out[n] = 0.0

            self._apply_ratios(out, min_f=min_f, always=always)

            for n in always:
                if n in out:
                    out[n] = max(out[n], min_f)

            self._apply_ratios(out, min_f=min_f, always=always)

            # optional: 0 or ≥ min_f (skip ratio members tied to always_on)
            for n, v in list(out.items()):
                if n in always or n in off:
                    continue
                if n in ratio_names and any(
                    (n != a and a in always) for a in ratio_names
                ):
                    continue
                if v <= 0.0:
                    out[n] = 0.0
                elif v < min_f:
                    out[n] = min_f if self.snap_up_near_min or v >= 0.5 * min_f else 0.0

            s = float(sum(out.values()))
            if s <= 1e-12:
                rm = self.ratio_map()
                for k in out:
                    out[k] = 0.0
                if rm:
                    wsum = float(sum(rm.values()))
                    for n, w in rm.items():
                        if n in out:
                            out[n] = self.total_flow * (w / wsum)
                elif always:
                    share = self.total_flow / len(always)
                    for k in out:
                        out[k] = share if k in always else 0.0
                else:
                    share = self.total_flow / max(len(out), 1)
                    for k in out:
                        out[k] = share
                break

            scale = float(self.total_flow) / s
            out = {k: v * scale for k, v in out.items()}
            self._apply_ratios(out, min_f=min_f, always=always)
            # re-scale once after ratio sync (ratios can change sum slightly)
            s2 = float(sum(out.values()))
            if s2 > 1e-12:
                scale2 = float(self.total_flow) / s2
                out = {k: v * scale2 for k, v in out.items()}
            if abs(sum(out.values()) - self.total_flow) < 1e-5:
                break

        out.update(meta)
        return out

    def describe(self) -> str:
        rm = self.ratio_map()
        if rm:
            keys = list(rm.keys())
            parts = ":".join(keys)
            vals = ":".join(str(int(v) if float(v).is_integer() else v) for v in rm.values())
            ratio_s = f"{parts}={vals}"
        else:
            ratio_s = "ratios=None"
        off = f"; always_off={list(self.always_off)}" if self.always_off else ""
        return (
            f"total={self.total_flow:g}; always_on={list(self.always_on)}{off}; "
            f"{ratio_s}; min_if_on={100 * self.min_fraction_if_on:.0f}% "
            f"({self.min_flow():g} flow units)"
        )
