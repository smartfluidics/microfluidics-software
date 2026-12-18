# -*- coding: utf-8 -*-
"""Campaign syringe usage / stock budget (mL).

Speeds in schedules are µL/s; budget is configured in mL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

_META_COLS = {
    "time",
    "t",
    "8",
    "index",
    "uvvis",
    "uvvis_file",
    "uvvis_bg",
    "acquire",
    "uv_vis",
    "bg",
    "background",
}


@dataclass
class SyringeBudget:
    """
    Cumulative dispensed volume per port name + optional hard caps (mL).

    ``budget_ml`` keys = names from ``LabConfig.ports`` (Ag, H2O, …).
    Missing key → unlimited.
    """

    used_ul: dict[str, float] = field(default_factory=dict)
    budget_ml: dict[str, float] = field(default_factory=dict)
    # (head, channel) → display name
    channel_names: dict[tuple[str, int], str] = field(default_factory=dict)
    # False until camp.start — used shows "—" in UI; fills still may be capped by budget.
    tracking: bool = False

    def set_ports(self, ports: Mapping[str, Any] | None, *, default_head: str = "A") -> None:
        from .ports import normalize_port

        self.channel_names.clear()
        for name, raw in (ports or {}).items():
            try:
                h, ch = normalize_port(raw, default_head=default_head)
            except Exception:
                continue
            key = (str(h).upper(), int(ch))
            # Prefer reagent names over wash aliases (W1/W2/…) on the same channel.
            prev = self.channel_names.get(key)
            n = str(name)
            if prev is None:
                self.channel_names[key] = n
            elif str(prev).upper().startswith("W") and not n.upper().startswith("W"):
                self.channel_names[key] = n

    def set_budget_ml(self, budget: Mapping[str, float] | None) -> None:
        """Set/replace caps. Empty / None / <=0 → unlimited (no key)."""
        self.budget_ml = {}
        for k, v in (budget or {}).items():
            if v is None or v == "":
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 0:
                self.budget_ml[str(k)] = fv

    def reset_used(self) -> None:
        self.used_ul.clear()

    def start_tracking(self) -> None:
        """Campaign began — counter starts from current used (usually 0)."""
        self.tracking = True

    def stop_tracking(self) -> None:
        self.tracking = False

    def add_ul(self, name: str, ul: float) -> None:
        if not self.tracking:
            return
        if abs(ul) < 1e-12:
            return
        key = str(name)
        self.used_ul[key] = float(self.used_ul.get(key, 0.0)) + float(ul)

    def name_for_head_pump(self, head: str, pump: int) -> str:
        key = (str(head).upper(), int(pump))
        return self.channel_names.get(key, f"{str(head).upper()}{int(pump)}")

    def remaining_ul(self, name: str) -> float | None:
        rem = self.remaining_ml(name)
        if rem is None:
            return None
        return max(0.0, float(rem) * 1000.0)

    def fill_target_ul(self, head: str, pump: int, syringe_max_ul: float) -> float:
        """
        Absolute syringe fill target (µL), capped by remaining campaign budget.

        remaining 30 mL, syringe 10 mL → 10000
        remaining 7 mL, syringe 10 mL → 7000
        no budget → syringe_max_ul
        """
        v_max = float(syringe_max_ul)
        name = self.name_for_head_pump(head, pump)
        rem_ul = self.remaining_ul(name)
        if rem_ul is None:
            return v_max
        return min(v_max, float(rem_ul))

    def clip_dose_ul(self, head: str, pump: int, want_ul: float) -> float:
        """Clip a dispense request to remaining budget (µL)."""
        want = max(0.0, float(want_ul))
        name = self.name_for_head_pump(head, pump)
        rem_ul = self.remaining_ul(name)
        if rem_ul is None:
            return want
        return min(want, float(rem_ul))

    def add_from_schedule(self, schedule: pd.DataFrame) -> dict[str, float]:
        """
        Integrate speed×time for each pump column. Returns δµL by name.
        """
        if schedule is None or len(schedule) == 0:
            return {}
        delta: dict[str, float] = {}
        time_col = None
        for c in schedule.columns:
            if str(c).lower() in ("time", "t", "8"):
                time_col = c
                break
        if time_col is None:
            return {}

        for _, row in schedule.iterrows():
            try:
                t = float(row[time_col])
            except Exception:
                continue
            if not (t > 0):
                continue
            for col, val in row.items():
                c = str(col)
                if c.lower() in _META_COLS or c == str(time_col):
                    continue
                try:
                    spd = float(val)
                except Exception:
                    continue
                if abs(spd) <= 1e-15:
                    continue
                name = self._name_for_column(c)
                ul = abs(spd) * t
                delta[name] = delta.get(name, 0.0) + ul
                self.add_ul(name, ul)
        return delta

    def _name_for_column(self, col: str) -> str:
        s = str(col).strip()
        # multi-head: A0, B3
        if len(s) >= 2 and s[0].isalpha() and s[1:].isdigit():
            key = (s[0].upper(), int(s[1:]))
            return self.channel_names.get(key, s.upper())
        # single-head numeric
        if s.isdigit():
            key = ("A", int(s))
            return self.channel_names.get(key, f"A{s}")
        return s

    def used_ml(self, name: str) -> float:
        return float(self.used_ul.get(str(name), 0.0)) / 1000.0

    def remaining_ml(self, name: str) -> float | None:
        cap = self.budget_ml.get(str(name))
        if cap is None:
            return None
        return float(cap) - self.used_ml(name)

    def exhausted(self) -> list[str]:
        out = []
        for name, cap in self.budget_ml.items():
            if self.used_ml(name) >= float(cap) - 1e-9:
                out.append(str(name))
        return sorted(out)

    def would_exceed(self, delta_ul: Mapping[str, float]) -> list[str]:
        """Names that would go over budget if delta_ul is applied."""
        hit = []
        for name, ul in (delta_ul or {}).items():
            cap = self.budget_ml.get(str(name))
            if cap is None:
                continue
            nxt = self.used_ml(name) + float(ul) / 1000.0
            if nxt > float(cap) + 1e-9:
                hit.append(str(name))
        return sorted(hit)

    def as_dict(self) -> dict[str, Any]:
        return {
            "used_ul": {k: round(v, 3) for k, v in sorted(self.used_ul.items())},
            "budget_ml": dict(self.budget_ml),
            "exhausted": self.exhausted(),
            "tracking": bool(self.tracking),
        }

    def hub_rows(self) -> list[dict[str, Any]]:
        """
        Rows for Hub UI. Missing caps / pre-campaign used → None (rendered as —).
        """
        names = sorted(set(self.channel_names.values()) | set(self.budget_ml) | set(self.used_ul))
        rows = []
        for name in names:
            cap = self.budget_ml.get(name)
            if self.tracking:
                used = self.used_ml(name)
            else:
                used = None  # counter starts with campaign
            if cap is None:
                left = None
            elif used is None:
                left = float(cap)
            else:
                left = float(cap) - float(used)
            rows.append(
                {
                    "name": name,
                    "used_ml": None if used is None else round(float(used), 3),
                    "cap_ml": None if cap is None else round(float(cap), 3),
                    "left_ml": None if left is None else round(float(left), 3),
                    "exhausted": bool(cap is not None and used is not None and used >= float(cap) - 1e-9),
                }
            )
        return rows

    def load_dict(self, data: Mapping[str, Any] | None) -> None:
        if not data:
            return
        used = data.get("used_ul") or {}
        self.used_ul = {str(k): float(v) for k, v in used.items()}
        if "budget_ml" in data and data["budget_ml"] is not None:
            self.set_budget_ml(data["budget_ml"])

    def format_block(self) -> str:
        """Compact block for status window / logs."""
        rows = self.hub_rows()
        if not rows:
            return ""
        lines = ["CAMPAIGN mL  name       used    cap    left"]
        lines.append("-" * len(lines[0]))
        for r in rows:
            used_s = "   —" if r["used_ml"] is None else f"{r['used_ml']:6.2f}"
            cap_s = "   —" if r["cap_ml"] is None else f"{r['cap_ml']:5.1f}"
            if r["left_ml"] is None:
                left_s = "   —"
            else:
                left_s = f"{r['left_ml']:6.2f}"
                if r["exhausted"]:
                    left_s += "!"
            lines.append(f"             {r['name']:<8} {used_s} {cap_s} {left_s}")
        hit = self.exhausted() if self.tracking else []
        if hit:
            lines.append(f"STOP budget: {', '.join(hit)}")
        return "\n".join(lines)
