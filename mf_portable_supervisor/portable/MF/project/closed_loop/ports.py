# -*- coding: utf-8 -*-
"""
Physical wiring: logical name → (head, channel).

User writes reagent/wash names; runner fans out to MF heads.
No A/B/AB modes — nonzero flows on both heads ⇒ parallel Start.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def normalize_port(
    value: Any,
    *,
    default_head: str = "A",
) -> tuple[str, int]:
    """
    Accept:
      - int channel                  → (default_head, ch)
      - (head, ch) / [head, ch]
      - \"A3\" / \"B0\" (head letter + channel)
      - \"A:3\" / \"B.0\"
    """
    if isinstance(value, (tuple, list)) and len(value) == 2:
        head, ch = value
        return str(head).strip().upper(), int(ch)
    if isinstance(value, bool):
        raise TypeError(f"invalid port {value!r}")
    if isinstance(value, int):
        return str(default_head).strip().upper(), int(value)
    if isinstance(value, float) and float(value).is_integer():
        return str(default_head).strip().upper(), int(value)
    if isinstance(value, str):
        s = value.strip().replace(" ", "")
        if not s:
            raise ValueError("empty port string")
        # A3 / B12
        if len(s) >= 2 and s[0].isalpha() and s[1:].isdigit():
            return s[0].upper(), int(s[1:])
        for sep in (":", ".", "_"):
            if sep in s:
                a, b = s.split(sep, 1)
                if a.isalpha() and b.isdigit():
                    return a.upper(), int(b)
        if s.isdigit():
            return str(default_head).strip().upper(), int(s)
    raise TypeError(
        f"port must be int, (head, ch), or 'A3'; got {value!r}"
    )


def is_multihead_mapping(mapping: Mapping[str, Any] | None) -> bool:
    if not mapping:
        return False
    for v in mapping.values():
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return True
        if isinstance(v, str) and v.strip() and v.strip()[0].isalpha() and not v.strip().isdigit():
            # "A0" style or bare name — bare names are not ports
            s = v.strip().replace(" ", "")
            if len(s) >= 2 and s[0].isalpha() and s[1:].isdigit():
                return True
            if any(sep in s for sep in (":", ".", "_")) and s[0].isalpha():
                return True
    return False


@dataclass
class HeadPorts:
    """
    Wiring table for closed-loop / washes.

        ports = HeadPorts({
            "Ag": ("A", 0),
            "ASC": ("A", 1),
            "KOH": ("B", 0),
            "CTAB": ("B", 1),
            "W1": ("A", 5),
            "W2": ("B", 4),
        })
    """

    mapping: dict[str, tuple[str, int]] = field(default_factory=dict)
    default_head: str = "A"

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any] | None,
        *,
        default_head: str = "A",
    ) -> "HeadPorts":
        out: dict[str, tuple[str, int]] = {}
        for k, v in (mapping or {}).items():
            out[str(k)] = normalize_port(v, default_head=default_head)
        return cls(mapping=out, default_head=str(default_head).upper())

    def __contains__(self, name: object) -> bool:
        return str(name) in self.mapping

    def get(self, name: str) -> tuple[str, int]:
        key = str(name)
        if key not in self.mapping:
            raise KeyError(
                f"unknown port name {key!r}; known={sorted(self.mapping)}"
            )
        return self.mapping[key]

    def heads(self) -> list[str]:
        return sorted({h for h, _ in self.mapping.values()})

    def channels_on(self, head: str) -> list[int]:
        h = str(head).upper()
        return sorted({ch for hh, ch in self.mapping.values() if hh == h})

    def resolve_flow_key(self, key: Any) -> tuple[str, int]:
        """Resolve wash/synth flow key → (head, channel)."""
        if isinstance(key, (tuple, list)) and len(key) == 2:
            return normalize_port(key, default_head=self.default_head)
        if isinstance(key, (int, float)) and not isinstance(key, bool):
            return normalize_port(int(key), default_head=self.default_head)
        if isinstance(key, str):
            s = key.strip()
            if s in self.mapping:
                return self.mapping[s]
            # allow raw "A3"
            try:
                return normalize_port(s, default_head=self.default_head)
            except TypeError:
                raise KeyError(
                    f"unknown flow key {key!r}; known names={sorted(self.mapping)}"
                ) from None
        raise TypeError(f"bad flow key {key!r}")

    def expand_flows(
        self, flows: Mapping[Any, float] | None
    ) -> dict[str, dict[int, float]]:
        """
        → {head: {channel: speed}}.
        Missing heads omitted; zero speeds dropped.
        """
        by_head: dict[str, dict[int, float]] = {}
        for k, spd in (flows or {}).items():
            speed = float(spd)
            if abs(speed) <= 1e-15:
                continue
            head, ch = self.resolve_flow_key(k)
            by_head.setdefault(head, {})[int(ch)] = speed
        return by_head

    def merge_with_reagents(
        self, reagents: Mapping[str, Any] | None
    ) -> "HeadPorts":
        """Return new table = self + reagents wiring (reagents win on clash)."""
        merged = dict(self.mapping)
        for k, v in (reagents or {}).items():
            merged[str(k)] = normalize_port(v, default_head=self.default_head)
        return HeadPorts(mapping=merged, default_head=self.default_head)


def speeds_to_row(
    by_head: Mapping[str, Mapping[int, float]],
    *,
    heads: list[str],
    n_channels: int = 8,
) -> dict[str, float]:
    """Flat schedule columns A0..A7, B0..B7, ..."""
    row: dict[str, float] = {}
    for h in heads:
        for ch in range(int(n_channels)):
            row[f"{h}{ch}"] = float((by_head.get(h) or {}).get(ch, 0.0))
    return row


def row_to_speeds(
    row: Mapping[str, Any],
    *,
    heads: list[str],
    n_channels: int = 8,
) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for h in heads:
        m: dict[int, float] = {}
        for ch in range(int(n_channels)):
            key = f"{h}{ch}"
            if key in row:
                v = float(row.get(key) or 0.0)
                if abs(v) > 1e-15:
                    m[ch] = v
        if m:
            out[h] = m
    return out
