# -*- coding: utf-8 -*-
"""
Unified chemistry constraints for IHS / Bayes / Lab.

Unlike a post-hoc «projector», ChemistrySpec is installed into RecipeGen so
sampling only accepts feasible points. Canonicalize is used inside the
sampler (and as a tiny numeric cleanup), not to rewrite Bayes suggestions
into a different composition after the fact.

Example::

    chem = ChemistrySpec(
        reagents={"Ag": 0, "ASC": 1, "Cit": 2, "PVP": 3},
        total_flow=40.0,
        always_on=("Ag", "ASC"),
        ratios={"Ag": 1, "ASC": 1},   # 1:2 → {"Ag": 1, "ASC": 2}
        min_fraction_if_on=0.10,
        bounds={"Ag": (4, 20), "ASC": (4, 20), "Cit": (0, 20), "PVP": (0, 20)},
    )
    gen = chem.make_recipe_gen(time=60, data_dir="campaign_runs/recipe_gen")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping  # Any used by reagents wiring


@dataclass
class ChemistrySpec:
    """
    ``reagents`` — только **имена** (или legacy ``{name: pump_int}``).

    Физика голов ``(\"A\", 0)`` живёт в ``LabConfig.ports`` / ``HeadPorts``, не здесь.

        chem = ChemistrySpec(
            reagents=[\"Ag\", \"ASC\", \"KOH\", \"CTAB\"],
            total_flow=40.0,
            ...
        )
    """

    reagents: Any  # Sequence[str] | dict[str, int] (legacy name→pump)
    total_flow: float = 40.0
    always_on: tuple[str, ...] = ("Ag", "ASC")
    always_off: tuple[str, ...] = ()  # e.g. ("TEOS",) — handoff: pump present but flow=0
    ratios: Mapping[str, float] = field(default_factory=lambda: {"Ag": 1.0, "ASC": 1.0})
    min_fraction_if_on: float = 0.10
    bounds: Mapping[str, tuple[float, float]] | None = None
    # relative tolerance for equality checks (ratios / total)
    atol: float = 1e-3
    snap_up_near_min: bool = False

    def min_flow(self) -> float:
        return float(self.total_flow) * float(self.min_fraction_if_on)

    def var_names(self) -> list[str]:
        if isinstance(self.reagents, Mapping):
            return [str(k) for k in self.reagents.keys()]
        return [str(x) for x in self.reagents]

    def reagents_for_recipe_gen(self) -> dict[str, int]:
        """Name → 0..n-1 for RecipeGen (physical wiring is Lab's job)."""
        return {name: i for i, name in enumerate(self.var_names())}

    def legacy_pump_map(self) -> dict[str, int] | None:
        """Single-head ``{name: pump_int}`` if reagents is that legacy dict."""
        if not isinstance(self.reagents, Mapping):
            return None
        out: dict[str, int] = {}
        for k, v in self.reagents.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if isinstance(v, float) and not float(v).is_integer():
                return None
            out[str(k)] = int(v)
        return out

    def ratio_map(self) -> dict[str, float]:
        return {str(k): float(v) for k, v in self.ratios.items() if float(v) > 0}

    def resolved_bounds(self) -> dict[str, tuple[float, float]]:
        names = self.var_names()
        min_f = self.min_flow()
        off = set(self.always_off)
        out: dict[str, tuple[float, float]] = {}
        for n in names:
            if n in off:
                out[n] = (0.0, 0.0)
            elif self.bounds is not None and n in self.bounds:
                lo, hi = self.bounds[n]
                out[n] = (float(lo), float(hi))
            elif n in self.always_on:
                out[n] = (min_f, float(self.total_flow))
            else:
                out[n] = (0.0, float(self.total_flow))
        return out

    def constraint_exprs(self) -> list[str]:
        """Hard equality/inequality strings for RecipeGen AST checker."""
        names = self.var_names()
        exprs: list[str] = []
        exprs.append(" + ".join(names) + f" == {float(self.total_flow):g}")

        rm = self.ratio_map()
        rnames = [n for n in names if n in rm]
        if len(rnames) >= 2:
            base = rnames[0]
            wb = rm[base]
            for n in rnames[1:]:
                # base/wb == n/wn  →  base*wn - n*wb == 0
                wn = rm[n]
                exprs.append(f"{base} * {wn:g} - {n} * {wb:g} == 0")

        min_f = self.min_flow()
        for n in self.always_on:
            if n in names and min_f > 0:
                exprs.append(f"{n} >= {min_f:g}")
        for n in self.always_off:
            if n in names:
                exprs.append(f"{n} == 0")
        return exprs

    def ok(self, flows: Mapping[str, float]) -> bool:
        names = self.var_names()
        vals = {n: float(flows.get(n, 0.0)) for n in names}
        min_f = self.min_flow()
        atol = float(self.atol)

        if abs(sum(vals.values()) - float(self.total_flow)) > atol:
            return False

        for n in self.always_off:
            if n in vals and vals[n] > atol:
                return False

        for n in self.always_on:
            if n in vals and vals[n] + atol < min_f:
                return False

        rm = self.ratio_map()
        rnames = [n for n in names if n in rm]
        if len(rnames) >= 2:
            base = rnames[0]
            unit = vals[base] / rm[base] if rm[base] else 0.0
            for n in rnames[1:]:
                if abs(vals[n] - unit * rm[n]) > atol:
                    return False

        off = set(self.always_off)
        for n, v in vals.items():
            if n in self.always_on or n in off:
                continue
            if n in rm and any(a in self.always_on for a in rm):
                continue
            if v <= atol:
                continue
            if v + atol < min_f:
                return False
        return True

    def as_check(self) -> Callable[[dict], bool]:
        def _check(vals: dict) -> bool:
            return self.ok(vals)

        return _check

    def canonicalize(self, flows: Mapping[str, float]) -> dict[str, float]:
        """
        Map a raw vector onto the feasible set (used inside sampling).

        Prefer install()+reject sampling; canonicalize is the repair step
        when building feasible candidates, not a silent rewrite after Bayes.
        """
        # lazy import to keep FlowRules logic in one place during transition
        from .flow_rules import FlowRules

        rules = FlowRules(
            total_flow=self.total_flow,
            always_on=tuple(self.always_on),
            always_off=tuple(self.always_off),
            ratios=dict(self.ratio_map()),
            min_fraction_if_on=self.min_fraction_if_on,
            snap_up_near_min=self.snap_up_near_min,
        )
        return rules.project(flows)

    def install(self, gen: Any) -> None:
        """
        Attach chemistry into RecipeGen: constraints + ok-check + feasible wrap.
        After this, gen._ihs / gen._bayes only emit chemistry-feasible points.

        Idempotent: re-running install() on the same gen does NOT nest wrappers
        (nested _make_feasible was a RecursionError risk after many notebook re-runs).
        """
        from helper import _safe_constraint_ast

        names = set(gen.var_names)
        for expr in self.constraint_exprs():
            raw, check, sum_target = _safe_constraint_ast(expr, names)
            # avoid duplicates
            if any(existing == raw for existing, _ in gen._checks):
                continue
            gen._checks.append((raw, check))
            if sum_target is not None:
                parts, target = sum_target
                if set(parts) == set(gen.var_names) and getattr(gen, "_sum_eq", None) is None:
                    gen._sum_eq = (parts, float(target))

        tag = f"[ChemistrySpec] {self.describe()}"
        if not any(t == tag for t, _ in gen._checks):
            gen._checks.append((tag, self.as_check()))

        # Already wrapped for this chemistry — do not nest another _make_feasible.
        if getattr(gen, "_chemistry", None) is self and getattr(
            gen, "_chemistry_feasible_wrapped", False
        ):
            return

        chem = self
        _orig = getattr(gen, "_make_feasible_unwrapped", None) or gen._make_feasible
        gen._make_feasible_unwrapped = _orig

        def _make_feasible(x, max_tries=120):
            import numpy as np

            low, high = gen._bounds_array()
            x = np.asarray(x, float)
            # try normal RecipeGen path, then chemistry canonicalize
            try:
                cand = _orig(x, max_tries=max(8, max_tries // 4))
                d = {n: float(v) for n, v in zip(gen.var_names, cand)}
                if chem.ok(d):
                    return cand
                d2 = chem.canonicalize(d)
                cand2 = np.array([d2[n] for n in gen.var_names], float)
                if gen._ok(cand2) and chem.ok(d2):
                    return cand2
            except Exception:
                pass

            for _ in range(max_tries):
                raw = gen._rng.uniform(low, high)
                d = {n: float(v) for n, v in zip(gen.var_names, raw)}
                d2 = chem.canonicalize(d)
                cand = np.array([d2[n] for n in gen.var_names], float)
                if gen._ok(cand) and chem.ok(d2):
                    return cand
            raise RuntimeError(
                "cannot sample chemistry-feasible point; check ChemistrySpec / bounds"
            )

        gen._make_feasible = _make_feasible
        gen._chemistry = self
        gen._chemistry_feasible_wrapped = True
        print(f"[Chemistry] installed into RecipeGen: {self.describe()}")

    def make_recipe_gen(self, **kwargs):
        """Build RecipeGen with bounds/constraints from this spec and install()."""
        from helper import RecipeGen

        constraints = list(kwargs.pop("constraints", []) or [])
        constraints = list(dict.fromkeys(constraints + self.constraint_exprs()))
        gen = RecipeGen(
            reagents=self.reagents_for_recipe_gen(),
            bounds=self.resolved_bounds(),
            constraints=constraints,
            **kwargs,
        )
        self.install(gen)
        return gen

    def describe(self) -> str:
        rm = self.ratio_map()
        if rm:
            keys = list(rm.keys())
            parts = ":".join(keys)
            vals = ":".join(
                str(int(v) if float(v).is_integer() else v) for v in rm.values()
            )
            ratio_s = f"{parts}={vals}"
        else:
            ratio_s = "ratios=None"
        off = f"; always_off={list(self.always_off)}" if self.always_off else ""
        return (
            f"reagents={self.var_names()}; total={self.total_flow:g}; "
            f"always_on={list(self.always_on)}{off}; {ratio_s}; "
            f"min_if_on={100 * self.min_fraction_if_on:.0f}% ({self.min_flow():g})"
        )

    @classmethod
    def from_flow_rules(cls, rules, reagents: dict[str, int], bounds=None) -> "ChemistrySpec":
        return cls(
            reagents=dict(reagents),
            total_flow=float(rules.total_flow),
            always_on=tuple(rules.always_on),
            always_off=tuple(getattr(rules, "always_off", ()) or ()),
            ratios=dict(rules.ratio_map()),
            min_fraction_if_on=float(rules.min_fraction_if_on),
            bounds=bounds,
            snap_up_near_min=bool(getattr(rules, "snap_up_near_min", False)),
        )
