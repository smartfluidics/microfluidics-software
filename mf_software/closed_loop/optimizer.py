# -*- coding: utf-8 -*-
"""
Optimizer plug-in API.

Any algorithm (Bayes EI, uncertainty reduction, random, …) implements
``Optimizer`` and is swappable without touching Lab / Objective.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass
class StopCriteria:
    """
    When the campaign loop stops (algorithm-agnostic).

    - max_points: hard cap on successful observations
    - n_no_improve: stop if best y does not move by >eps for N points
      (Aligned-PCA / prescribed force this huge — they use other stops)
    - maximize: True → larger y is better; False → smaller (e.g. unc)
    - target_y: optional absolute goal on y (RecipeGen target mode)

    Algorithms may also ``request_stop()`` (unc plateau, empty queue, …).
    """

    max_points: int = 50
    max_wall_time_s: float | None = None
    n_no_improve: int = 8
    eps: float = 1e-3
    target_y: float | None = None
    target_tol: float = 1e-3
    maximize: bool = True

    def __post_init__(self):
        self.max_points = int(self.max_points)
        self.n_no_improve = int(self.n_no_improve)
        self.eps = float(self.eps)


@dataclass
class Observation:
    x: dict[str, float]
    y: float | None
    metrics: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    failed: bool = False
    t: float = field(default_factory=time.time)


@runtime_checkable
class Optimizer(Protocol):
    """Minimal contract every search algorithm must satisfy."""

    stop: StopCriteria

    def suggest(self) -> dict[str, float]:
        """Next design point: reagent/flow dict (and optional metadata keys)."""
        ...

    def observe(
        self,
        x: dict[str, float],
        y: float | None,
        *,
        metrics: dict[str, float] | None = None,
        meta: dict[str, Any] | None = None,
        failed: bool = False,
    ) -> None:
        ...

    def should_stop(self) -> bool:
        ...

    def status(self) -> dict[str, Any]:
        ...


class _BaseOptimizer:
    """Shared bookkeeping + stop logic for concrete optimizers."""

    def __init__(self, stop: StopCriteria | None = None, *, history_path: str | Path | None = None):
        self.stop = stop or StopCriteria()
        self.history: list[Observation] = []
        self._t0 = time.time()
        self._best_y: float | None = None
        self._no_improve = 0
        self._extra_stop = False
        self._extra_reason = ""
        self.history_path = Path(history_path) if history_path else None

    def request_stop(self, reason: str = "") -> None:
        self._extra_stop = True
        self._extra_reason = reason or "requested"

    def observe(
        self,
        x: dict[str, float],
        y: float | None,
        *,
        metrics: dict[str, float] | None = None,
        meta: dict[str, Any] | None = None,
        failed: bool = False,
    ) -> None:
        obs = Observation(
            x={k: float(v) for k, v in x.items() if _is_number(v)},
            y=None if y is None or (isinstance(y, float) and y != y) else float(y),
            metrics=dict(metrics or {}),
            meta=dict(meta or {}),
            failed=bool(failed),
        )
        self.history.append(obs)
        if not failed and obs.y is not None:
            self._update_best(obs.y)
        self._persist()

    def _update_best(self, y: float) -> None:
        maximize = self.stop.maximize
        if self._best_y is None:
            self._best_y = y
            self._no_improve = 0
            return
        improved = (y > self._best_y + self.stop.eps) if maximize else (y < self._best_y - self.stop.eps)
        if improved:
            self._best_y = y
            self._no_improve = 0
        else:
            self._no_improve += 1

    def should_stop(self) -> bool:
        st = self.stop
        n_ok = sum(1 for o in self.history if not o.failed and o.y is not None)
        if self._extra_stop:
            return True
        if n_ok >= st.max_points:
            return True
        if st.max_wall_time_s is not None and (time.time() - self._t0) >= st.max_wall_time_s:
            return True
        if n_ok >= 1 and self._no_improve >= st.n_no_improve:
            return True
        if st.target_y is not None and self._best_y is not None:
            if abs(self._best_y - st.target_y) <= st.target_tol:
                return True
        return False

    def status(self) -> dict[str, Any]:
        n_ok = sum(1 for o in self.history if not o.failed and o.y is not None)
        reason = []
        st = self.stop
        if self._extra_stop:
            reason.append(self._extra_reason or "extra")
        if n_ok >= st.max_points:
            reason.append("max_points")
        if st.max_wall_time_s is not None and (time.time() - self._t0) >= st.max_wall_time_s:
            reason.append("wall_time")
        if n_ok >= 1 and self._no_improve >= st.n_no_improve:
            reason.append("n_no_improve")
        if st.target_y is not None and self._best_y is not None:
            if abs(self._best_y - st.target_y) <= st.target_tol:
                reason.append("target_y")
        return {
            "n_obs": len(self.history),
            "n_ok": n_ok,
            "best_y": self._best_y,
            "no_improve": self._no_improve,
            "elapsed_s": time.time() - self._t0,
            "should_stop": self.should_stop(),
            "stop_reason": reason,
            "maximize": st.maximize,
        }

    def _persist(self) -> None:
        if self.history_path is None:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for o in self.history:
            row = {**o.x, "y": o.y, "failed": o.failed, **{f"m_{k}": v for k, v in o.metrics.items()}}
            rows.append(row)
        pd.DataFrame(rows).to_csv(self.history_path, index=False)

    def save_state(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stop": asdict(self.stop),
            "best_y": self._best_y,
            "no_improve": self._no_improve,
            "t0": self._t0,
            "history": [
                {
                    "x": o.x,
                    "y": o.y,
                    "metrics": o.metrics,
                    "meta": {k: v for k, v in o.meta.items() if _jsonable(v)},
                    "failed": o.failed,
                    "t": o.t,
                }
                for o in self.history
            ],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_state(self, path: str | Path) -> None:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        st = data.get("stop") or {}
        for k, v in st.items():
            if hasattr(self.stop, k):
                setattr(self.stop, k, v)
        self._best_y = data.get("best_y")
        self._no_improve = int(data.get("no_improve") or 0)
        self._t0 = float(data.get("t0") or time.time())
        self.history = []
        for h in data.get("history") or []:
            self.history.append(
                Observation(
                    x=dict(h.get("x") or {}),
                    y=h.get("y"),
                    metrics=dict(h.get("metrics") or {}),
                    meta=dict(h.get("meta") or {}),
                    failed=bool(h.get("failed")),
                    t=float(h.get("t") or time.time()),
                )
            )
        self._extra_stop = False
        self._extra_reason = ""
        print(f"[Optimizer] loaded state | n_hist={len(self.history)} | best_y={self._best_y}")


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _jsonable(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool, type(None), list, dict))


class RandomSearchOptimizer(_BaseOptimizer):
    """Baseline / dry-run optimizer: sample bounds uniformly (+ optional constraints via reject)."""

    def __init__(
        self,
        bounds: dict[str, tuple[float, float]],
        *,
        stop: StopCriteria | None = None,
        random_state: int = 0,
        history_path: str | Path | None = None,
    ):
        super().__init__(stop=stop, history_path=history_path)
        if not bounds:
            raise ValueError("bounds is empty")
        self.bounds = {k: (float(v[0]), float(v[1])) for k, v in bounds.items()}
        self._rng = np.random.default_rng(int(random_state))
        self.names = list(self.bounds.keys())

    def suggest(self) -> dict[str, float]:
        out = {}
        for k, (lo, hi) in self.bounds.items():
            out[k] = float(self._rng.uniform(lo, hi))
        return out


class RecipeGenOptimizer(_BaseOptimizer):
    """
    Adapter around ``helper.RecipeGen`` with the correct campaign shape:

      1) IHS warm-start pool of ``n_init`` points (queued once, run one-by-one)
      2) after the pool is measured → numpy GP-EI Bayes suggests next points
      3) until ``StopCriteria`` (n_no_improve applies only in Bayes phase)

    ``suggest()`` always returns one recipe ``{reagent: flow}``.
    """

    def __init__(
        self,
        recipe_gen,
        *,
        n_init: int = 20,
        stop: StopCriteria | None = None,
        history_path: str | Path | None = None,
        chemistry=None,
        flow_rules=None,
    ):
        st = stop or StopCriteria(maximize=not bool(getattr(recipe_gen, "minimize", True)))
        st.maximize = not bool(getattr(recipe_gen, "minimize", True))
        super().__init__(stop=st, history_path=history_path)
        self.gen = recipe_gen
        self.var_names = list(recipe_gen.var_names)
        self.n_init = max(1, int(n_init))
        self.phase: str = "ihs"  # ihs | bo
        self._ihs_queue: list[dict[str, float]] = []
        self._ihs_built = False
        self._tube_counter = 0

        # Unify FlowRules → ChemistrySpec; install into RecipeGen (real constraints)
        self.chemistry = chemistry
        self.flow_rules = flow_rules
        if self.chemistry is None and flow_rules is not None:
            from .chemistry import ChemistrySpec

            self.chemistry = ChemistrySpec.from_flow_rules(
                flow_rules,
                reagents=dict(recipe_gen.reagents),
                bounds=dict(recipe_gen.bounds),
            )
        if self.chemistry is not None and getattr(recipe_gen, "_chemistry", None) is None:
            self.chemistry.install(recipe_gen)
        if self.chemistry is not None:
            print(f"[Optimizer] chemistry: {self.chemistry.describe()}")
        elif flow_rules is not None:
            print(f"[Optimizer] flow_rules: {flow_rules.describe()}")

        # only AST-parseable constraint strings (skip ChemistrySpec ok-tag)
        self._constraint_strs = [
            raw
            for raw, _chk in getattr(recipe_gen, "_checks", [])
            if isinstance(raw, str) and not raw.startswith("[ChemistrySpec]")
        ]

    def _row_from_vector(self, xvec: np.ndarray) -> dict[str, float]:
        out = {name: float(v) for name, v in zip(self.var_names, xvec)}
        # Sampling already chemistry-feasible; only repair if check fails (numeric)
        if self.chemistry is not None and not self.chemistry.ok(out):
            out = self.chemistry.canonicalize(out)
        elif self.chemistry is None and self.flow_rules is not None:
            out = self.flow_rules.project(out)
        # synth duration: Lab stages (synthesis(...)); do not inject _synth_time
        out["_tube_index"] = float(self._tube_counter)
        self._tube_counter += 1
        out["_phase"] = self.phase
        return out

    def _existing_recipe_keys(self, results) -> set[tuple[float, ...]]:
        """Unique measured recipes (rounded) from RecipeGen results — for IHS exclude."""
        X, _y = self.gen._xy_from_results(results, drop_replays=True)
        if X is None or len(X) == 0:
            return set()
        return {tuple(np.round(x, 6)) for x in np.asarray(X, float)}

    def _ensure_ihs_pool(self) -> None:
        """
        Build the IHS warm-start queue once: ``n_init`` unique recipes covering
        the feasible space. On resume, top up only with points NOT already
        measured (never replay the LHS seed prefix).
        """
        if self._ihs_built:
            return
        # If RecipeGen already has *compatible* results (resume), skip IHS → BO
        results = self.gen._read_results()
        exclude: set[tuple[float, ...]] = set()
        if not results.empty:
            if not self.gen.results_compatible(results):
                path = getattr(self.gen, "results_path", None)
                print(
                    "[Optimizer] OLD results CSV has different reagent columns "
                    f"{list(results.columns)} ≠ {self.var_names}. "
                    "Ignoring it (fresh IHS). "
                    f"Move/rename {path} if you want a clean folder."
                )
                # archive incompatible file so it does not keep confusing resume
                try:
                    if path is not None and Path(path).exists():
                        bak = Path(path).with_suffix(
                            path.suffix + f".bak_{time.strftime('%Y%m%d_%H%M%S')}"
                        )
                        Path(path).rename(bak)
                        print(f"[Optimizer] archived incompatible results → {bak.name}")
                except Exception as e:
                    print(f"[Optimizer] could not archive old results: {e}")
                exclude = set()
            else:
                exclude = self._existing_recipe_keys(results)

        n_unique_done = len(exclude)
        if n_unique_done >= self.n_init:
            self.phase = "bo"
            self._ihs_built = True
            self._ihs_queue = []
            print(
                f"[Optimizer] resume: {n_unique_done} unique recipes "
                f"≥ n_init={self.n_init} → phase=bo"
            )
            return

        need = self.n_init - n_unique_done
        # One shot: need unique points, excluding everything already measured.
        try:
            samples = self.gen._ihs(need, exclude=exclude)
        except Exception as e:
            # Feasible space smaller than n_init — take what we can, then BO.
            print(f"[Optimizer] IHS top-up short ({e}) — trying partial pool")
            samples = None
            for k in range(need, 0, -1):
                try:
                    samples = self.gen._ihs(k, exclude=exclude)
                    print(f"[Optimizer] IHS partial: got {k}/{need} novel points")
                    break
                except Exception:
                    continue
            if samples is None or len(samples) == 0:
                self.phase = "bo"
                self._ihs_built = True
                self._ihs_queue = []
                print("[Optimizer] IHS empty after exclude — phase=bo")
                return

        self._ihs_queue = [self._row_from_vector(row) for row in samples]
        for row in self._ihs_queue:
            row["_phase"] = "ihs"
        # Guard: drop any accidental collide with exclude / within queue
        cleaned = []
        seen_q = set(exclude)
        for row in self._ihs_queue:
            key = tuple(round(float(row[n]), 6) for n in self.var_names)
            if key in seen_q:
                continue
            seen_q.add(key)
            cleaned.append(row)
        self._ihs_queue = cleaned
        self._ihs_built = True
        self.phase = "ihs"
        print(
            f"[Optimizer] IHS pool built: {len(self._ihs_queue)} unique points "
            f"(n_init={self.n_init}, already_unique={n_unique_done}, "
            f"excluded={len(exclude)})"
        )

    def suggest(self) -> dict[str, float]:
        self._ensure_ihs_pool()
        if self._ihs_queue:
            self.phase = "ihs"
            return dict(self._ihs_queue.pop(0))

        # warm-start done → Bayes
        self.phase = "bo"
        results = self.gen._read_results()
        X, y = self.gen._xy_from_results(results)
        if X is None or len(X) < 2:
            print("[Optimizer] BO requested but <2 results — sampling 1 novel IHS")
            excl = self._existing_recipe_keys(results) if results is not None else set()
            samples = self.gen._ihs(1, exclude=excl)
            row = self._row_from_vector(samples[0])
            row["_phase"] = "bo"
            return row
        samples = self._bayes_safe(1, X, y)
        # Final guard: never return an already-measured recipe as "bo"
        excl = {tuple(np.round(x, 6)) for x in np.asarray(X, float)}
        picked = np.asarray(samples[0], float)
        key = tuple(np.round(picked, 6))
        if key in excl:
            print("[Optimizer] BO suggested a seen recipe — novel fallback")
            picked = self._novel_fallback(1, X)[0]
        row = self._row_from_vector(picked)
        row["_phase"] = "bo"
        return row

    def _novel_fallback(self, n: int, X) -> np.ndarray:
        """Random feasible samples excluding already-seen recipes (never replay IHS)."""
        X = np.asarray(X, float)
        seen = {tuple(np.round(x, 6)) for x in X} if len(X) else set()
        low, high = self.gen._bounds_array()
        out: list[np.ndarray] = []
        for _ in range(max(8000, int(n) * 2000)):
            cand = self.gen._make_feasible(self.gen._rng.uniform(low, high))
            key = tuple(np.round(cand, 6))
            if key in seen:
                continue
            seen.add(key)
            out.append(np.asarray(cand, float))
            if len(out) >= int(n):
                break
        if len(out) < int(n):
            print(
                f"[Optimizer] novel fallback only got {len(out)}/{n} "
                "(feasible space nearly exhausted)"
            )
            while len(out) < int(n):
                out.append(self.gen._make_feasible(self.gen._rng.uniform(low, high)))
        return np.asarray(out[: int(n)], float)

    def _bayes_safe(self, n: int, X, y):
        """
        Run RecipeGen._bayes in a subprocess.

        Isolates rare native crashes. On failure → novel random feasible points
        (NOT raw IHS, which would replay the warm-start design).
        """
        import subprocess
        import sys
        import tempfile

        chem = self.chemistry
        chem_payload = None
        if chem is not None:
            # reagents may be a name list (multi-head) — never dict(list).
            reagents_map = chem.reagents_for_recipe_gen()
            chem_payload = {
                "reagents": dict(reagents_map),
                "total_flow": float(chem.total_flow),
                "always_on": list(chem.always_on),
                "ratios": dict(chem.ratio_map()),
                "min_fraction_if_on": float(chem.min_fraction_if_on),
                "bounds": {k: list(v) for k, v in chem.resolved_bounds().items()},
                "snap_up_near_min": bool(chem.snap_up_near_min),
            }
        payload = {
            "X": np.asarray(X, float).tolist(),
            "y": np.asarray(y, float).tolist(),
            "n": int(n),
            "var_names": list(self.var_names),
            "bounds": {k: list(v) for k, v in self.gen.bounds.items()},
            "reagents": dict(self.gen.reagents),
            "constraints": list(self._constraint_strs),
            "time": float(self.gen.time),
            "random_state": int(self.gen.random_state),
            "minimize": bool(self.gen.minimize),
            "data_dir": str(self.gen.data_dir),
            "chemistry": chem_payload,
        }
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.json"
            outp = Path(td) / "out.json"
            inp.write_text(json.dumps(payload), encoding="utf-8")
            worker = Path(__file__).resolve().parent / "_bayes_worker.py"
            cmd = [sys.executable, str(worker), str(inp), str(outp)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            except Exception as e:
                print(f"[Optimizer] BO subprocess error ({e}) — novel fallback")
                return self._novel_fallback(n, X)
            if proc.returncode != 0 or not outp.exists():
                err = (proc.stderr or proc.stdout or "")[-500:]
                print(
                    f"[Optimizer] BO crashed/failed (code={proc.returncode}) — "
                    f"novel fallback\n{err}"
                )
                return self._novel_fallback(n, X)
            data = json.loads(outp.read_text(encoding="utf-8"))
            return np.asarray(data["samples"], float)

    def observe(
        self,
        x: dict[str, float],
        y: float | None,
        *,
        metrics: dict[str, float] | None = None,
        meta: dict[str, Any] | None = None,
        failed: bool = False,
    ) -> None:
        phase = str(x.get("_phase", self.phase))
        obs = Observation(
            x={k: float(v) for k, v in x.items() if _is_number(v)},
            y=None if y is None or (isinstance(y, float) and y != y) else float(y),
            metrics=dict(metrics or {}),
            meta={**(meta or {}), "phase": phase},
            failed=bool(failed),
        )
        self.history.append(obs)

        if not failed and obs.y is not None:
            # IHS pool: track best, but do NOT increment n_no_improve
            if phase == "ihs":
                maximize = self.stop.maximize
                if self._best_y is None:
                    self._best_y = obs.y
                else:
                    improved = (
                        (obs.y > self._best_y + self.stop.eps)
                        if maximize
                        else (obs.y < self._best_y - self.stop.eps)
                    )
                    if improved:
                        self._best_y = obs.y
                self._no_improve = 0
            else:
                self._update_best(obs.y)

        self._persist()

        if failed or obs.y is None:
            return
        row = {name: float(x.get(name, 0.0)) for name in self.var_names}
        row["result"] = float(obs.y)
        row["time"] = float(x.get("_synth_time", self.gen.time))
        if "_tube_index" in x:
            row["index"] = int(x["_tube_index"])
        # Do not feed recipe replays into RecipeGen/Bayes training set.
        # points.csv + optimizer history still keep every measurement.
        existing = self.gen._read_results()
        is_replay = False
        if existing is not None and not existing.empty:
            try:
                key = tuple(round(float(row[name]), 6) for name in self.var_names)
                ex = existing[list(self.var_names)].astype(float).round(6)
                is_replay = any(
                    tuple(float(v) for v in r) == key for r in ex.to_numpy()
                )
            except Exception:
                is_replay = False
        if is_replay:
            print(
                f"[Optimizer] skip Bayes train write (replay recipe) y={obs.y:.6g}"
            )
        else:
            self.gen.add_results(pd.DataFrame([row]))
        if not self._ihs_queue and self._ihs_built:
            self.phase = "bo"

    def should_stop(self) -> bool:
        # Never stop for n_no_improve while IHS queue remains
        if self._ihs_queue:
            st = self.stop
            n_ok = sum(1 for o in self.history if not o.failed and o.y is not None)
            if self._extra_stop:
                return True
            if n_ok >= st.max_points:
                return True
            if st.max_wall_time_s is not None and (time.time() - self._t0) >= st.max_wall_time_s:
                return True
            return False
        return super().should_stop()

    def status(self) -> dict[str, Any]:
        st = super().status()
        st["phase"] = self.phase
        st["ihs_queue_left"] = len(self._ihs_queue)
        st["n_init"] = self.n_init
        st["tube_counter"] = self._tube_counter
        return st

    def save_state(self, path: str | Path) -> None:
        super().save_state(path)
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["phase"] = self.phase
        data["n_init"] = self.n_init
        data["tube_counter"] = self._tube_counter
        data["ihs_built"] = self._ihs_built
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_state(self, path: str | Path) -> None:
        super().load_state(path)
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.phase = str(data.get("phase") or self.phase)
        self._tube_counter = int(data.get("tube_counter") or 0)
        self._ihs_built = False  # rebuild queue against existing RecipeGen results
        self._ihs_queue = []
        n_ok = sum(1 for o in self.history if not o.failed and o.y is not None)
        if n_ok >= self.n_init:
            self.phase = "bo"
            self._ihs_built = True
            print(f"[Optimizer] resume → phase=bo (hist={n_ok} ≥ n_init={self.n_init})")
