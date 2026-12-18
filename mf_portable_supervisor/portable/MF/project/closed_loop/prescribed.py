# -*- coding: utf-8 -*-
"""
Optimizer that replays a fixed list of recipes (CSV → total_flow rescale).

Same ClosedLoopCampaign path as Bayes: suggest → lab.run_one → spectrum → observe.
Stops when the queue is empty (or StopCriteria.max_points).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .optimizer import StopCriteria, _BaseOptimizer
from .velocities import load_prescribed_points


class PrescribedPointsOptimizer(_BaseOptimizer):
    """Queue of pre-defined flow dicts; no IHS / no Bayes."""

    def __init__(
        self,
        points: list[dict[str, float]] | None = None,
        *,
        csv_path: str | Path | None = None,
        chemistry=None,
        total_flow: float | None = None,
        stop: StopCriteria | None = None,
        history_path: str | Path | None = None,
        synth_time: float | None = None,
    ):
        if points is None and csv_path is None:
            raise ValueError("provide points=... or csv_path=...")

        # Single source: chemistry.total_flow (override with total_flow= if needed)
        if total_flow is not None:
            tf = float(total_flow)
        elif chemistry is not None:
            tf = float(chemistry.total_flow)
        else:
            tf = 40.0

        if points is None:
            points = load_prescribed_points(csv_path, total_flow=tf)

        st = stop or StopCriteria(max_points=len(points))
        st.n_no_improve = 10**9  # replay: never stop on "no improve"
        st.max_points = max(int(st.max_points), len(points))
        super().__init__(stop=st, history_path=history_path)
        self.chemistry = chemistry
        self.total_flow = tf
        # None → Lab stages own synthesis(SYNTH_S); set only to override per-point.
        self.synth_time = None if synth_time is None else float(synth_time)
        self._queue: list[dict[str, Any]] = [dict(p) for p in points]
        self._tube_counter = 0
        self.phase = "prescribed"
        print(f"[Prescribed] queue={len(self._queue)} points @ total_flow={self.total_flow}")

    def suggest(self) -> dict[str, float]:
        if not self._queue:
            self.request_stop("prescribed queue empty")
            raise RuntimeError("prescribed queue empty")
        row = dict(self._queue.pop(0))
        if self.synth_time is not None:
            row.setdefault("_synth_time", self.synth_time)
        row.setdefault("_tube_index", float(self._tube_counter))
        self._tube_counter += 1
        row["_phase"] = "prescribed"
        return row

    def status(self) -> dict[str, Any]:
        st = super().status()
        st["phase"] = "prescribed"
        st["queue_left"] = len(self._queue)
        st["total_flow"] = self.total_flow
        return st

    def should_stop(self) -> bool:
        if not self._queue and len(self.history) > 0:
            return True
        if not self._queue and self._extra_stop:
            return True
        return super().should_stop()

    def load_state(self, path: str | Path) -> None:
        """Restore history, then drop already-finished CSV rows from the queue.

        ``save_state`` only persists history (base class). After re-running the
        Assembly A cell the queue is rebuilt as the full CSV — without this
        trim, ``camp.start(resume=True)`` would reshoot from row 0.
        """
        super().load_state(path)
        n_drop = len(self.history)
        idxs: list[int] = []
        for o in self.history:
            raw = (o.x or {}).get("_prescribed_idx")
            if raw is None:
                continue
            try:
                idxs.append(int(float(raw)))
            except (TypeError, ValueError):
                pass
        if idxs:
            n_drop = max(idxs) + 1
        n_drop = max(0, min(int(n_drop), len(self._queue)))
        if n_drop:
            self._queue = self._queue[n_drop:]
        self._tube_counter = max(self._tube_counter, n_drop)
        print(
            f"[Prescribed] resume trim | dropped={n_drop} | "
            f"queue_left={len(self._queue)}"
        )
