# -*- coding: utf-8 -*-
"""Abstract response devices that MF can signal during a run."""

from __future__ import annotations

from abc import ABC
from typing import Any


class ResponseDevice(ABC):
    """
    Peripheral attached to MF. MF emits named signals; devices react.

    Calibration is never inferred from pump rows — MF (or the notebook)
    calls an explicit calibrate_* signal when it is time.
    """

    def on_schedule_start(self, ctx: dict[str, Any]):
        """Lifecycle: schedule is about to start."""

    def on_row_start(self, ctx: dict[str, Any]):
        """Lifecycle: schedule row begins."""

    def on_row_end(self, ctx: dict[str, Any]):
        """Lifecycle: schedule row finished."""

    def on_schedule_end(self, ctx: dict[str, Any]):
        """Lifecycle: schedule finished."""

    def on_calibrate_dark(self, ctx: dict[str, Any]):
        """Explicit MF signal: take dark calibration now."""

    def on_calibrate_background(self, ctx: dict[str, Any]):
        """Explicit MF signal: take solvent/blank background now."""

    def on_acquire(self, ctx: dict[str, Any]):
        """
        Explicit MF signal: run one acquire session with device settings
        and return only when recording has finished (done / stopped / error).
        """
