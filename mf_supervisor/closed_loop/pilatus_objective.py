# -*- coding: utf-8 -*-
"""
Objective: 2D X-ray detector image → scalar descriptors for the optimizer.

Metrics are computed from raw pixel data — no Tango connection needed at
evaluation time.  Only the file path is required (the image was already
saved to disk by ``PilatusDetector.on_acquire``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Built-in metric definitions
# ---------------------------------------------------------------------------

def _metric_total(img: np.ndarray) -> float:
    return float(np.sum(img))


def _metric_max(img: np.ndarray) -> float:
    return float(np.max(img))


def _metric_mean(img: np.ndarray) -> float:
    return float(np.mean(img))


def _metric_std(img: np.ndarray) -> float:
    return float(np.std(img))


def _metric_snr(img: np.ndarray) -> float:
    s = float(np.std(img))
    return float(np.mean(img)) / s if s > 0 else 0.0


def _metric_center_x(img: np.ndarray) -> float:
    """Intensity-weighted centroid column."""
    total = float(np.sum(img))
    if total <= 0:
        return float("nan")
    cols = np.arange(img.shape[1], dtype=float)
    return float(np.sum(img * cols) / total)


def _metric_center_y(img: np.ndarray) -> float:
    """Intensity-weighted centroid row."""
    total = float(np.sum(img))
    if total <= 0:
        return float("nan")
    rows = np.arange(img.shape[0], dtype=float)
    return float(np.sum(img * rows[np.newaxis].T) / total)


METRIC_FUNCS = {
    "total_intensity": _metric_total,
    "max_intensity": _metric_max,
    "mean_intensity": _metric_mean,
    "std_intensity": _metric_std,
    "snr": _metric_snr,
    "center_x": _metric_center_x,
    "center_y": _metric_center_y,
}

KNOWN_METRICS = tuple(METRIC_FUNCS.keys())


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class XrayFeatures:
    """Feature bag from one detector image."""

    path: str
    metrics: dict[str, float]
    y: float
    primary: str
    valid: bool
    reason: str = ""
    gates_ok: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "metrics": dict(self.metrics),
            "y": self.y,
            "primary": self.primary,
            "valid": self.valid,
            "gates_ok": self.gates_ok,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class XrayObjectiveConfig:
    """
    Configuration for :class:`XrayImageObjective`.

    Parameters
    ----------
    mode:
        ``"maximize"`` — y = primary metric value.
    metrics:
        Sequence of metric names to compute.
    primary:
        Which metric becomes the scalar ``y`` for the optimizer.
    maximize:
        If True, higher y is better (passed to optimizer).
    nimages:
        Number of exposures per point.  When > 1, the Pilatus detector
        acquires multiple frames automatically (``filename_NNNNN.ext``).
        The objective loads all available frames and combines them
        according to *frame_combine*.
    frame_combine:
        How to reduce multiple frames to one image for metric computation:
        - ``"last"`` — use only the last frame (default, fastest)
        - ``"average"`` — pixel-wise mean of all frames (reduces noise)
        - ``"sum"`` — pixel-wise sum (increases total signal)
    window_nm:
        Unused (compatibility with ``CampaignConfig.save()`` which reads
        ``objective.config.window_nm`` unconditionally).
    """
    mode: str = "maximize"
    metrics: Sequence[str] = (
        "total_intensity", "max_intensity", "mean_intensity",
        "std_intensity", "snr",
    )
    primary: str = "total_intensity"
    maximize: bool = True
    nimages: int = 1
    frame_combine: str = "last"
    window_nm: Any = None

    def __post_init__(self):
        mode = str(self.mode).strip().lower()
        if mode != "maximize":
            raise ValueError(f"mode must be 'maximize', got {mode!r}")
        self.mode = mode
        mets = list(self.metrics)
        bad = [m for m in mets if m not in KNOWN_METRICS]
        if bad:
            raise ValueError(f"unknown metrics {bad}; known={KNOWN_METRICS}")
        if self.primary not in mets:
            raise ValueError(
                f"primary {self.primary!r} must be in metrics {mets}"
            )
        self.metrics = tuple(mets)
        combine = str(self.frame_combine).strip().lower()
        if combine not in ("last", "average", "sum"):
            raise ValueError(
                f"frame_combine must be 'last', 'average', or 'sum', got {combine!r}"
            )
        self.frame_combine = combine


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

class XrayImageObjective:
    """
    Evaluate a 2D detector image → scalar y for the optimizer.

    No Tango, no hardware — operates purely on saved image files.
    """

    def __init__(self, config: XrayObjectiveConfig | None = None):
        self.config = config or XrayObjectiveConfig()

    def evaluate(self, image_path: str | Path) -> XrayFeatures:
        """
        Load image(s) from *image_path*, compute metrics, return features.

        When ``config.nimages > 1``, this method looks for sibling frames
        named ``path_stem_NNNNN.ext`` (the Camserver convention) and
        combines them per ``config.frame_combine``.

        Parameters
        ----------
        image_path:
            Path to a TIFF (or CBF/EDF) image saved by PilatusDetector.
            For multi-frame acquisitions, this should be the path returned
            by ``PilatusCamera.expose()`` (the last frame).  Siblings are
            discovered automatically.

        Returns
        -------
        XrayFeatures
        """
        path = Path(image_path)
        try:
            img = self._load_frames(path)
        except Exception as e:
            return XrayFeatures(
                path=str(path),
                metrics={m: float("nan") for m in self.config.metrics},
                y=float("nan"),
                primary=self.config.primary,
                valid=False,
                reason=f"load_error: {e}",
            )

        metrics: dict[str, float] = {}
        for name in self.config.metrics:
            func = METRIC_FUNCS.get(name)
            try:
                metrics[name] = func(img) if func else float("nan")
            except Exception:
                metrics[name] = float("nan")

        valid = bool(np.all(np.isfinite(list(metrics.values()))))
        y = float(metrics.get(self.config.primary, float("nan")))
        if y != y:
            valid = False

        return XrayFeatures(
            path=str(path),
            metrics=metrics,
            y=y,
            primary=self.config.primary,
            valid=valid,
        )

    # -- image loading ----------------------------------------------------

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        """Read a 2D detector image from disk.

        Supports TIFF (PIL) and CBF/EDF/IMG (fabio fallback).
        """
        if not path.is_file():
            raise FileNotFoundError(str(path))
        ext = path.suffix.lower()
        if ext in (".tif", ".tiff"):
            from PIL import Image
            return np.asarray(Image.open(path), dtype=float)
        elif ext in (".cbf", ".edf", ".img"):
            import fabio
            return fabio.open(str(path)).data.astype(float)
        else:
            try:
                from PIL import Image
                return np.asarray(Image.open(path), dtype=float)
            except Exception:
                import fabio
                return fabio.open(str(path)).data.astype(float)

    # -- multi-frame support ----------------------------------------------

    @staticmethod
    def _discover_frame_paths(path: Path, nimages: int) -> list[Path]:
        """Resolve Camserver multi-frame filenames.

        Convention:  ``path_stem_NNNNN.ext``  where NNNNN is the
        zero-padded frame index (0-based).  The *path* passed in is
        the last frame (returned by ``PilatusCamera.expose()``).

        For nimages=1, returns *path* unchanged.
        """
        if nimages <= 1:
            return [path]

        stem = path.stem  # e.g.  "exp_001_00004"
        ext = path.suffix  # e.g.  ".tif"
        parent = path.parent

        # The Camserver appends _NNNNN before the extension.
        # stem looks like:  filename_00004  for the last of 5 frames.
        # Strip the trailing _NNNNN to get the base name.
        import re as _re
        m = _re.match(r"^(.+)_(\d{5})$", stem)
        if m:
            base = m.group(1)
            frame_count = int(m.group(2)) + 1  # this was the last frame
            # nimages on detector may not match nimages in config
            # (detector could have been configured differently).
            # Use what we actually discover on disk.
        else:
            base = stem
            frame_count = nimages

        out: list[Path] = []
        for i in range(frame_count):
            candidate = parent / f"{base}_{i:05d}{ext}"
            if candidate.is_file():
                out.append(candidate)
        return out if out else [path]

    def _load_frames(self, path: Path) -> np.ndarray:
        """Load one or more frames and combine per config.

        Returns the combined image as a 2D numpy array.
        """
        n = int(self.config.nimages)
        paths = self._discover_frame_paths(path, n)

        if len(paths) == 1:
            return self._load_image(paths[0])

        # Load all available frames
        frames = []
        for fp in paths:
            try:
                frames.append(self._load_image(fp))
            except Exception:
                continue

        if not frames:
            raise FileNotFoundError(
                f"no frames found for {path} (looked for {n} frames)"
            )

        stack = np.stack(frames, axis=0)
        combine = self.config.frame_combine
        if combine == "average":
            return np.mean(stack, axis=0)
        elif combine == "sum":
            return np.sum(stack, axis=0)
        else:
            return frames[-1]

# ---------------------------------------------------------------------------
# Dual UV + SAXS objective (prescribed / simple campaigns)
# ---------------------------------------------------------------------------

@dataclass
class DualMeasureFeatures:
    """Combined UV + SAXS feature bag; ``y`` follows ``primary_source``."""

    path: str
    metrics: dict[str, float]
    y: float
    primary: str
    valid: bool
    reason: str = ""
    gates_ok: bool = True
    uvvis_path: str = ""
    saxs_path: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "metrics": dict(self.metrics),
            "y": self.y,
            "primary": self.primary,
            "valid": self.valid,
            "gates_ok": self.gates_ok,
            "reason": self.reason,
            "uvvis_path": self.uvvis_path,
            "saxs_path": self.saxs_path,
        }


class DualMeasureObjective:
    """
    Evaluate UV spectrum + SAXS image for one campaign point.

    Prefer ``evaluate_point(point)`` (used by ClosedLoopCampaign when present).
    ``evaluate(sample_path)`` falls back to primary path only.
    """

    def __init__(
        self,
        uv_objective: Any,
        saxs_objective: Any,
        *,
        primary_source: str = "ocean",
    ):
        self.uv_objective = uv_objective
        self.saxs_objective = saxs_objective
        src = str(primary_source or "ocean").strip().lower()
        if src not in ("ocean", "pilatus", "uv", "saxs"):
            raise ValueError(f"primary_source must be ocean|pilatus, got {src!r}")
        if src == "uv":
            src = "ocean"
        if src == "saxs":
            src = "pilatus"
        self.primary_source = src
        # Campaign touches objective.config.window_nm / maximize
        self.config = getattr(uv_objective, "config", None) or getattr(
            saxs_objective, "config", None
        )

    def evaluate_point(self, point: Any) -> DualMeasureFeatures:
        meta = dict(getattr(point, "meta", None) or {})
        uv_path = str(meta.get("uvvis_path") or "")
        saxs_path = str(meta.get("saxs_path") or "")
        sample = str(getattr(point, "sample_path", "") or "")
        if not uv_path and sample.lower().endswith((".txt", ".csv")):
            uv_path = sample
        if not saxs_path and sample.lower().endswith((".tif", ".tiff", ".cbf", ".edf")):
            saxs_path = sample

        uv_feats = None
        saxs_feats = None
        metrics: dict[str, float] = {}
        reasons: list[str] = []

        if uv_path:
            uv_feats = self.uv_objective.evaluate(uv_path)
            for k, v in dict(getattr(uv_feats, "metrics", None) or {}).items():
                metrics[f"uv_{k}" if not str(k).startswith("uv_") else k] = v
            metrics["uv_y"] = float(getattr(uv_feats, "y", float("nan")))
            if not getattr(uv_feats, "valid", False):
                reasons.append(f"uv:{getattr(uv_feats, 'reason', 'invalid')}")
        else:
            reasons.append("uv:missing_path")

        if saxs_path:
            saxs_feats = self.saxs_objective.evaluate(saxs_path)
            for k, v in dict(getattr(saxs_feats, "metrics", None) or {}).items():
                metrics[f"saxs_{k}" if not str(k).startswith("saxs_") else k] = v
            metrics["saxs_y"] = float(getattr(saxs_feats, "y", float("nan")))
            if not getattr(saxs_feats, "valid", False):
                reasons.append(f"saxs:{getattr(saxs_feats, 'reason', 'invalid')}")
        else:
            reasons.append("saxs:missing_path")

        if self.primary_source == "ocean":
            primary_feats = uv_feats
            primary_name = "ocean"
            path = uv_path or sample
        else:
            primary_feats = saxs_feats
            primary_name = "pilatus"
            path = saxs_path or sample

        if primary_feats is None:
            return DualMeasureFeatures(
                path=path,
                metrics=metrics,
                y=float("nan"),
                primary=primary_name,
                valid=False,
                reason="; ".join(reasons) or "primary_missing",
                uvvis_path=uv_path,
                saxs_path=saxs_path,
            )

        return DualMeasureFeatures(
            path=path,
            metrics=metrics,
            y=float(getattr(primary_feats, "y", float("nan"))),
            primary=primary_name,
            valid=bool(getattr(primary_feats, "valid", False)),
            reason=str(getattr(primary_feats, "reason", "") or ""),
            gates_ok=bool(getattr(primary_feats, "gates_ok", True)),
            uvvis_path=uv_path,
            saxs_path=saxs_path,
        )

    def evaluate(self, sample_path: str | Path) -> DualMeasureFeatures:
        """Fallback when only a path is available (primary file)."""
        class _P:
            sample_path = str(sample_path)
            meta = {}
        return self.evaluate_point(_P())
