# -*- coding: utf-8 -*-
"""Build JSON snapshots of heads / spectrum for the vitrine."""

from __future__ import annotations

import time
from typing import Any


async def head_snapshot(role: str, mf: Any) -> dict:
    """Structured pump table for one MF (uses existing status() refresh)."""
    if mf is None or not getattr(mf, "connected", False):
        return {
            "role": role,
            "connected": False,
            "com": getattr(mf, "com", None),
            "pumps": [],
            "error": "not connected",
        }
    try:
        # Refreshes coils periodically + validates Modbus path (supervised).
        text = await mf.status()
        positions = await mf.GetPositionsMF()
    except Exception as e:
        return {
            "role": role,
            "connected": bool(getattr(mf, "connected", False)),
            "com": getattr(mf, "com", None),
            "pumps": [],
            "error": str(e),
        }

    pumps = []
    dev = mf.device
    n = int(dev.pumps_count)
    for i in range(n):
        if i >= len(dev.active_syringes) or int(dev.active_syringes[i]) != 1:
            continue
        s = dev.syringes[i] if i < len(dev.syringes) else None
        if s is None:
            continue
        pos = int(positions[i]) if i < len(positions) else 0
        try:
            vnow = float(dev.convertTiksToVolume(i, pos))
        except Exception:
            vnow = 0.0
        pumps.append(
            {
                "i": i,
                "name": str(getattr(s, "Name", i)),
                "motor": "ON" if getattr(s, "MotorWork", 0) else "OFF",
                "valve": "FILL" if getattr(s, "ValveMode", 0) else "WORK",
                "vnow": round(vnow, 2),
                "vtgt": round(float(getattr(s, "VolumeWork", 0.0) or 0.0), 2),
                "speed": round(float(getattr(s, "Speed", 0.0) or 0.0), 2),
            }
        )
    return {
        "role": role,
        "connected": True,
        "com": getattr(mf, "com", None),
        "pumps": pumps,
        "text": text if isinstance(text, str) else str(text),
        "error": None,
    }


_TIFF_GLOBS = ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
_SKIP_NAME_PARTS = (
    "_background",
    "_bg",
    "_empty",
    "_buffer",
    "_dark",
    "_flat",
    "background",
    "dark",
)


def _is_sample_tiff(path: Path) -> bool:
    """True for sample frames; False for empty/buffer/dark used only in reduction."""
    name = path.stem.lower()
    if name in ("background", "dark", "flat", "empty", "buffer"):
        return False
    return not any(tag in name for tag in _SKIP_NAME_PARTS)


# 16×16 test stubs are ~1 KB. A real frame is megabytes. When both sit in the
# watch folder, the stub is newer after a unit test and the beamstop mask
# eats the whole image, so the vitrine draws an empty I(q).
_MIN_REAL_FRAME_BYTES = 8 * 1024


def latest_tiff_in_dirs(dirs: list[str | Path] | tuple[str | Path, ...]) -> Path | None:
    """Newest *sample* TIFF by mtime (skips background/dark/empty).

    If any frame is a real detector file, tiny stubs are ignored.
    A folder that contains only a stub still returns that stub.
    """
    from pathlib import Path

    found: list[tuple[float, int, Path]] = []
    seen: set[str] = set()
    for raw in dirs:
        if not raw:
            continue
        d = Path(str(raw))
        key = str(d.resolve()) if d.exists() else str(d)
        if key in seen:
            continue
        seen.add(key)
        if not d.is_dir():
            continue
        for pattern in _TIFF_GLOBS:
            try:
                it = d.glob(pattern)
            except OSError:
                continue
            for p in it:
                try:
                    if not p.is_file() or not _is_sample_tiff(p):
                        continue
                    st = p.stat()
                except OSError:
                    continue
                found.append((st.st_mtime, int(st.st_size), p))
    if not found:
        return None
    real = [row for row in found if row[1] >= _MIN_REAL_FRAME_BYTES]
    pool = real or found
    pool.sort(key=lambda row: row[0])
    return pool[-1][2]


def saxs_thumb_png_bytes(
    path: str | Path,
    *,
    max_side: int = 480,
) -> tuple[bytes, dict]:
    """Render TIFF → PNG bytes + meta. Raises on hard failures."""
    from pathlib import Path
    import io

    import numpy as np
    from PIL import Image

    p = Path(str(path))
    arr = np.asarray(Image.open(p), dtype=float)
    if arr.size == 0:
        raise ValueError("empty image")
    finite = arr[np.isfinite(arr)]
    positive = arr[np.isfinite(arr) & (arr > 0)]
    if positive.size == 0:
        if finite.size == 0:
            raise ValueError("no finite pixels")
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        intensity_scale = "linear"
    else:
        # autosaxs plot-2d: log-intensity so the beamstop halo and the weak
        # outer rings are visible on the same frame.
        logv = np.full(arr.shape, np.nan, dtype=float)
        pos = np.isfinite(arr) & (arr > 0)
        logv[pos] = np.log10(arr[pos])
        lo = float(np.percentile(logv[pos], 1))
        hi = float(np.percentile(logv[pos], 99.5))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.min(logv[pos]))
            hi = float(np.max(logv[pos]))
            if hi <= lo:
                hi = lo + 1.0
        norm = np.zeros(arr.shape, dtype=float)
        norm[pos] = np.clip((logv[pos] - lo) / (hi - lo), 0.0, 1.0)
        intensity_scale = "log10"
    gray = (255.0 * norm).astype(np.uint8)
    img = Image.fromarray(gray, mode="L")
    w, h = img.size
    side = float(max(w, h, 1))
    # Downscale large Pilatus frames; upscale tiny test/preview frames so UI sees them.
    if side > float(max_side):
        scale = float(max_side) / side
        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample)
    elif side < 128:
        scale = 256.0 / side
        resample = getattr(getattr(Image, "Resampling", Image), "NEAREST", Image.NEAREST)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), resample)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    meta = {
        "path": str(p.resolve()),
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "vmin": round(lo, 4),
        "vmax": round(hi, 4),
        "scale": intensity_scale,
        "mean": round(float(np.mean(finite)), 2),
        "mtime": float(p.stat().st_mtime),
    }
    return buf.getvalue(), meta


def _load_saxs_geometry() -> dict:
    """Read optional geometry block from pilatus_config.yml."""
    from pathlib import Path

    try:
        import yaml
    except Exception:
        return {}
    root = Path(__file__).resolve().parents[1]
    cfg_path = root / "pilatus_config.yml"
    if not cfg_path.is_file():
        return {}
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    geom = raw.get("geometry") if isinstance(raw, dict) else None
    return dict(geom) if isinstance(geom, dict) else {}


def saxs_frame_to_json(
    path: str | None,
    *,
    max_side: int = 320,
    nfs_path: str | None = None,
    status: str | None = None,
    include_b64: bool = True,
    geometry: dict | None = None,
) -> dict | None:
    """Build a Hub payload: 1D SAXS curve (primary) + small 2D thumb."""
    if not path:
        return None
    from pathlib import Path
    import base64

    from closed_loop.saxs_reduce import reduce_saxs_frame

    p = Path(str(path))
    if not p.is_file():
        return {
            "path": str(path),
            "nfs_path": nfs_path,
            "status": status or "missing",
            "error": f"file not found: {path}",
            "ts": time.time(),
        }
    geom = geometry if geometry is not None else _load_saxs_geometry()
    curve = None
    curve_err = None
    try:
        from closed_loop.saxs_reduce import find_background_path

        curve = reduce_saxs_frame(p, geometry=geom)
        # Overlay series for vitrine (matplotlib style): buffer / point / subtracted
        geom_off = dict(geom or {})
        geom_off["background_mode"] = "off"
        geom_off["subtract_background"] = False
        sample_raw = reduce_saxs_frame(p, geometry=geom_off)
        series = [
            {
                "id": "point",
                "label": "point",
                "color": "#1f77b4",
                "x": sample_raw.get("x") or [],
                "I": sample_raw.get("I") or [],
            }
        ]
        bg_path = find_background_path(p)
        if bg_path is not None and bg_path.is_file():
            buf_raw = reduce_saxs_frame(bg_path, geometry=geom_off)
            series.insert(
                0,
                {
                    "id": "buffer",
                    "label": "buffer TEOS",
                    "color": "#888888",
                    "x": buf_raw.get("x") or [],
                    "I": buf_raw.get("I") or [],
                },
            )
            if curve.get("subtract"):
                series.append(
                    {
                        "id": "subtracted",
                        "label": "subtracted",
                        "color": "#d62728",
                        "lw": 2.2,
                        "x": curve.get("x") or [],
                        "I": curve.get("I") or [],
                    }
                )
        curve["series"] = series
    except Exception as e:
        curve_err = str(e)

    png = None
    meta: dict = {"path": str(p.resolve()), "mtime": float(p.stat().st_mtime)}
    try:
        png, meta = saxs_thumb_png_bytes(p, max_side=max_side)
    except Exception as e:
        if curve is None:
            return {
                "path": str(p),
                "nfs_path": nfs_path,
                "status": status or "error",
                "error": str(e),
                "ts": time.time(),
            }

    out = {
        "path": meta.get("path", str(p.resolve())),
        "nfs_path": nfs_path,
        "status": status or "ok",
        "shape": meta.get("shape"),
        "vmin": meta.get("vmin"),
        "vmax": meta.get("vmax"),
        "mean": meta.get("mean"),
        "mtime": meta.get("mtime", time.time()),
        "thumb_url": f"/api/saxs/thumb?t={int(meta.get('mtime') or time.time())}",
        "curve": curve,
        "ts": time.time(),
        "error": curve_err,
    }
    if include_b64 and png is not None:
        out["thumb_png_b64"] = base64.b64encode(png).decode("ascii")
    if png is not None:
        out["_thumb_png"] = png  # stripped before publish to clients
    return out


def spectrum_to_json(
    preview: dict | None,
    *,
    max_points: int = 400,
    wl_min_nm: float = 200.0,
    wl_max_nm: float = 800.0,
) -> dict | None:
    if not preview:
        return None
    # preview_spectrum() returns {"error": "..."} on failure — not a spectrum.
    if preview.get("error") and preview.get("wavelengths") is None:
        return None
    import numpy as np

    wl_raw = preview.get("wavelengths")
    y_raw = preview.get("y")
    if wl_raw is None or y_raw is None:
        return None
    wl = np.asarray(wl_raw, dtype=float).reshape(-1)
    y = np.asarray(y_raw, dtype=float).reshape(-1)
    if wl.size == 0 or y.size == 0:
        return None
    n = min(wl.size, y.size)
    wl, y = wl[:n].copy(), y[:n].copy()
    # Hub plot window: wl_min_nm … wl_max_nm (default 200–800 nm)
    m = (
        np.isfinite(wl)
        & np.isfinite(y)
        & (wl >= float(wl_min_nm))
        & (wl <= float(wl_max_nm))
    )
    wl, y = wl[m], y[m]
    if wl.size == 0:
        return None
    if wl.size > max_points:
        idx = np.linspace(0, wl.size - 1, max_points).astype(int)
        wl, y = wl[idx], y[idx]
    i = int(np.nanargmax(y))
    return {
        "wl": [round(float(x), 2) for x in wl],
        "y": [round(float(v), 4) for v in y],
        "kind": str(preview.get("kind") or "preview"),
        "lmax": round(float(wl[i]), 2),
        "amax": round(float(y[i]), 4),
        "wl_min": float(wl_min_nm),
        "wl_max": float(wl_max_nm),
        "ts": time.time(),
    }
