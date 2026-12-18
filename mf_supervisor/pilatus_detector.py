# -*- coding: utf-8 -*-
"""
Pilatus 2D X-ray detector as an MF ResponseDevice.

Wraps ``pilatus.api.PilatusCamera`` — a Tango-based client for the
Pilatus3 SAXS/WAXS detector at the beamline.

IMPORTANT — blocking behaviour
-------------------------------
``PilatusCamera.expose()`` does NOT return until the exposure is complete.
For long exposures (>5 s) the ``on_acquire`` call will block for the
full duration.  This is by design — the detector hardware is I/O-bound
and the exposure time is the dominant cost per campaign point.

The MF signal chain runs ``on_acquire`` on the asyncio thread (same as
``OceanSpectrometer.on_acquire``), so the event loop is occupied during
exposure.  Campaign pause/stop signals are checked *between* points, not
during acquisition.
"""

from __future__ import annotations

import os
import shutil
import time
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from response_device import ResponseDevice

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sentinel for "no dark / no flat calibrated"
# ---------------------------------------------------------------------------
_NO_CALIB = object()


class PilatusDetector(ResponseDevice):
    """
    ResponseDevice that acquires 2D X-ray images via a Pilatus detector.

    ``on_acquire`` runs ``PilatusCamera.expose()`` in a worker thread so the
    asyncio loop (Hub / Modbus poll) stays responsive during long exposures.
    Pause/stop mid-exposure still waits for the current frame (v1 policy).

    All configurable parameters come from the YAML config dict — nothing
    is hardcoded.  The only required positional parameter is the Tango
    device name.

    Parameters
    ----------
    device_name:
        Tango device name, e.g. ``"murr/detectors/pilatus2d"``.
    config:
        Optional dict of parameters forwarded to
        ``PilatusCamera.configure(**config)`` on connect.  Accepts any
        writable device attribute (exposure_time, threshold, nimages,
        image_path, file_pattern, …).  When *None*, only the device
        name is used.

    Example
    -------
    >>> from pilatus_detector import PilatusDetector
    >>> det = PilatusDetector("murr/detectors/pilatus2d",
    ...     config={"exposure_time": 1.0, "threshold": 4500})
    >>> det.connect()
    >>> det.calibrate_dark(prompt=False)
    >>> det.calibrate_background(settle_sec=0)
    >>> path = await det.on_acquire({"row_idx": 0, "filename": "shot_001.tif"})
    """

    device_kind = "pilatus"

    def __init__(
        self,
        device_name: str,
        *,
        config: dict[str, Any] | None = None,
    ):
        self._device_name = str(device_name)
        self._cfg: dict[str, Any] = dict(config) if config else {}
        self._cam = None  # PilatusCamera — created in connect()
        self._dark: Any = _NO_CALIB
        self._flat: Any = _NO_CALIB
        self.last_status: str = "idle"
        self.last_path: Optional[str] = None  # preferred path for Hub (archive if any)
        self.last_nfs_path: Optional[str] = None
        self.last_archive_path: Optional[str] = None
        self.last_error: Optional[str] = None
        self.device_kind = "pilatus"

    # -- properties -------------------------------------------------------

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def connected(self) -> bool:
        return self._cam is not None

    @property
    def dark(self) -> Optional[np.ndarray]:
        return None if self._dark is _NO_CALIB else self._dark

    @property
    def flat(self) -> Optional[np.ndarray]:
        return None if self._flat is _NO_CALIB else self._flat

    # -- lifecycle --------------------------------------------------------

    def connect(self):
        """Create ``PilatusCamera`` and apply stored configuration.

        If ``config["tango_host"]`` is set, sets the ``TANGO_HOST``
        environment variable before creating the device proxy.

        Only attributes that actually exist on the Tango device are
        forwarded to ``configure()`` — unknown keys are silently skipped
        since different Pilatus server implementations expose different
        writable attributes.
        """
        if self._cam is not None:
            _log.info("already connected")
            return
        tango_host = self._cfg.get("tango_host")
        if tango_host:
            os.environ["TANGO_HOST"] = str(tango_host)

        from pilatus.api import PilatusCamera

        local_root = self._cfg.get("local_root")
        self._cam = PilatusCamera(
            self._device_name,
            local_root=str(local_root) if local_root else None,
        )
        # Query writable attributes from the device
        try:
            import tango

            dp = self._cam._dev if hasattr(self._cam, "_dev") else None
            if dp is not None:
                writable = {
                    a.name for a in dp.get_attribute_list()
                    if a.writable != tango.AttrWriteMode.READ
                }
            else:
                writable = set()
        except Exception:
            writable = set()

        # Local-only keys (not Tango attrs). image_path IS sent to the device
        # so camserver writes into the NFS export (/lima_data).
        skip = {
            "tango_host",
            "device_name",
            "file_pattern",
            "local_root",
            "remote_root",
            "archive_dir",
        }
        dev_cfg = {
            k: v for k, v in self._cfg.items()
            if k not in skip and (not writable or k in writable)
        }
        if dev_cfg:
            # Soft-apply: camserver may reject threshold/etc. before connect
            for name, value in list(dev_cfg.items()):
                try:
                    self._cam.configure(**{name: value})
                except Exception as e:
                    _log.warning("configure %s=%r skipped: %s", name, value, e)
                    dev_cfg.pop(name, None)
        n_skipped = len(self._cfg) - len(dev_cfg) - len(skip & set(self._cfg))
        _log.info(
            "PilatusDetector connected  device=%s  config_applied=%d  skipped=%d  local_root=%s",
            self._device_name,
            len(dev_cfg),
            n_skipped,
            local_root,
        )

    def close(self):
        """Release the camera reference."""
        self._cam = None
        self.last_status = "idle"

    # -- calibration ------------------------------------------------------

    def calibrate_dark(self, prompt: bool = False):
        """Acquire a dark-field image (shutter closed).

        Stores the 2D pixel array for later subtraction from sample images.
        This BLOCKS for ``exposure_time`` seconds — same as any acquire.

        Parameters
        ----------
        prompt:
            Ignored for Pilatus (no console input needed).  Present for
            compatibility with ``ResponseDevice`` convention.
        """
        if self._cam is None:
            raise RuntimeError("not connected — call connect() first")
        _log.info("acquiring dark (prompt=%s) ...", prompt)
        dark_path = self._cam.expose("dark")
        dark_img = self._cam.grab_image_from_file()
        if dark_img is None:
            dark_img = self._cam.grab_image()
        if dark_img is None:
            _log.warning("dark image not available from device; using zeros")
            dark_img = np.zeros((1043, 981), dtype=np.int32)
        self._dark = dark_img.astype(float)
        local = self.to_local_path(str(dark_path or "dark"))
        archived = self._archive_copy(local) if dark_path else None
        self.last_nfs_path = local if dark_path else None
        self.last_archive_path = archived
        self.last_path = (archived or local) if dark_path else None
        _log.info(
            "dark acquired  path=%s  archive=%s  shape=%s  mean=%.1f",
            local if dark_path else dark_path,
            archived,
            self._dark.shape,
            np.mean(self._dark),
        )

    def calibrate_background(
        self,
        *,
        settle_sec: float = 0.0,
        filename: str | None = None,
    ):
        """Acquire a flat-field / empty-beam image (also used per-point).

        Stores the 2D pixel array for later division from sample images.
        When *filename* is set (schedule ``saxs_bg``), the exposure is written
        to that path so each campaign point keeps its own background TIFF.

        Parameters
        ----------
        settle_sec:
            Optional delay before acquisition (for beam to stabilise).
        filename:
            Optional output path / pattern for this background shot.
        """
        if self._cam is None:
            raise RuntimeError("not connected — call connect() first")
        if settle_sec > 0:
            _log.info("settling %.1f s before flat-field ...", settle_sec)
            time.sleep(settle_sec)
        pattern = "flat"
        if filename and str(filename).strip().lower() not in ("", "nan", "none"):
            pattern = str(filename).strip()
            parent = os.path.dirname(pattern)
            if parent:
                os.makedirs(parent, exist_ok=True)
        _log.info("acquiring flat-field / saxs background ... file=%s", pattern)
        # Same shoot contract as acquire: basename → camserver /lima_data
        flat_path = self._cam.expose(Path(pattern).name)
        flat_img = self._cam.grab_image_from_file()
        if flat_img is None:
            flat_img = self._cam.grab_image()
        if flat_img is None:
            _log.warning("flat-field image not available; using ones")
            flat_img = np.ones((1043, 981), dtype=np.int32)
        self._flat = np.maximum(flat_img.astype(float), 1.0)
        local = self.to_local_path(str(flat_path or pattern))
        self.last_nfs_path = local
        self.last_path = local
        self.last_status = "done"
        try:
            self._mirror_after_expose(local, preferred=pattern)
        except Exception as e:
            _log.warning("flat-field local mirror skipped: %s", e)
        _log.info(
            "flat-field acquired  path=%s  archive=%s  shape=%s  mean=%.1f",
            local,
            self.last_archive_path,
            self._flat.shape,
            np.mean(self._flat),
        )
        return self.last_path

    # -- MF ResponseDevice signals ---------------------------------------

    def on_schedule_start(self, ctx: dict[str, Any]):
        """Lifecycle: schedule is about to start."""
        _log.debug("on_schedule_start")

    def on_row_start(self, ctx: dict[str, Any]):
        """Lifecycle: schedule row begins."""
        _log.debug("on_row_start")

    def on_row_end(self, ctx: dict[str, Any]):
        """Lifecycle: schedule row finished."""
        _log.debug("on_row_end")

    def on_schedule_end(self, ctx: dict[str, Any]):
        """Lifecycle: schedule finished."""
        _log.debug("on_schedule_end")

    def on_calibrate_dark(self, ctx: dict[str, Any]):
        """MF signal: take dark calibration."""
        force = bool(ctx.get("force", False))
        if self._dark is not _NO_CALIB and not force:
            _log.info("dark already calibrated — skip")
            return
        prompt = bool(ctx.get("prompt", False))
        self.calibrate_dark(prompt=prompt)

    def on_calibrate_background(self, ctx: dict[str, Any]):
        """MF signal: take flat-field / per-point SAXS background."""
        settle = ctx.get("settle_sec", 0.0)
        filename = None
        for key in ("filename", "saxs_file", "path", "sample_file"):
            raw = ctx.get(key)
            if raw and str(raw).strip().lower() not in ("", "nan", "none"):
                filename = str(raw).strip()
                break
        self.calibrate_background(settle_sec=float(settle or 0.0), filename=filename)

    async def on_acquire(self, ctx: dict[str, Any]) -> str:
        """Acquire one X-ray image; expose runs in a worker thread."""
        import asyncio

        return await asyncio.to_thread(self._acquire_blocking, ctx)

    def _acquire_blocking(self, ctx: dict[str, Any]) -> str:
        """
        Acquire one X-ray image and return the filepath.

        Blocks the worker thread for the full exposure time
        (``exposure_time`` seconds).

        Parameters
        ----------
        ctx:
            Context dict.  Uses ``"filename"`` / ``"saxs_file"`` / ``"row_idx"``
            to determine the output filename template.

        Returns
        -------
        str
            Absolute path to the saved image on disk.
        """
        if self._cam is None:
            raise RuntimeError("not connected — call connect() first")

        filename = self._resolve_filename(ctx)
        parent = os.path.dirname(filename)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self.last_status = "recording"
        self.last_path = filename
        self.last_error = None

        exp_time = self._cfg.get("exposure_time", 0.5)
        _log.info(
            "acquire start  exposure=%.2f s  file=%s",
            exp_time,
            filename,
        )

        try:
            # CRITICAL shoot path — do not change: camserver gets basename only and
            # writes under its own image_path (/lima_data on the detector host).
            expose_name = Path(filename).name
            raw_path = self._cam.expose(expose_name)
            local_raw = self.to_local_path(raw_path or filename)
            _log.info("exposure done  raw_path=%s  local=%s", raw_path, local_raw)

            # Optional dark/flat (pre-existing). Soft: never fail the shot on this.
            corrected_path = None
            try:
                corrected_path = self._apply_correction(local_raw)
            except Exception as e:
                _log.warning("correction skipped after expose: %s", e)

            out = self.to_local_path(corrected_path or local_raw)
            self.last_nfs_path = out
            self.last_path = out
            self.last_status = "done"

            # Best-effort local mirrors for Hub/vitrine. Must NOT raise or block shoot.
            try:
                self._mirror_after_expose(out, preferred=filename)
            except Exception as e:
                _log.warning("local mirror after expose skipped: %s", e)

            _log.info(
                "acquire done  raw=%s  last_path=%s  archive=%s",
                raw_path,
                self.last_path,
                self.last_archive_path,
            )
            return self.last_path

        except Exception as e:
            self.last_status = "error"
            self.last_error = str(e)
            _log.error("acquire error: %s", e)
            raise

    # -- internal helpers -------------------------------------------------

    def _wait_file(self, path: Path, *, tries: int = 20, delay: float = 0.05) -> bool:
        """Short poll only — never stall the beamline acquire loop."""
        for _ in range(max(1, tries)):
            if path.is_file():
                return True
            time.sleep(delay)
        return path.is_file()

    def _pull_pixels_to(self, dest: Path) -> bool:
        """Last-resort: grab frame via Tango and write a local TIFF."""
        try:
            img = None
            if self._cam is not None:
                img = self._cam.grab_image_from_file()
                if img is None:
                    img = self._cam.grab_image()
            if img is None:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._save_image(np.asarray(img), str(dest))
            _log.info("wrote TIFF from Tango pixels -> %s", dest)
            return dest.is_file()
        except Exception as e:
            _log.warning("Tango pixel pull failed: %s", e)
            return False

    def _copy_to_preferred(self, src: str | None, preferred: str | None) -> Optional[str]:
        if not src or not preferred:
            return None
        src_p, dst_p = Path(src), Path(preferred)
        try:
            if not src_p.is_file():
                return None
            if src_p.resolve() == dst_p.resolve():
                return str(dst_p.resolve())
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_p), str(dst_p))
            _log.info("copied SAXS to Lab path -> %s", dst_p)
            return str(dst_p.resolve())
        except Exception as e:
            _log.warning("copy to preferred failed (%s -> %s): %s", src, preferred, e)
            return None

    def _archive_copy(self, src: str) -> Optional[str]:
        """Copy TIFF to durable local archive (best-effort)."""
        if not src:
            return None
        src_p = Path(src)
        archive = self._cfg.get("archive_dir") or "scans/saxs_archive"
        dest_dir = Path(str(archive))
        if not dest_dir.is_absolute():
            dest_dir = Path(__file__).resolve().parent / dest_dir
        dest = dest_dir / src_p.name
        if not self._wait_file(src_p):
            if self._pull_pixels_to(dest):
                return str(dest.resolve())
            _log.warning("archive skip: source missing %s", src)
            return None
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_p), str(dest))
            _log.info("archived SAXS -> %s", dest)
            return str(dest.resolve())
        except Exception as e:
            _log.warning("archive copy failed (%s): %s", src, e)
            return None

    def _mirror_after_expose(self, out: str, *, preferred: str | None) -> None:
        """
        After a successful camserver expose, optionally mirror files for Hub.

        Never raises. Does not change camserver /lima_data write behaviour.
        Prefer order for last_path: Lab preferred path → archive → NFS/out.
        """
        archived = self._archive_copy(out)
        self.last_archive_path = archived
        preferred_path = self._copy_to_preferred(archived or out, preferred)
        if preferred_path:
            self.last_path = preferred_path
            return
        if archived:
            self.last_path = archived
            return
        # NFS down and no archive: try Tango pull into preferred Lab path
        if preferred:
            dest = Path(preferred)
            if self._pull_pixels_to(dest):
                self.last_path = str(dest.resolve())
                # also stash in archive under same basename
                try:
                    arch = self._archive_copy(self.last_path)
                    if arch:
                        self.last_archive_path = arch
                except Exception:
                    pass

    def to_local_path(self, path: str) -> str:
        """Map detector/NFS server path (/lima_data/...) to local Windows path."""
        if not path:
            return path
        raw = str(path).replace("/", "\\") if os.name == "nt" else str(path)
        remote = str(self._cfg.get("remote_root") or "/lima_data").rstrip("/\\")
        local = str(self._cfg.get("local_root") or "").rstrip("/\\")
        # Normalize remote as POSIX for prefix match on device paths
        posix = str(path).replace("\\", "/")
        remote_posix = remote.replace("\\", "/")
        if local and (posix == remote_posix or posix.startswith(remote_posix + "/")):
            rel = posix[len(remote_posix):].lstrip("/")
            return str(Path(local) / rel) if rel else local
        if os.path.isabs(path) and os.name == "nt" and path.startswith("/"):
            # Absolute Linux path without configured remap — best effort under local_root
            if local:
                return str(Path(local) / Path(path).name)
        return str(Path(path))

    def _resolve_filename(self, ctx: dict[str, Any]) -> str:
        """Resolve output filename from context or config template.

        Returns the **local** Windows path (under local_root / lima_data).
        The detector still writes via its Linux ``image_path`` on NFS.
        """
        # Direct filename in context takes priority
        for key in ("filename", "saxs_file", "uvvis_file", "path", "sample_file"):
            raw = ctx.get(key)
            if raw and str(raw).strip().lower() not in ("", "nan", "none"):
                return self.to_local_path(str(raw).strip())
        # Build from template + row_idx under local NFS mount
        row_idx = ctx.get("row_idx", 0)
        try:
            row_num = int(row_idx) + 1
        except (TypeError, ValueError):
            row_num = 0
        template = self._cfg.get("file_pattern", "exp_{row:03d}.tif")
        name = template.format(row=row_num, row_idx=row_idx)
        img_dir = self._cfg.get("local_root") or self._cfg.get("image_path") or "scans/pilatus"
        return self.to_local_path(str(Path(str(img_dir)) / name))

    def _apply_correction(self, raw_path: str) -> Optional[str]:
        """Apply dark subtraction and flat-field division.

        Returns path to corrected image, or *None* if no correction
        was applied (no calibration data).
        """
        if self._dark is _NO_CALIB and self._flat is _NO_CALIB:
            return None
        try:
            img = self._cam.grab_image_from_file()
            if img is None:
                img = self._cam.grab_image()
            if img is None:
                return None
            corrected = img.astype(float)
            if self._dark is not _NO_CALIB:
                corrected -= self._dark
            if self._flat is not _NO_CALIB:
                corrected = np.divide(
                    corrected, self._flat,
                    out=np.zeros_like(corrected),
                    where=self._flat > 0,
                )
            corrected = np.clip(corrected, 0, None)
            corrected_path = raw_path.replace(".tif", "_corrected.tif")
            self._save_image(corrected.astype(np.int32), corrected_path)
            return corrected_path
        except Exception as e:
            _log.warning("correction failed (%s); returning raw path", e)
            return None

    @staticmethod
    def _save_image(data: np.ndarray, path: str):
        """Save a 2D numpy array as a TIFF file using PIL."""
        from PIL import Image
        Image.fromarray(data).save(path)
        _log.debug("saved corrected image  path=%s  shape=%s", path, data.shape)