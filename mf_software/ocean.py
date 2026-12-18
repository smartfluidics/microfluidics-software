# -*- coding: utf-8 -*-
"""Ocean Optics UV-Vis spectrometer as an MF ResponseDevice (seabreeze)."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np

from response_device import ResponseDevice


def _fmt_comma(value, decimals=3) -> str:
    return f"{float(value):.{decimals}f}".replace(".", ",")


def _truthy(val) -> bool:
    if val is None:
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        if isinstance(val, float) and not np.isfinite(val):
            return False
        return abs(float(val)) > 1e-12
    s = str(val).strip().lower()
    if s in ("", "nan", "none", "0", "false", "no", "off"):
        return False
    if s in ("1", "true", "yes", "on", "y"):
        return True
    try:
        return abs(float(s.replace(",", "."))) > 1e-12
    except ValueError:
        return False


class OceanSpectrometer(ResponseDevice):
    """
    UV-Vis response device.

    Calibration (explicit MF signals):
      await mf.signal_calibrate("dark")
      await mf.signal_calibrate("background")

    Acquire (explicit MF signal / schedule uvvis=1):
      Settings live on this object (mode, n_scans / duration_sec, …).
      await mf.signal_acquire(...) runs one full session and returns only when done.

    Solvent blank:
      Prefer schedule uvvis_bg=1 right after wash (not refresh on acquire).
      Default refresh_background=False so sample is not used as blank.
    """

    device_kind = "ocean"

    def __init__(
        self,
        *,
        integration_time_us: int = 5000,
        spectrometer=None,
        correct_dark_counts: bool = False,
        correct_nonlinearity: bool = True,
        background_settle_sec: float = 2.0,
        save_dir: Optional[str] = None,
        prompt_dark: bool = False,  # True → input() waits for Enter (freezes Jupyter)
        acquire_mode: str = "n_scans",
        n_scans: int = 256,
        duration_sec: float = 20.0,
        refresh_background: bool = False,
        file_template: str = "scans/acq_{row}.txt",
        usb_isolation: bool | None = None,
    ):
        self.device_kind = "ocean"
        self.integration_time_us = int(integration_time_us)
        self.correct_dark_counts = bool(correct_dark_counts)
        self.correct_nonlinearity = bool(correct_nonlinearity)
        self.background_settle_sec = float(background_settle_sec)
        self.save_dir = save_dir
        self.prompt_dark = bool(prompt_dark)

        mode = str(acquire_mode).strip().lower()
        if mode not in ("n_scans", "duration"):
            raise ValueError("acquire_mode must be 'n_scans' or 'duration'")
        self.acquire_mode = mode
        self.n_scans = int(n_scans)
        self.duration_sec = float(duration_sec)
        self.refresh_background = bool(refresh_background)
        self.file_template = str(file_template)
        self._mf = None  # set via bind_mf / MF.attach — pause status around USB/tuner
        # Default ON for Windows when using real USB (no injected spectrometer):
        # seabreeze in THIS process + Tk status = kernel death. Blank/acquire then
        # run in ocean_usb_worker.py so status can keep monitoring pumps.
        if usb_isolation is None:
            usb_isolation = (os.name == "nt") and (spectrometer is None)
        self.usb_isolation = bool(usb_isolation)

        self._spec = spectrometer
        self.wavelengths: Optional[np.ndarray] = None
        self.dark: Optional[np.ndarray] = None
        self.background: Optional[np.ndarray] = None

        # acquire status (for MF / logs)
        self.last_status: str = "idle"  # idle | recording | done | stopped | error
        self.frames_written: int = 0
        self.last_path: Optional[str] = None
        self.last_background_path: Optional[str] = None
        self.last_error: Optional[str] = None
        # Serialize ALL USB I/O — cseabreeze is not thread-safe (Jupyter kernel crash).
        self._io_lock = threading.RLock()
        self._acquire_lock = threading.Lock()

        # legacy continuous writing (notebook)
        self._writing = False
        self._write_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # MF status-window guard (Tk status + Ocean USB kills Jupyter on this PC)
    # ------------------------------------------------------------------

    def bind_mf(self, mf) -> "OceanSpectrometer":
        """Remember MF so sync USB / tuner can pause or close the status window."""
        self._mf = mf
        return self

    def _pause_mf_status_sync(self) -> None:
        mf = self._mf
        pause = getattr(mf, "pause_for_ocean_sync", None) if mf is not None else None
        if callable(pause):
            pause()
            return
        pause2 = getattr(mf, "pause_status_poll", None) if mf is not None else None
        if callable(pause2):
            pause2(True, hard=True)

    def _resume_mf_status_sync(self) -> None:
        mf = self._mf
        resume = getattr(mf, "resume_after_ocean_sync", None) if mf is not None else None
        if callable(resume):
            resume()
            return
        pause2 = getattr(mf, "pause_status_poll", None) if mf is not None else None
        if callable(pause2):
            pause2(False)

    # ------------------------------------------------------------------
    # Hardware
    # ------------------------------------------------------------------

    @staticmethod
    def _windows_ocean_pnp_hint() -> str:
        """Best-effort Windows PnP status for Ocean Optics (VID 2457)."""
        if os.name != "nt":
            return ""
        try:
            import subprocess

            ps = (
                "Get-PnpDevice | Where-Object { $_.InstanceId -match 'VID_2457' } | "
                "ForEach-Object { '{0}|{1}|{2}' -f $_.Status, $_.FriendlyName, $_.InstanceId }"
            )
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-Command",
                    ps,
                ],
                text=True,
                timeout=12,
                stderr=subprocess.DEVNULL,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if not lines:
                return "Windows PnP: no VID_2457 entry (Ocean not enumerated)."
            return "Windows PnP Ocean: " + " ; ".join(lines)
        except Exception as ex:
            return f"Windows PnP check failed: {ex!r}"

    def _open_hardware(self):
        """Open seabreeze handle (keeps it). Used by connect / _ensure_spec."""
        with self._io_lock:
            if self._spec is None:
                from seabreeze.spectrometers import Spectrometer, list_devices

                try:
                    self._spec = Spectrometer.from_first_available()
                except Exception as e:
                    # seabreeze uses the same message for "none plugged" and
                    # "all handles busy" — diagnose which one.
                    try:
                        devs = list(list_devices())
                    except Exception:
                        devs = []
                    if not devs:
                        pnp = self._windows_ocean_pnp_hint()
                        raise RuntimeError(
                            "Ocean USB not visible to seabreeze (0 devices). "
                            "This is NOT a Python bug when Windows shows the "
                            "device as Disconnected/Unknown — reseat the USB cable "
                            "(prefer a direct motherboard port, not a flaky hub), "
                            "wait until Device Manager shows OceanFX = OK, then "
                            "Kernel Restart and ocean.connect() again. "
                            f"{pnp} ({e})"
                        ) from e
                    busy = [
                        f"{getattr(d, 'model', '?')}:{getattr(d, 'serial_number', '?')}"
                        for d in devs
                        if bool(getattr(d, "is_open", False))
                    ]
                    free = [
                        f"{getattr(d, 'model', '?')}:{getattr(d, 'serial_number', '?')}"
                        for d in devs
                        if not bool(getattr(d, "is_open", False))
                    ]
                    raise RuntimeError(
                        "Ocean seabreeze open failed. "
                        f"seen={len(devs)} busy={busy or '—'} free={free or '—'}. "
                        "If busy: ocean.close(), stop status spectrum, kill leftover "
                        "ocean_usb_worker / Kernel Restart. "
                        f"({e})"
                    ) from e
            self._spec.integration_time_micros(self.integration_time_us)
            self.wavelengths = np.asarray(self._spec.wavelengths(), dtype=float)
            return self._spec

    def connect(self):
        # Drop any stale handle in THIS object before reopen.
        try:
            self.close()
        except Exception:
            pass
        self._open_hardware()
        print(
            f"[Ocean] connected | integration={self.integration_time_us} µs | "
            f"pixels={len(self.wavelengths)}"
        )
        # usb_isolation: blank/acquire/preview/dark run in a child process — free
        # USB so the worker can open the device (else "No unopened device").
        # Do NOT put this release inside _ensure_spec (that broke dark capture).
        if self.usb_isolation:
            try:
                self.close()
                print("[Ocean] USB released for isolation (blank/acquire/preview/dark)")
            except Exception:
                pass
        return self

    def integration_limits_us(self) -> tuple[int, int]:
        """Hardware min/max integration time in microseconds."""
        with self._io_lock:
            spec = self._ensure_spec()
            lim = spec.integration_time_micros_limits
            # seabreeze: property (tuple) on some builds, method on others
            if callable(lim):
                lim = lim()
            lo, hi = int(lim[0]), int(lim[1])
            if lo > hi:
                lo, hi = hi, lo
            return lo, hi

    def max_intensity(self) -> float:
        with self._io_lock:
            spec = self._ensure_spec()
            val = spec.max_intensity
            if callable(val):
                val = val()
            return float(val)

    def set_integration_time_us(self, us: int) -> int:
        """Clamp and apply integration time. Returns the value actually set."""
        lo, hi = self.integration_limits_us()
        us = int(max(lo, min(hi, int(us))))
        with self._io_lock:
            self.integration_time_us = us
            self._ensure_spec().integration_time_micros(us)
        return us

    def auto_integration_time(
        self,
        *,
        target_frac: float = 0.85,
        tol_frac: float = 0.05,
        max_iters: int = 12,
    ) -> int:
        """
        Pick integration so peak intensity ≈ target_frac * max_intensity
        (OceanView-style). Uses solvent/light currently in the cell.
        """
        lo, hi = self.integration_limits_us()
        ceiling = self.max_intensity()
        target = float(target_frac) * ceiling
        band_lo = (float(target_frac) - float(tol_frac)) * ceiling
        band_hi = (float(target_frac) + float(tol_frac)) * ceiling
        us = int(self.integration_time_us)
        us = self.set_integration_time_us(us)

        for _ in range(int(max_iters)):
            peak = float(np.max(self._capture_raw()))
            if band_lo <= peak <= band_hi:
                print(
                    f"[Ocean] auto integration={us} µs | peak={peak:.0f} "
                    f"({100.0 * peak / ceiling:.0f}% of max={ceiling:.0f})"
                )
                return us
            if peak <= 1e-6:
                us = min(hi, max(us * 2, us + 1000))
            else:
                scale = target / peak
                us = int(us * scale)
            us = self.set_integration_time_us(us)
            # if saturated hard, cut faster next loop via clamp already done

        peak = float(np.max(self._capture_raw()))
        print(
            f"[Ocean] auto integration stop | {us} µs | peak={peak:.0f} "
            f"({100.0 * peak / max(ceiling, 1.0):.0f}% of max)"
        )
        return us

    def open_integration_tuner(
        self,
        *,
        target_frac: float = 0.85,
        poll_ms: int = 50,
        mf=None,
        close_status: bool = True,
    ):
        """
        Tk window: live intensity spectrum vs integration time.

        Blocking on the calling thread (Jupyter cell) until Close —
        background-thread Tk + seabreeze was unreliable on this PC.

        **Do not keep MF status window open** — two Tk roots on this Windows
        PC hard-kill the Jupyter kernel. By default this closes the bound
        MF status window first; reopen after with ``mf.open_status_window(force=True)``.

        - slider changes integration (applied immediately)
        - red band = saturation / target ceiling (target_frac * max_intensity)
        - Auto ≈ OceanView auto-integration
        - Apply keeps current integration_time_us; Close dismisses
        """
        import tkinter as tk
        from tkinter import ttk

        if mf is not None:
            self.bind_mf(mf)
        bound = self._mf
        if bound is not None and close_status:
            open_fn = getattr(bound, "status_window_open", None)
            if callable(open_fn) and open_fn():
                print(
                    "[Ocean] closing MF status window before integration tuner "
                    "(dual Tk unsafe on this PC). Reopen after: "
                    "mf.open_status_window(force=True)"
                )
                close = getattr(bound, "close_status_window", None)
                if callable(close):
                    close()
                    time.sleep(0.35)
        elif bound is None:
            print(
                "[Ocean] tip: pass mf=... or mf.attach(response_devices=[ocean]) "
                "so the tuner can auto-close the status window"
            )

        self._ensure_spec()
        lo, hi = self.integration_limits_us()
        ceiling = self.max_intensity()
        sat_level = float(target_frac) * ceiling
        wl = np.asarray(
            self.wavelengths
            if self.wavelengths is not None
            else self._ensure_spec().wavelengths(),
            dtype=float,
        )

        root = tk.Tk()
        root.title("Ocean — integration time")
        root.geometry("900x520")

        status = tk.StringVar(value="")
        us_var = tk.IntVar(value=int(self.integration_time_us))

        def _orphan_tuner_vars() -> None:
            # Avoid Variable.__del__ → "main thread is not in main loop" in Jupyter.
            for v in (status, us_var):
                try:
                    v._tk = None  # type: ignore[attr-defined]
                except Exception:
                    pass

        top = ttk.Frame(root, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Integration time (µs)").pack(side=tk.LEFT)
        scale = tk.Scale(
            top,
            from_=lo,
            to=hi,
            orient=tk.HORIZONTAL,
            variable=us_var,
            length=520,
            resolution=max(1, (hi - lo) // 1000),
            command=lambda _v: None,
        )
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        canvas = tk.Canvas(root, background="#1a1a1a", highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        bottom = ttk.Frame(root, padding=8)
        bottom.pack(fill=tk.X)
        ttk.Label(bottom, textvariable=status).pack(side=tk.LEFT)
        btns = ttk.Frame(bottom)
        btns.pack(side=tk.RIGHT)

        state = {"stop": False, "pending_us": int(self.integration_time_us)}

        def _apply_slider(_event=None):
            state["pending_us"] = int(us_var.get())

        scale.bind("<ButtonRelease-1>", _apply_slider)
        scale.bind("<KeyRelease>", _apply_slider)

        def _draw(intensities: np.ndarray):
            canvas.delete("all")
            w = max(int(canvas.winfo_width()), 100)
            h = max(int(canvas.winfo_height()), 100)
            pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 36
            plot_w = w - pad_l - pad_r
            plot_h = h - pad_t - pad_b
            y_max = max(ceiling * 1.05, float(np.max(intensities)) * 1.1, 1.0)

            y_sat = pad_t + plot_h * (1.0 - sat_level / y_max)
            canvas.create_rectangle(
                pad_l, pad_t, pad_l + plot_w, y_sat,
                fill="#5a1010", outline="",
            )
            canvas.create_line(
                pad_l, y_sat, pad_l + plot_w, y_sat,
                fill="#ff5555", width=2, dash=(6, 4),
            )
            canvas.create_text(
                pad_l + 4, y_sat + 2,
                anchor="nw",
                fill="#ff8888",
                text=f"sat {target_frac:.0%} · {sat_level:.0f}",
                font=("Segoe UI", 9),
            )

            n = len(intensities)
            if n < 2:
                return
            xs = np.linspace(pad_l, pad_l + plot_w, n)
            ys = pad_t + plot_h * (1.0 - np.asarray(intensities, dtype=float) / y_max)
            pts = []
            for x, y in zip(xs, ys):
                pts.extend((float(x), float(y)))
            canvas.create_line(*pts, fill="#6ecbff", width=1)

            canvas.create_text(
                pad_l, h - 8, anchor="sw", fill="#cccccc",
                text=f"{wl[0]:.0f} nm", font=("Segoe UI", 9),
            )
            canvas.create_text(
                pad_l + plot_w, h - 8, anchor="se", fill="#cccccc",
                text=f"{wl[-1]:.0f} nm", font=("Segoe UI", 9),
            )
            canvas.create_text(
                8, pad_t, anchor="nw", fill="#aaaaaa",
                text=f"{y_max:.0f}", font=("Segoe UI", 8),
            )

        def _tick():
            if state["stop"]:
                return
            try:
                want = int(state["pending_us"])
                if want != int(self.integration_time_us):
                    self.set_integration_time_us(want)
                    us_var.set(int(self.integration_time_us))
                intens = self._capture_raw()
                peak = float(np.max(intens))
                _draw(intens)
                pct = 100.0 * peak / max(ceiling, 1.0)
                status.set(
                    f"integration={self.integration_time_us} µs | "
                    f"peak={peak:.0f} ({pct:.0f}% of max {ceiling:.0f})"
                )
            except Exception as e:
                status.set(f"error: {e}")
            if not state["stop"]:
                root.after(max(20, int(poll_ms)), _tick)

        def _auto():
            try:
                us = self.auto_integration_time(target_frac=target_frac)
                us_var.set(us)
                state["pending_us"] = us
            except Exception as e:
                status.set(f"auto error: {e}")

        def _close(apply: bool):
            state["stop"] = True
            if apply:
                print(
                    f"[Ocean] tuner apply | "
                    f"integration={self.integration_time_us} µs"
                )
            try:
                root.destroy()
            except Exception:
                pass
            _orphan_tuner_vars()

        ttk.Button(btns, text="Auto", command=_auto).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            btns, text="Apply & Close", command=lambda: _close(True)
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            btns, text="Close", command=lambda: _close(False)
        ).pack(side=tk.LEFT, padx=4)

        root.protocol("WM_DELETE_WINDOW", lambda: _close(True))
        root.after(100, _tick)
        try:
            root.mainloop()
        finally:
            _orphan_tuner_vars()
            # Tuner is its own Tk root — status was closed; remind reopen path.
            if bound is not None:
                print(
                    "[Ocean] tuner closed — if needed: mf.open_status_window(force=True)"
                )
        return int(self.integration_time_us)

    def close(self) -> None:
        """
        Release the USB spectrometer handle.

        Safe to call before long idle / end of session. Calibration arrays
        (wavelengths / dark / background) stay in memory for plotting.
        Re-open later with connect().
        """
        with self._io_lock:
            spec = self._spec
            self._spec = None
            if spec is None:
                return
            try:
                close_fn = getattr(spec, "close", None)
                if callable(close_fn):
                    close_fn()
                else:
                    # seabreeze Spectrometer: underlying device has .close()
                    device = getattr(spec, "_device", None) or getattr(spec, "device", None)
                    if device is not None:
                        close_dev = getattr(device, "close", None)
                        if callable(close_dev):
                            close_dev()
            except Exception as e:
                print(f"[Ocean] close warning: {e}")
            print("[Ocean] disconnected (USB handle released)")

    def __enter__(self):
        return self.connect()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def snapshot_calibration(self) -> dict[str, np.ndarray]:
        """Copy arrays safe to plot after close() (or while open — prefer after)."""
        out: dict[str, np.ndarray] = {}
        if self.wavelengths is not None:
            out["wavelengths"] = np.asarray(self.wavelengths, dtype=float).copy()
        if self.dark is not None:
            out["dark"] = np.asarray(self.dark, dtype=float).copy()
        if self.background is not None:
            out["background"] = np.asarray(self.background, dtype=float).copy()
        return out

    def _ensure_spec(self):
        # Must keep handle open — never call connect() here (isolation connect
        # releases USB and would return None → intensities crash).
        return self._open_hardware()

    def _capture_raw(self) -> np.ndarray:
        """One spectrum. Always under _io_lock (USB not thread-safe)."""
        with self._io_lock:
            spec = self._ensure_spec()
            intensities = spec.intensities(
                correct_dark_counts=self.correct_dark_counts,
                correct_nonlinearity=self.correct_nonlinearity,
            )
            return np.asarray(intensities, dtype=float)

    def capture_for(self, duration_sec: float) -> list[np.ndarray]:
        """
        Collect absorbance spectra for duration_sec on the *current* thread.
        Prefer this over a bare while-loop after calibrate (same-thread USB use).
        ``intensities()`` already blocks ~integration_time; no extra sleep.
        """
        already = False
        mf = self._mf
        if mf is not None:
            check = getattr(mf, "_status_poll_is_paused", None)
            already = bool(callable(check) and check())
            if not already:
                self._pause_mf_status_sync()
        try:
            out: list[np.ndarray] = []
            t0 = time.time()
            while time.time() - t0 < float(duration_sec):
                out.append(self.absorbance(self._capture_raw()))
            return out
        finally:
            if mf is not None and not already:
                self._resume_mf_status_sync()

    @property
    def is_recording(self) -> bool:
        return self.last_status == "recording"

    def preview_spectrum(self, *, timeout_s: float = 20.0) -> dict | None:
        """
        One quick frame for the MF status window plot.

        Returns ``None`` if an official acquire/blank holds the USB
        (``is_recording`` / ``_acquire_lock``). Uses ``usb_isolation``
        subprocess on Windows so Tk status can stay open.

        Important: if ``connect()`` left the device open in Jupyter, we
        ``close()`` it first — otherwise the worker gets
        ``No unopened device found`` and the plot stays empty.
        """
        import tempfile

        if self.is_recording:
            return None
        if not self._acquire_lock.acquire(blocking=False):
            return None
        try:
            if self.is_recording:
                return None
            if self.usb_isolation:
                # Same as blank/acquire isolated path: free USB for the child.
                try:
                    self.close()
                except Exception:
                    pass
                # Manual temp dir: on Windows np.load keeps the zip handle open;
                # TemporaryDirectory then fails with «нет доступа к файлу».
                td = tempfile.mkdtemp(prefix="ocean_preview_")
                try:
                    arrays_npz = os.path.join(td, "preview.npz")
                    cal_npz = None
                    if self.dark is not None and self.background is not None:
                        cal_npz = os.path.join(td, "cal.npz")
                        np.savez(
                            cal_npz,
                            dark=np.asarray(self.dark, dtype=float),
                            background=np.asarray(self.background, dtype=float),
                            wavelengths=np.asarray(
                                self.wavelengths
                                if self.wavelengths is not None
                                else [],
                                dtype=float,
                            ),
                        )
                    job = {
                        "op": "preview",
                        "integration_time_us": int(self.integration_time_us),
                        "correct_dark_counts": bool(self.correct_dark_counts),
                        "correct_nonlinearity": bool(self.correct_nonlinearity),
                        "arrays_npz": arrays_npz,
                        "cal_npz": cal_npz,
                    }
                    result = self._run_usb_job(
                        job, timeout_s=max(5.0, float(timeout_s))
                    )
                    with np.load(arrays_npz) as data:
                        wl = np.array(data["wavelengths"], dtype=float, copy=True)
                        y = np.array(data["y"], dtype=float, copy=True)
                    kind = str(result.get("kind") or "raw")
                    if self.wavelengths is None and len(wl):
                        self.wavelengths = wl
                    return {"wavelengths": wl, "y": y, "kind": kind}
                finally:
                    import shutil

                    try:
                        shutil.rmtree(td, ignore_errors=True)
                    except Exception:
                        pass
            # Non-isolation (rare): brief in-process capture.
            raw = self._capture_raw()
            wl = np.asarray(
                self.wavelengths
                if self.wavelengths is not None
                else self._ensure_spec().wavelengths(),
                dtype=float,
            )
            kind = "raw"
            y = raw
            if self.dark is not None and self.background is not None:
                y = self.absorbance(raw)
                kind = "absorbance"
            return {"wavelengths": wl, "y": np.asarray(y, dtype=float), "kind": kind}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        finally:
            self._acquire_lock.release()

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate_dark(self, *, prompt: bool | None = None) -> np.ndarray:
        use_prompt = self.prompt_dark if prompt is None else bool(prompt)
        if use_prompt:
            # Avoid in Jupyter — blocks the kernel ("hang"). Prefer print + run cell.
            print(
                "[Ocean] DARK: block the light source, then press Enter "
                "(or set prompt_dark=False to skip this wait)…"
            )
            input()
        else:
            print("[Ocean] DARK: capturing now (light should be BLOCKED)")
        if self.usb_isolation:
            return self._calibrate_dark_isolated()
        # Prefer await mf.signal_calibrate("dark") (async pause). Direct call
        # still pauses status if ocean.bind_mf / attach was done.
        already = False
        mf = self._mf
        if mf is not None:
            check = getattr(mf, "_status_poll_is_paused", None)
            already = bool(callable(check) and check())
            if not already:
                self._pause_mf_status_sync()
        try:
            self.dark = self._capture_raw()
            if self.wavelengths is None:
                self.wavelengths = np.asarray(
                    self._ensure_spec().wavelengths(), dtype=float
                )
            self._maybe_save("dark", self.dark)
            print(
                f"[Ocean] dark stored | n={len(self.dark)} | "
                f"mean={float(np.mean(self.dark)):.3g}"
            )
            return self.dark
        finally:
            if mf is not None and not already:
                self._resume_mf_status_sync()
            if self.usb_isolation:
                try:
                    self.close()
                except Exception:
                    pass

    def _calibrate_dark_isolated(self) -> np.ndarray:
        import tempfile
        import shutil

        # Block status-window preview from stealing USB mid-dark.
        got = self._acquire_lock.acquire(blocking=True, timeout=60.0)
        if not got:
            raise TimeoutError("dark: USB lock busy (preview/acquire) — retry")
        try:
            self.close()  # release USB for child
            td = tempfile.mkdtemp(prefix="ocean_dark_")
            try:
                arrays_npz = os.path.join(td, "arrays.npz")
                job = {
                    "op": "dark",
                    "integration_time_us": int(self.integration_time_us),
                    "correct_dark_counts": bool(self.correct_dark_counts),
                    "correct_nonlinearity": bool(self.correct_nonlinearity),
                    "arrays_npz": arrays_npz,
                }
                self._run_usb_job(job, timeout_s=60.0)
                with np.load(arrays_npz) as data:
                    self.dark = np.asarray(data["dark"], dtype=float).copy()
                    self.wavelengths = np.asarray(
                        data["wavelengths"], dtype=float
                    ).copy()
            finally:
                try:
                    shutil.rmtree(td, ignore_errors=True)
                except Exception:
                    pass
            self._maybe_save("dark", self.dark)
            print(
                f"[Ocean] dark stored (USB subprocess) | n={len(self.dark)} | "
                f"mean={float(np.mean(self.dark)):.3g}"
            )
            return self.dark
        finally:
            self._acquire_lock.release()

    @staticmethod
    def background_path_for(sample_path: str) -> str:
        """scans/exp1.txt → scans/exp1_background.txt"""
        root, ext = os.path.splitext(str(sample_path))
        if not ext:
            ext = ".txt"
        return f"{root}_background{ext}"

    def calibrate_background(
        self,
        *,
        settle_sec: Optional[float] = None,
        save_path: Optional[str] = None,
        sample_file: Optional[str] = None,
    ) -> np.ndarray:
        """
        Capture solvent blank (raw intensities) into self.background.

        If save_path or sample_file is given, also write a text spectrum next to
        the upcoming sample file: ``exp1.txt`` → ``exp1_background.txt``.

        With ``usb_isolation`` (default on Windows) USB runs in a child process
        so the MF status Tk window can keep polling pumps.
        """
        wait = self.background_settle_sec if settle_sec is None else float(settle_sec)
        out_path = save_path
        if not out_path and sample_file:
            out_path = self.background_path_for(sample_file)

        if self.usb_isolation:
            return self._calibrate_background_isolated(
                settle_sec=wait, save_path=out_path
            )

        already = False
        mf = self._mf
        if mf is not None:
            check = getattr(mf, "_status_poll_is_paused", None)
            already = bool(callable(check) and check())
            if not already:
                self._pause_mf_status_sync()
        try:
            if wait > 0:
                time.sleep(wait)
            self.background = self._capture_raw()
            self._maybe_save("background", self.background)
            if out_path:
                self._write_background_file(out_path, self.background)
                self.last_background_path = out_path
            print(
                f"[Ocean] background stored | n={len(self.background)} | "
                f"mean={float(np.mean(self.background)):.3g}"
                + (f" | file={out_path}" if out_path else "")
            )
            return self.background
        finally:
            if mf is not None and not already:
                self._resume_mf_status_sync()

    def _calibrate_background_isolated(
        self, *, settle_sec: float, save_path: Optional[str]
    ) -> np.ndarray:
        import tempfile

        self.close()  # release USB in Jupyter/Tk process
        with tempfile.TemporaryDirectory(prefix="ocean_bg_") as td:
            arrays_npz = os.path.join(td, "arrays.npz")
            job = {
                "op": "background",
                "integration_time_us": int(self.integration_time_us),
                "correct_dark_counts": bool(self.correct_dark_counts),
                "correct_nonlinearity": bool(self.correct_nonlinearity),
                "settle_sec": float(settle_sec),
                "arrays_npz": arrays_npz,
                "background_file": save_path,
            }
            result = self._run_usb_job(job, timeout_s=max(60.0, float(settle_sec) + 30.0))
            with np.load(arrays_npz) as data:
                self.background = np.asarray(data["background"], dtype=float).copy()
                self.wavelengths = np.asarray(data["wavelengths"], dtype=float).copy()
        self._maybe_save("background", self.background)
        if save_path:
            self.last_background_path = save_path
        print(
            f"[Ocean] background stored (USB subprocess) | n={len(self.background)} | "
            f"mean={float(np.mean(self.background)):.3g}"
            + (f" | file={save_path}" if save_path else "")
        )
        return self.background

    def _run_usb_job(self, job: dict, *, timeout_s: float = 120.0) -> dict:
        """Run ocean_usb_worker.py; parent must not hold the USB handle."""
        import json
        import subprocess
        import sys
        import tempfile

        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocean_usb_worker.py")
        with tempfile.TemporaryDirectory(prefix="ocean_job_") as td:
            job_path = os.path.join(td, "job.json")
            result_path = os.path.join(td, "result.json")
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(job, f)
            op = str(job.get("op") or "")
            if op != "preview":
                print(
                    f"[Ocean] USB subprocess: op={op} "
                    "(status window can stay open)"
                )
            proc = subprocess.run(
                [sys.executable, worker, job_path, result_path],
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
            )
            if not os.path.isfile(result_path):
                raise RuntimeError(
                    f"ocean USB worker produced no result "
                    f"(exit={proc.returncode}): {proc.stderr[-800:]}"
                )
            with open(result_path, "r", encoding="utf-8") as f:
                result = json.load(f)
            if not result.get("ok"):
                err = result.get("error") or proc.stderr
                raise RuntimeError(f"ocean USB worker failed: {err}")
            if proc.returncode != 0 and result.get("ok"):
                pass
            return result

    def _write_background_file(self, path: str, spectrum: np.ndarray) -> None:
        """Save raw blank spectrum (counts), labeled as BACKGROUND."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        wavelengths = np.asarray(
            self.wavelengths
            if self.wavelengths is not None
            else self._ensure_spec().wavelengths(),
            dtype=float,
        )
        integration_time_sec = self.integration_time_us / 1e6
        now = datetime.now()
        ts_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        unix_ts = f"{now.timestamp():.3f}".replace(".", ",")
        with open(path, "w", encoding="utf-8") as f:
            f.write("Ocean Optics spectrum file (BACKGROUND / solvent blank — raw counts)\n")
            f.write("Kind: BACKGROUND\n")
            f.write(f"Integration Time (sec): {integration_time_sec:.6E}\n".replace(".", ","))
            f.write(f"Pixels: {len(spectrum)}\n")
            f.write("\t" + "\t".join(_fmt_comma(w, 3) for w in wavelengths) + "\n")
            intensity_str = "\t".join(_fmt_comma(v, 2) for v in spectrum)
            f.write(f"{ts_str}\t{unix_ts}\t{intensity_str}\n")
        print(f"[Ocean] background saved -> {path}")

    def _maybe_save(self, kind: str, spectrum: np.ndarray) -> None:
        if not self.save_dir:
            return
        os.makedirs(self.save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.save_dir, f"{kind}_{ts}.npy")
        np.save(path, spectrum)
        print(f"[Ocean] saved {path}")

    def absorbance(self, intensity: np.ndarray) -> np.ndarray:
        if self.dark is None:
            raise RuntimeError("dark not calibrated")
        if self.background is None:
            raise RuntimeError("background not calibrated")
        i = np.asarray(intensity, dtype=float)
        d = np.asarray(self.dark, dtype=float)
        r = np.asarray(self.background, dtype=float)
        return -np.log10(np.maximum(i - d, 1e-10) / np.maximum(r - d, 1e-10))

    # ------------------------------------------------------------------
    # Filename / acquire session
    # ------------------------------------------------------------------

    def resolve_filename(self, ctx: Optional[dict[str, Any]] = None) -> str:
        ctx = ctx or {}
        # MFHeads historically passed path=; ScheduleRunner uses uvvis_file/filename.
        for key in ("filename", "uvvis_file", "path", "sample_file"):
            raw = ctx.get(key)
            if raw is None:
                continue
            if isinstance(raw, float) and not np.isfinite(raw):
                continue
            s = str(raw).strip()
            if s and s.lower() not in ("nan", "none"):
                return s
        row_idx = ctx.get("row_idx", 0)
        try:
            row_num = int(row_idx) + 1
        except (TypeError, ValueError):
            row_num = 0
            row_idx = 0
        tube = ctx.get("tube_index")
        if tube is None:
            tube = 0
        return self.file_template.format(
            row=row_num,
            row_idx=row_idx,
            index=tube,
            tube=tube,
        )

    def _write_header(self, f) -> np.ndarray:
        wavelengths = np.asarray(self._ensure_spec().wavelengths(), dtype=float)
        integration_time_sec = self.integration_time_us / 1e6
        f.write("Ocean Optics spectrum file (absorbance via Ocean ResponseDevice)\n")
        f.write(f"Integration Time (sec): {integration_time_sec:.6E}\n".replace(".", ","))
        f.write(f"Acquire mode: {self.acquire_mode}\n")
        if self.acquire_mode == "n_scans":
            f.write(f"N scans target: {self.n_scans}\n")
        else:
            f.write(f"Duration target (sec): {self.duration_sec}\n")
        f.write("Storing dark spectrum: true\n")
        f.write("\t" + "\t".join(_fmt_comma(w, 3) for w in wavelengths) + "\n")
        return wavelengths

    def _write_frame(self, f, wavelengths: np.ndarray) -> None:
        raw = self._capture_raw()
        # Keep signed absorbance (A<0 when sample > blank); do not floor at 0.
        spectrum = self.absorbance(raw)
        now = datetime.now()
        ts_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        unix_ts = f"{now.timestamp():.3f}".replace(".", ",")
        intensity_str = "\t".join(_fmt_comma(v, 2) for v in spectrum)
        f.write(f"{ts_str}\t{unix_ts}\t{intensity_str}\n")
        f.flush()

    def run_acquire_session(self, ctx: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        One complete acquire: optional background, then record until mode target.
        Blocks until finished.

        With ``usb_isolation`` (default on Windows) USB runs in a child process —
        MF status Tk can keep monitoring pumps. Otherwise pauses status poll.
        """
        ctx = dict(ctx or {})
        if self.usb_isolation:
            return self._run_acquire_session_isolated(ctx)

        already = False
        mf = self._mf
        if mf is not None:
            check = getattr(mf, "_status_poll_is_paused", None)
            already = bool(callable(check) and check())
            if not already:
                self._pause_mf_status_sync()
        try:
            return self._run_acquire_session_body(ctx)
        finally:
            if mf is not None and not already:
                self._resume_mf_status_sync()

    def _run_acquire_session_isolated(self, ctx: dict[str, Any]) -> dict[str, Any]:
        import tempfile

        filename = self.resolve_filename(ctx)
        parent = os.path.dirname(filename)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with self._acquire_lock:
            if self.last_status == "recording":
                raise RuntimeError("acquire already running")
            self.last_status = "recording"
            self.frames_written = 0
            self.last_path = filename
            self.last_error = None
            mode = self.acquire_mode
            n_target = int(self.n_scans)
            dur = float(self.duration_sec)
            print(
                f"[Ocean] acquire start (USB subprocess) | mode={mode} | "
                f"{'n=' + str(n_target) if mode == 'n_scans' else 'duration=' + str(dur) + 's'} | "
                f"file={filename}"
            )
            try:
                if self.dark is None:
                    raise RuntimeError("dark not calibrated — signal_calibrate('dark') first")

                do_bg = ctx.get("refresh_background", self.refresh_background)
                if _truthy(do_bg) if not isinstance(do_bg, bool) else do_bg:
                    settle = ctx.get("settle_sec", None)
                    self.calibrate_background(settle_sec=settle)
                    print("[Ocean] background ok (pre-acquire)")

                if self.background is None:
                    raise RuntimeError(
                        "background missing — enable refresh_background or calibrate first"
                    )

                self.close()  # release USB before child opens it
                with tempfile.TemporaryDirectory(prefix="ocean_acq_") as td:
                    cal_npz = os.path.join(td, "cal.npz")
                    np.savez(
                        cal_npz,
                        dark=np.asarray(self.dark, dtype=float),
                        background=np.asarray(self.background, dtype=float),
                        wavelengths=np.asarray(
                            self.wavelengths
                            if self.wavelengths is not None
                            else np.arange(len(self.dark)),
                            dtype=float,
                        ),
                    )
                    job = {
                        "op": "acquire",
                        "integration_time_us": int(self.integration_time_us),
                        "correct_dark_counts": bool(self.correct_dark_counts),
                        "correct_nonlinearity": bool(self.correct_nonlinearity),
                        "cal_npz": cal_npz,
                        "sample_file": filename,
                        "mode": mode,
                        "n_scans": n_target,
                        "duration_sec": dur,
                    }
                    timeout = (
                        max(120.0, n_target * 2.0)
                        if mode == "n_scans"
                        else max(120.0, dur * 3.0)
                    )
                    result = self._run_usb_job(job, timeout_s=timeout)
                self.frames_written = int(result.get("frames") or 0)
                self.last_status = str(result.get("status") or "done")
                # Snap/USB races used to "succeed" with no sample file on disk
                # (Bayes234 2026-11-30) — fail loud so campaign does not continue blind.
                if not os.path.isfile(filename):
                    raise RuntimeError(
                        f"acquire finished but sample file missing: {filename}"
                    )
                if self.frames_written <= 0:
                    raise RuntimeError(
                        f"acquire wrote 0 frames: {filename}"
                    )
                print(
                    f"[Ocean] acquire done (USB subprocess) | frames={self.frames_written} | "
                    f"ok | file={filename}"
                )
                return {
                    "status": self.last_status,
                    "frames": self.frames_written,
                    "path": self.last_path,
                    "error": self.last_error,
                    "mode": mode,
                }
            except Exception as e:
                self.last_status = "error"
                self.last_error = str(e)
                print(f"[Ocean] acquire error | frames={self.frames_written} | {e}")
                raise

    def _run_acquire_session_body(self, ctx: dict[str, Any]) -> dict[str, Any]:
        should_stop: Callable[[], bool] = ctx.get("should_stop") or (lambda: False)
        filename = self.resolve_filename(ctx)
        parent = os.path.dirname(filename)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with self._acquire_lock:
            if self.last_status == "recording":
                raise RuntimeError("acquire already running")

            self.last_status = "recording"
            self.frames_written = 0
            self.last_path = filename
            self.last_error = None

            mode = self.acquire_mode
            n_target = int(self.n_scans)
            dur = float(self.duration_sec)
            print(
                f"[Ocean] acquire start | mode={mode} | "
                f"{'n=' + str(n_target) if mode == 'n_scans' else 'duration=' + str(dur) + 's'} | "
                f"file={filename}"
            )

            try:
                self._ensure_spec()
                if self.dark is None:
                    raise RuntimeError("dark not calibrated — signal_calibrate('dark') first")

                do_bg = ctx.get("refresh_background", self.refresh_background)
                if _truthy(do_bg) if not isinstance(do_bg, bool) else do_bg:
                    settle = ctx.get("settle_sec", None)
                    self.calibrate_background(settle_sec=settle)
                    print("[Ocean] background ok (pre-acquire)")

                if self.background is None:
                    raise RuntimeError("background missing — enable refresh_background or calibrate first")

                with open(filename, "w", encoding="utf-8") as f:
                    wavelengths = self._write_header(f)
                    if mode == "n_scans":
                        for _ in range(n_target):
                            if should_stop():
                                self.last_status = "stopped"
                                print(
                                    f"[Ocean] acquire stopped | frames={self.frames_written} | file={filename}"
                                )
                                break
                            self._write_frame(f, wavelengths)
                            self.frames_written += 1
                        else:
                            self.last_status = "done"
                    else:
                        t0 = time.time()
                        while (time.time() - t0) < dur:
                            if should_stop():
                                self.last_status = "stopped"
                                print(
                                    f"[Ocean] acquire stopped | frames={self.frames_written} | file={filename}"
                                )
                                break
                            self._write_frame(f, wavelengths)
                            self.frames_written += 1
                        else:
                            self.last_status = "done"

                if self.last_status == "done":
                    print(
                        f"[Ocean] acquire done | frames={self.frames_written} | ok | file={filename}"
                    )

            except Exception as e:
                self.last_status = "error"
                self.last_error = str(e)
                print(f"[Ocean] acquire error | frames={self.frames_written} | {e}")
                raise

            return {
                "status": self.last_status,
                "frames": self.frames_written,
                "path": self.last_path,
                "error": self.last_error,
                "mode": mode,
            }

    # ------------------------------------------------------------------
    # MF signals
    # ------------------------------------------------------------------

    def on_calibrate_dark(self, ctx: dict[str, Any]):
        """
        Schedule start sends calibrate_dark on every mf.run.

        - If dark already set → skip (campaign-safe).
        - Auto schedule path NEVER calls input() — that freezes/kills Jupyter.
        - Manual retake: await mf.signal_calibrate("dark") (force=True, may prompt).
        """
        force = bool(ctx.get("force", False))
        if self.dark is not None and not force:
            print(
                "[Ocean] dark already calibrated — skip auto dark on schedule start "
                "(manual signal_calibrate('dark') / force=True to retake)"
            )
            return
        if not force and self.dark is None:
            raise RuntimeError(
                "[Ocean] dark is missing. Before closed-loop / mf.run run:\n"
                "  await mf.signal_calibrate('dark')\n"
                "Do not rely on the schedule to prompt for dark (that freezes Jupyter)."
            )
        # Manual force path. Never input()-prompt from Jupyter signals
        # (that freezes the kernel — looked like "Ocean hang").
        prompt = bool(ctx.get("prompt", False)) if force else False
        # Isolation: dark runs in subprocess — do not open USB here.
        if not self.usb_isolation:
            self._ensure_spec()
        self.calibrate_dark(prompt=prompt)

    def on_calibrate_background(self, ctx: dict[str, Any]):
        settle = ctx.get("settle_sec", None)
        if self.dark is None:
            raise RuntimeError(
                "[Ocean] dark missing before blank/background — "
                "await mf.signal_calibrate('dark') first "
                f"(ocean id={hex(id(self))}, last_status={self.last_status!r})"
            )
        # Do not open USB in Jupyter when isolation is on — child process opens it.
        if not self.usb_isolation:
            self._ensure_spec()
        save_path = ctx.get("background_file") or ctx.get("save_path")
        sample_file = None
        for key in (
            "sample_file",
            "uvvis_file",
            "filename",
            "path",
            "upcoming_uvvis_file",
        ):
            raw = ctx.get(key)
            if raw is None:
                continue
            if isinstance(raw, float) and not np.isfinite(raw):
                continue
            s = str(raw).strip()
            if s and s.lower() not in ("nan", "none"):
                sample_file = s
                break
        self.calibrate_background(
            settle_sec=settle,
            save_path=str(save_path).strip() if save_path else None,
            sample_file=sample_file,
        )

    async def on_acquire(self, ctx: dict[str, Any]):
        """
        Full acquire session.

        Runs on the asyncio thread (NOT to_thread): seabreeze USB is not
        thread-safe and was crashing the Jupyter kernel when offloaded.
        """
        return self.run_acquire_session(ctx)

    # ------------------------------------------------------------------
    # Legacy continuous writing (manual notebook use)
    # ------------------------------------------------------------------

    def start_writing(self, filename: str) -> None:
        if self._write_thread is not None and self._write_thread.is_alive():
            print("[Ocean] writing already running")
            return
        if self.dark is None or self.background is None:
            raise RuntimeError("need dark + background before start_writing()")
        parent = os.path.dirname(filename)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._writing = True
        self.last_status = "recording"
        self.frames_written = 0
        self.last_path = filename
        self._write_thread = threading.Thread(
            target=self._writing_loop, args=(filename,), daemon=True
        )
        self._write_thread.start()
        print(f"[Ocean] writing -> {filename}")

    def stop_writing(self, timeout: float = 30.0) -> None:
        self._writing = False
        if self._write_thread is not None:
            self._write_thread.join(timeout=timeout)
            alive = self._write_thread.is_alive()
            self._write_thread = None
            if alive:
                self.last_status = "error"
                self.last_error = "stop_writing join timeout"
                print(f"[Ocean] writing stop TIMEOUT | frames={self.frames_written}")
                return
        if self.last_status == "recording":
            self.last_status = "done"
        print(f"[Ocean] writing stopped | frames={self.frames_written} | status={self.last_status}")

    async def start_writing_uvvis(self, filename: str) -> None:
        self.start_writing(filename)

    async def stop_writing_uvvis(self) -> None:
        self.stop_writing()

    def _writing_loop(self, filename: str) -> None:
        try:
            with open(filename, "w", encoding="utf-8") as f:
                wavelengths = self._write_header(f)
                while self._writing:
                    self._write_frame(f, wavelengths)
                    self.frames_written += 1
        except Exception as e:
            self.last_status = "error"
            self.last_error = str(e)
            print(f"[Ocean] write error: {e}")
