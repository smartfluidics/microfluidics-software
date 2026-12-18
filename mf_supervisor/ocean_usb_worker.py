# -*- coding: utf-8 -*-
"""
Ocean USB worker process — keeps seabreeze OUT of the Jupyter/Tk process.

Parent (Jupyter) may keep the MF status Tk window open and polling Modbus.
Child opens the spectrometer, does blank or acquire, writes files, exits.

Usage (internal)::
    python ocean_usb_worker.py <job.json> <result.json>
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

import numpy as np


def _fmt_comma(value, decimals=3) -> str:
    return f"{float(value):.{decimals}f}".replace(".", ",")


def _absorbance(intensity, dark, background) -> np.ndarray:
    sample = np.asarray(intensity, dtype=float) - np.asarray(dark, dtype=float)
    ref = np.asarray(background, dtype=float) - np.asarray(dark, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ref > 1e-12, sample / ref, np.nan)
        out = -np.log10(np.clip(ratio, 1e-12, None))
    return np.asarray(out, dtype=float)


def _open_spec(integration_time_us: int):
    from seabreeze.spectrometers import Spectrometer

    spec = Spectrometer.from_first_available()
    spec.integration_time_micros(int(integration_time_us))
    return spec


def _capture(spec, *, correct_dark_counts: bool, correct_nonlinearity: bool) -> np.ndarray:
    return np.asarray(
        spec.intensities(
            correct_dark_counts=bool(correct_dark_counts),
            correct_nonlinearity=bool(correct_nonlinearity),
        ),
        dtype=float,
    )


def _write_background_file(path, wavelengths, spectrum, integration_time_us: int) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    now = datetime.now()
    ts_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    unix_ts = f"{now.timestamp():.3f}".replace(".", ",")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Ocean Optics Spectrometer Data (BACKGROUND)\n")
        f.write(f"Integration time (sec): {_fmt_comma(integration_time_us / 1e6, 6)}\n")
        f.write(f"{ts_str}\t{unix_ts}\tBACKGROUND\n")
        f.write("\t" + "\t".join(_fmt_comma(w, 3) for w in wavelengths) + "\n")
        f.write("\t" + "\t".join(_fmt_comma(v, 2) for v in spectrum) + "\n")


def _write_acquire_file(
    path,
    *,
    wavelengths,
    dark,
    background,
    spec,
    mode: str,
    n_scans: int,
    duration_sec: float,
    integration_time_us: int,
    correct_dark_counts: bool,
    correct_nonlinearity: bool,
) -> int:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    frames = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write("Ocean Optics Spectrometer Data\n")
        f.write(f"Integration time (sec): {_fmt_comma(integration_time_us / 1e6, 6)}\n")
        if mode == "n_scans":
            f.write(f"Number of scans: {int(n_scans)}\n")
        else:
            f.write(f"Duration target (sec): {float(duration_sec)}\n")
        f.write("Storing dark spectrum: true\n")
        f.write("\t" + "\t".join(_fmt_comma(w, 3) for w in wavelengths) + "\n")
        if mode == "n_scans":
            for _ in range(int(n_scans)):
                raw = _capture(
                    spec,
                    correct_dark_counts=correct_dark_counts,
                    correct_nonlinearity=correct_nonlinearity,
                )
                spectrum = _absorbance(raw, dark, background)
                now = datetime.now()
                ts_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                unix_ts = f"{now.timestamp():.3f}".replace(".", ",")
                f.write(
                    f"{ts_str}\t{unix_ts}\t"
                    + "\t".join(_fmt_comma(v, 2) for v in spectrum)
                    + "\n"
                )
                frames += 1
        else:
            t0 = time.time()
            while (time.time() - t0) < float(duration_sec):
                raw = _capture(
                    spec,
                    correct_dark_counts=correct_dark_counts,
                    correct_nonlinearity=correct_nonlinearity,
                )
                spectrum = _absorbance(raw, dark, background)
                now = datetime.now()
                ts_str = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                unix_ts = f"{now.timestamp():.3f}".replace(".", ",")
                f.write(
                    f"{ts_str}\t{unix_ts}\t"
                    + "\t".join(_fmt_comma(v, 2) for v in spectrum)
                    + "\n"
                )
                frames += 1
        f.flush()
    return frames


def run_job(job: dict) -> dict:
    op = str(job.get("op") or "").strip().lower()
    integration_time_us = int(job["integration_time_us"])
    correct_dark_counts = bool(job.get("correct_dark_counts", False))
    correct_nonlinearity = bool(job.get("correct_nonlinearity", True))
    cal_path = job.get("cal_npz")
    spec = _open_spec(integration_time_us)
    try:
        wavelengths = np.asarray(spec.wavelengths(), dtype=float)
        if op == "probe":
            # wavelengths (+ optional one intensity) — no long USB hold in Jupyter
            arrays_path = job.get("arrays_npz")
            if arrays_path:
                np.savez(arrays_path, wavelengths=wavelengths)
            return {
                "ok": True,
                "op": "probe",
                "arrays_npz": arrays_path,
                "n": int(len(wavelengths)),
                "integration_time_us": integration_time_us,
            }

        if op == "preview":
            # One raw frame for status-window live plot (short USB hold).
            raw = _capture(
                spec,
                correct_dark_counts=correct_dark_counts,
                correct_nonlinearity=correct_nonlinearity,
            )
            y = raw
            kind = "raw"
            if cal_path:
                try:
                    with np.load(cal_path) as cal:
                        if "dark" in cal.files and "background" in cal.files:
                            dark = np.asarray(cal["dark"], dtype=float).copy()
                            background = np.asarray(cal["background"], dtype=float).copy()
                            y = _absorbance(raw, dark, background)
                            kind = "absorbance"
                except Exception:
                    kind = "raw"
                    y = raw
            arrays_path = job.get("arrays_npz")
            if arrays_path:
                # savez must finish/close before parent loads on Windows
                np.savez(arrays_path, wavelengths=wavelengths, y=y, raw=raw)
            return {
                "ok": True,
                "op": "preview",
                "arrays_npz": arrays_path,
                "kind": kind,
                "n": int(len(y)),
                "ymax": float(np.nanmax(y)) if len(y) else 0.0,
                "integration_time_us": integration_time_us,
            }

        if op == "dark":
            dark = _capture(
                spec,
                correct_dark_counts=correct_dark_counts,
                correct_nonlinearity=correct_nonlinearity,
            )
            arrays_path = job.get("arrays_npz")
            if arrays_path:
                np.savez(arrays_path, dark=dark, wavelengths=wavelengths)
            return {
                "ok": True,
                "op": "dark",
                "arrays_npz": arrays_path,
                "mean": float(np.mean(dark)),
                "n": int(len(dark)),
            }

        if op == "background":
            settle = float(job.get("settle_sec") or 0.0)
            if settle > 0:
                time.sleep(settle)
            background = _capture(
                spec,
                correct_dark_counts=correct_dark_counts,
                correct_nonlinearity=correct_nonlinearity,
            )
            arrays_path = job.get("arrays_npz")
            if arrays_path:
                np.savez(arrays_path, background=background, wavelengths=wavelengths)
            out_path = job.get("background_file")
            if out_path:
                _write_background_file(
                    out_path, wavelengths, background, integration_time_us
                )
            return {
                "ok": True,
                "op": "background",
                "arrays_npz": arrays_path,
                "background_file": out_path,
                "mean": float(np.mean(background)),
                "n": int(len(background)),
            }

        if op == "acquire":
            if not cal_path:
                raise RuntimeError("acquire job needs cal_npz with dark+background")
            cal = np.load(cal_path)
            dark = np.asarray(cal["dark"], dtype=float)
            background = np.asarray(cal["background"], dtype=float)
            if "wavelengths" in cal.files:
                wavelengths = np.asarray(cal["wavelengths"], dtype=float)
            sample_file = str(job["sample_file"])
            mode = str(job.get("mode") or "n_scans")
            frames = _write_acquire_file(
                sample_file,
                wavelengths=wavelengths,
                dark=dark,
                background=background,
                spec=spec,
                mode=mode,
                n_scans=int(job.get("n_scans") or 1),
                duration_sec=float(job.get("duration_sec") or 1.0),
                integration_time_us=integration_time_us,
                correct_dark_counts=correct_dark_counts,
                correct_nonlinearity=correct_nonlinearity,
            )
            return {
                "ok": True,
                "op": "acquire",
                "status": "done",
                "frames": int(frames),
                "path": sample_file,
            }

        raise RuntimeError(f"unknown ocean worker op {op!r}")
    finally:
        try:
            close = getattr(spec, "close", None)
            if callable(close):
                close()
            else:
                device = getattr(spec, "_device", None) or getattr(spec, "device", None)
                if device is not None:
                    close_dev = getattr(device, "close", None)
                    if callable(close_dev):
                        close_dev()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: ocean_usb_worker.py job.json result.json", file=sys.stderr)
        return 2
    job_path, result_path = argv[0], argv[1]
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    try:
        result = run_job(job)
    except Exception as e:
        result = {"ok": False, "error": repr(e)}
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
