# ============================================================================
# helper.py — standalone lab helper (stage 1)
# ============================================================================
# Self-contained copy of MF pump control + printer + tube coords + ScheduleRunner v3.1.
# Does NOT import smart_pump or anything from folder бар2.
#
# Usage:
#   from helper import MF, SmallPrinter, BigPrinter, create_printer, ScheduleRunner, RecipeGen
#   MF = MF("sample_config.yml")                 # optional: names={0:"TEOS", ...}
#   await MF.connect()                           # auto-find MF by Modbus probe
#   await MF.connect("COM8")                     # try COM8 first, then search
#   # two heads — sequential enroll, distinguish by COM / USB serial_number:
#   heads = MFHeads("sample_config.yml")
#   await heads.enroll("A")                      # only head A plugged in
#   await heads.enroll("B")                      # then plug B; A COM auto-excluded
#   heads.save("mf_heads.json")
#   await heads.connect_saved("mf_heads.json")   # later: reconnect by serial
#   printer = create_printer("small")            # or SmallPrinter() / BigPrinter()
#   printer.connect(mf=heads["A"])               # auto-find Marlin, skip MF port
#   from ocean import OceanSpectrometer
#   ocean = OceanSpectrometer(acquire_mode="n_scans", n_scans=256)
#   MF.attach(response_devices=[ocean])
#   await MF.signal_calibrate("dark")
#   await MF.run("table.csv", printer=printer)  # rows with uvvis=1 trigger acquire

#   sch = RecipeGen(...).next(n=10)              # IHS or Bayes -> CSV schedule
#   camp = UvVisCampaign(...)                    # UV–Vis IHS / BO campaign
# ============================================================================

from __future__ import annotations

# BEFORE numpy/BLAS: multi-thread OpenBLAS+Tk has hard-killed Jupyter on this PC
# (native 0xc06d007f). Keep single-threaded forever in this process.
import os as _os_early

for _k, _v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
):
    _os_early.environ.setdefault(_k, _v)

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Tuple, Union
import ast
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports
import yaml

try:
    from pymodbus.client import AsyncModbusSerialClient
except ImportError:
    from pymodbus.client.serial import AsyncModbusSerialClient

import logging as _logging

# NEVER call pymodbus_apply_logging_config() here — it *adds* a StreamHandler
# every call (duplicates + Jupyter floods with >>>>> / wrong-FC).
def _quiet_pymodbus() -> None:
    try:
        from pymodbus.logging import Log

        Log.setLevel(_logging.CRITICAL)
        for _h in list(getattr(Log, "_logger", _logging.getLogger()).handlers):
            try:
                Log._logger.removeHandler(_h)
            except Exception:
                pass
    except Exception:
        pass
    for _name in (
        "pymodbus",
        "pymodbus.logging",
        "pymodbus.client",
        "pymodbus.client.serial",
        "pymodbus.transaction",
        "pymodbus.framer",
        "pymodbus.transport",
    ):
        _log = _logging.getLogger(_name)
        _log.handlers.clear()
        _log.setLevel(_logging.CRITICAL)
        _log.propagate = False


_quiet_pymodbus()

try:
    from response_device import ResponseDevice
except ImportError:  # pragma: no cover
    ResponseDevice = object  # type: ignore

# IHS + Bayes are pure-numpy in this process. Never import scipy/sklearn here —
# on this PC loading scipy into the Jupyter+Tk process hard-crashes the kernel
# (0xc06d007f). Bayes still runs in closed_loop/_bayes_worker.py subprocess.
HAS_BAYES_DEPS: bool | None = True  # numpy path always available
norm = qmc = GaussianProcessRegressor = None  # type: ignore
ConstantKernel = Matern = WhiteKernel = None  # type: ignore


def _ensure_bayes_deps() -> bool:
    """Kept for API compat. Scipy is intentionally never loaded in Jupyter."""
    global HAS_BAYES_DEPS
    HAS_BAYES_DEPS = True
    return True


def _norm_cdf(z: np.ndarray | float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    # math.erf — avoid scipy; np.erf only exists on newer numpy builds
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2.0)))


def _norm_pdf(z: np.ndarray | float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Simple Latin hypercube on [0, 1]^d — no scipy.qmc."""
    n = int(n)
    d = int(d)
    if n <= 0 or d <= 0:
        return np.zeros((max(n, 0), max(d, 0)), float)
    cut = np.linspace(0.0, 1.0, n + 1)
    u = rng.random((n, d))
    out = np.empty((n, d), float)
    for j in range(d):
        out[:, j] = cut[:-1] + u[:, j] * (1.0 / n)
        rng.shuffle(out[:, j])
    return out


# =============================================================================
# Exceptions
# =============================================================================

class MFError(Exception):
    def __init__(self, message: str, inner: Exception | None = None):
        super().__init__(message)
        self.message = message
        self.inner = inner


class MFConnectionError(MFError):
    pass


class MFConfigError(MFError):
    pass


class ScheduleFormatError(MFError):
    pass


class RecipeGenError(MFError):
    pass


# =============================================================================
# Schedule CSV (one format for manual / IHS / Bayes)
# =============================================================================
# Columns:
#   pump indices as headers: 0, 1, 3, ...  (any subset)
#   time  (aliases: t, 8)  — required, seconds for this MF step (fluidics / dwell)
#   index (aliases: tube, tube_index) — optional tube number for printer
#   uvvis (aliases: acquire, uv_vis) — optional 0/1; run Ocean acquire on this row
#   uvvis_file (aliases: acquire_file, scan_file) — optional output path override
#   uvvis_bg (aliases: bg, background, calibrate_bg) — optional 0/1; take solvent
#     blank AFTER this row's fluidics (typically right after a wash row / time=0
#     row following wash). Acquire must NOT refresh background on sample.
#   saxs (aliases: acquire_saxs, pilatus) — optional 0/1; run Pilatus acquire
#   saxs_file (aliases: pilatus_file, saxs_path) — optional TIFF path override
#   saxs_bg (aliases: acquire_saxs_bg, pilatus_bg) — optional 0/1; per-point
#     SAXS empty-beam / flat background (Pilatus calibrate_background)
#
# time always means MF step length. Acquire length comes from Ocean settings
# (n_scans / duration_sec). A row with uvvis=1 ends when BOTH time and acquire done.
# time=0 + uvvis=1 → acquire-only step (no fluidics wait).
# time=0 + uvvis_bg=1 → blank-only step (after wash).
#
# Example:
#   0,1,2,time,index
#   10,20,0,35,4

_TIME_ALIASES = {"time", "t", "8"}
_INDEX_ALIASES = {"index", "tube", "tube_index"}
_UVVIS_ALIASES = {"uvvis", "acquire", "uv_vis"}
_UVVIS_FILE_ALIASES = {"uvvis_file", "acquire_file", "scan_file"}
_UVVIS_BG_ALIASES = {"uvvis_bg", "bg", "background", "calibrate_bg"}
_SAXS_ALIASES = {"saxs", "acquire_saxs", "pilatus"}
_SAXS_FILE_ALIASES = {"saxs_file", "pilatus_file", "saxs_path"}
_SAXS_BG_ALIASES = {"saxs_bg", "acquire_saxs_bg", "pilatus_bg"}
_META_ALIASES = (
    _TIME_ALIASES
    | _INDEX_ALIASES
    | _UVVIS_ALIASES
    | _UVVIS_FILE_ALIASES
    | _UVVIS_BG_ALIASES
    | _SAXS_ALIASES
    | _SAXS_FILE_ALIASES
    | _SAXS_BG_ALIASES
)


def _response_device_kind(device) -> str:
    """ocean | pilatus | other — used to route schedule acquire signals."""
    kind = getattr(device, "device_kind", None)
    if kind:
        return str(kind).strip().lower()
    name = type(device).__name__
    if name == "OceanSpectrometer":
        return "ocean"
    if name == "PilatusDetector":
        return "pilatus"
    return "other"


def _schedule_truthy(val) -> bool:
    if val is None:
        return False
    try:
        if isinstance(val, float) and not np.isfinite(val):
            return False
    except TypeError:
        pass
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return abs(float(val)) > 1e-12
    s = str(val).strip().lower()
    if s in ("", "nan", "none", "0", "false", "no", "off"):
        return False
    if s in ("1", "true", "yes", "on", "y"):
        return True
    try:
        return abs(float(s.replace(",", "."))) > 1e-12
    except ValueError:
        return bool(s)


def _read_schedule_table(sch) -> pd.DataFrame:
    if isinstance(sch, pd.DataFrame):
        return sch.copy()
    if isinstance(sch, (str, os.PathLike, Path)):
        path = Path(sch)
        if path.suffix.lower() not in (".csv", ""):
            raise ScheduleFormatError(
                f"only CSV is supported, got {path.suffix!r}. Save Excel as CSV."
            )
        return pd.read_csv(path)
    return pd.DataFrame(sch)


def normalize_schedule(sch) -> pd.DataFrame:
    """
    Normalize a schedule table to columns:
      <pump...>, time [, index] [, uvvis] [, uvvis_file] [, uvvis_bg]
      [, saxs] [, saxs_file] [, saxs_bg].
    Accepts path / DataFrame / records. CSV only for files.
    """
    df = _read_schedule_table(sch)
    df.columns = [str(c).strip() for c in df.columns]
    drop_cols = [c for c in df.columns if c.startswith("Unnamed") or c == ""]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    def _pick_alias(aliases: set[str]) -> str | None:
        cols = [c for c in df.columns if c.lower() in aliases]
        cols = list(dict.fromkeys(cols))
        if len(cols) > 1:
            raise ScheduleFormatError(f"multiple columns for {sorted(aliases)}: {cols}")
        return cols[0] if cols else None

    time_src = _pick_alias(_TIME_ALIASES)
    if time_src is None:
        raise ScheduleFormatError(
            "schedule needs a time column named time / t / 8. "
            f"Columns: {list(df.columns)}"
        )
    index_src = _pick_alias(_INDEX_ALIASES)
    uvvis_src = _pick_alias(_UVVIS_ALIASES)
    uvvis_file_src = _pick_alias(_UVVIS_FILE_ALIASES)
    uvvis_bg_src = _pick_alias(_UVVIS_BG_ALIASES)
    saxs_src = _pick_alias(_SAXS_ALIASES)
    saxs_file_src = _pick_alias(_SAXS_FILE_ALIASES)
    saxs_bg_src = _pick_alias(_SAXS_BG_ALIASES)

    meta_srcs = {
        time_src,
        index_src,
        uvvis_src,
        uvvis_file_src,
        uvvis_bg_src,
        saxs_src,
        saxs_file_src,
        saxs_bg_src,
    } - {None}

    pump_cols: list[int] = []
    for c in df.columns:
        if c in meta_srcs:
            continue
        try:
            p = int(str(c).strip())
        except ValueError:
            raise ScheduleFormatError(
                f"unknown column {c!r}: expected pump index, time/t/8, index, "
                f"uvvis, uvvis_file, uvvis_bg, saxs, saxs_file, or saxs_bg"
            )
        if p < 0:
            raise ScheduleFormatError(f"pump index must be >= 0, got {p}")
        pump_cols.append(p)
    if not pump_cols:
        raise ScheduleFormatError("schedule has no pump columns")
    if len(pump_cols) != len(set(pump_cols)):
        raise ScheduleFormatError(f"duplicate pump columns: {pump_cols}")

    out = pd.DataFrame()
    for p in pump_cols:
        src = str(p) if str(p) in df.columns else next(
            c for c in df.columns if str(c).strip() == str(p)
        )
        out[str(p)] = pd.to_numeric(df[src], errors="coerce")
    out["time"] = pd.to_numeric(df[time_src], errors="coerce")
    if index_src is not None:
        out["index"] = pd.to_numeric(df[index_src], errors="coerce")

    if uvvis_src is not None:
        out["uvvis"] = [_schedule_truthy(v) for v in df[uvvis_src].tolist()]
    else:
        out["uvvis"] = False

    if uvvis_file_src is not None:
        out["uvvis_file"] = df[uvvis_file_src].astype(object)

    if uvvis_bg_src is not None:
        out["uvvis_bg"] = [_schedule_truthy(v) for v in df[uvvis_bg_src].tolist()]
    else:
        out["uvvis_bg"] = False

    if saxs_src is not None:
        out["saxs"] = [_schedule_truthy(v) for v in df[saxs_src].tolist()]
    else:
        out["saxs"] = False

    if saxs_file_src is not None:
        out["saxs_file"] = df[saxs_file_src].astype(object)

    if saxs_bg_src is not None:
        out["saxs_bg"] = [_schedule_truthy(v) for v in df[saxs_bg_src].tolist()]
    else:
        out["saxs_bg"] = False

    # Keep fluidics (time>0), acquire-only (uvvis/saxs), blank-only (uvvis_bg/saxs_bg).
    time_ok = np.isfinite(out["time"].to_numpy(dtype=float)) & (out["time"].to_numpy(dtype=float) > 0)
    uvvis_ok = np.asarray(out["uvvis"].tolist(), dtype=bool)
    uvvis_bg_ok = np.asarray(out["uvvis_bg"].tolist(), dtype=bool)
    saxs_ok = np.asarray(out["saxs"].tolist(), dtype=bool)
    saxs_bg_ok = np.asarray(out["saxs_bg"].tolist(), dtype=bool)
    special = uvvis_ok | uvvis_bg_ok | saxs_ok | saxs_bg_ok
    fix = special & ~np.isfinite(out["time"].to_numpy(dtype=float))
    if fix.any():
        out.loc[fix, "time"] = 0.0
    neg = special & np.isfinite(out["time"].to_numpy(dtype=float)) & (out["time"].to_numpy(dtype=float) < 0)
    if neg.any():
        raise ScheduleFormatError("uvvis / uvvis_bg / saxs / saxs_bg rows cannot have negative time")
    t_arr = out["time"].to_numpy(dtype=float)
    special_keep = special & np.isfinite(t_arr) & (t_arr >= 0)
    mask = time_ok | special_keep
    out = out[mask].reset_index(drop=True)
    if out.empty:
        raise ScheduleFormatError(
            "no rows with time > 0 (or uvvis/saxs/uvvis_bg/saxs_bg=1 with time >= 0)"
        )
    return out


def schedule_pumps(df: pd.DataFrame) -> list[int]:
    skip = {
        "time",
        "index",
        "uvvis",
        "uvvis_file",
        "uvvis_bg",
        "saxs",
        "saxs_file",
        "saxs_bg",
    }
    return [int(c) for c in df.columns if c not in skip]


# =============================================================================
# Config
# =============================================================================

def load_config(config: Union[str, dict, os.PathLike]) -> dict:
    if isinstance(config, dict):
        return config
    path = str(config)
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = yaml.safe_load(f)
    except Exception as e:
        raise MFConfigError(f"Cannot read config '{path}': {e}", e)
    if not isinstance(obj, dict) or "channels" not in obj:
        raise MFConfigError(f"Config '{path}' must be a dict with 'channels'")
    return obj


# =============================================================================
# Register map (from Definitions.h / smart_pump.pumps)
# =============================================================================

AO_SPEED_BACK_BASE = 0
AO_SPEED_FORW_BASE = 16
AO_POS_FOLLOW_BASE = 32
AO_POS_MAX_BASE = 48
AO_POS_CUR_BASE = 64

COIL_DIR_BASE = 1
COIL_MOTOR_ON_BASE = 9
COIL_CALIB_BASE = 35
COIL_CALIBRATION_GLOBAL = 17
COIL_CALIBRATION_RETR = 18
COIL_VALVE_STATE_BASE = 19
COIL_VALVE_MODE_BASE = 27

SLOWEST_INTERVAL_US = 1_000_000


def _u16(x: int) -> int:
    return int(x) & 0xFFFF


def pack_int32_hi_lo(values: list[int]) -> list[int]:
    regs: list[int] = []
    for v in values:
        v32 = int(v) & 0xFFFFFFFF
        regs.append((v32 >> 16) & 0xFFFF)
        regs.append(v32 & 0xFFFF)
    return regs


def unpack_int32_hi_lo(regs: list[int]) -> list[int]:
    if len(regs) % 2 != 0:
        regs = regs[:-1]
    out: list[int] = []
    for i in range(0, len(regs), 2):
        hi = int(regs[i]) & 0xFFFF
        lo = int(regs[i + 1]) & 0xFFFF
        out.append((hi << 16) | lo)
    return out


# =============================================================================
# Syringe model (copied from smart_pump)
# =============================================================================

class SyringeParameters:
    def __init__(self, config_dictionary: dict):
        self.pulsesPR = config_dictionary["microStep"]
        self.distancePR = config_dictionary["guide"]["distancePerRevolution"]
        self.lengthS = config_dictionary["length"]
        self.volumeS = config_dictionary["maxVolume"]
        self.IntervalForward = SLOWEST_INTERVAL_US
        self.IntervalBackward = SLOWEST_INTERVAL_US
        self.VolumeTick = self.volumeS / self.LengthSyringeToPulses()
        self.MaxTick = self.LengthSyringeToPulses()

    def SpeedToIntrval(self, speed):
        # interval 0 means MAX speed for the controller, so speed <= 0 maps to the slowest interval
        if speed is None or speed <= 0:
            self.IntervalForward = SLOWEST_INTERVAL_US
        else:
            self.IntervalForward = int(
                1000000
                * self.volumeS
                * self.distancePR
                / (self.pulsesPR * speed * self.lengthS)
            )
        return self.IntervalForward

    def LengthSyringeToPulses(self):
        return int(self.pulsesPR * self.lengthS / self.distancePR)

    def LengthToPulse(self, length):
        return self.pulsesPR * length / self.distancePR

    def IntervalToMicrolitersPerSecond(self, time_us):
        return (
            1000000
            * self.volumeS
            * self.distancePR
            / (self.pulsesPR * time_us * self.lengthS)
        )

    def maxSpeed(self):
        return self.IntervalToMicrolitersPerSecond(100)

    def minSpeed(self):
        return self.IntervalToMicrolitersPerSecond(SLOWEST_INTERVAL_US)


class Syringe:
    def __init__(self, name, params):
        self.parameters = SyringeParameters(params)
        self.Name = name
        self.MotorWork = 0
        self.ValveMode = 0
        self.PositionStart = 0
        self.VolumeWork = 0
        self.Speed = 0

    def __str__(self):
        return str([
            "name:", self.Name,
            "max Speed: ", round(self.maxSpeed(), 1),
            "min Speed: ", round(self.minSpeed(), 4),
            "min Volume: ", round(self.parameters.VolumeTick, 4),
            "pulsesPR: ", self.parameters.pulsesPR,
            "distancePR: ", self.parameters.distancePR,
            "lengthS: ", self.parameters.lengthS,
            "volumeS: ", self.parameters.volumeS,
        ])

    def GetStatus(self):
        return [self.Name, self.MotorWork, self.ValveMode, self.Speed, self.VolumeWork]

    def SpeedToInterval(self, speed):
        self.parameters.SpeedToIntrval(speed)
        return self.parameters.IntervalForward

    def LengthSyringeToPulses(self):
        return self.parameters.LengthSyringeToPulses()

    def LengthToPulse(self, length):
        return self.parameters.LengthToPulse(length)

    def IntervalToMicrolitersPerSecond(self, time_us):
        return self.parameters.IntervalToMicrolitersPerSecond(time_us)

    def maxSpeed(self):
        return self.parameters.maxSpeed()

    def minSpeed(self):
        return self.parameters.minSpeed()

    def start(self):
        self.MotorWork = 1

    def stop(self):
        self.MotorWork = 0

    def valveON(self):
        self.ValveMode = 1

    def valveOFF(self):
        self.ValveMode = 0


# =============================================================================
# Valves
# =============================================================================

class Valve:
    """
    Base for any valve on a pump channel.
    A subclass sets OPEN / CLOSE and implements coils(state) -> {coil address: bool}.
    PumpDevice / MF use only these, so a new valve type plugs in without other changes:
        MF.valves[3] = AigisValve(3)
    """
    OPEN = None
    CLOSE = None

    def __init__(self, channel: int):
        self.channel = int(channel)
        self.state = None

    def coils(self, state) -> dict[int, bool]:
        raise NotImplementedError(f"{type(self).__name__}.coils() is not implemented")

    def __repr__(self):
        return f"{type(self).__name__}(channel={self.channel}, state={self.state})"


class ElectroValve(Valve):
    """Electro valve, 1 inlet / 2 outlets: 1 = fill syringe, 0 = to system."""
    OPEN = 1
    CLOSE = 0

    def coils(self, state) -> dict[int, bool]:
        if state not in (0, 1):
            raise MFError(f"valve {self.channel}: state must be 0 or 1, got {state!r}")
        return {COIL_VALVE_STATE_BASE + self.channel: state == 1}


class AigisValve(Valve):
    """Aigis multi-way valve. Not implemented yet: define OPEN / CLOSE / coils() here."""


# =============================================================================
# PumpDevice (copied from smart_pump.pumps — same packets)
# =============================================================================

class PumpDevice:
    def __init__(self, config_dict):
        self.config = config_dict
        self.pumps_count = len(config_dict["channels"])
        self.syringes = []
        self.active_syringes = []
        for i, pump_config in enumerate(config_dict["channels"]):
            if not pump_config["disabled"]:
                self.syringes.append(Syringe(str(i), pump_config["syringe"]))
                self.active_syringes.append(1)
            else:
                self.syringes.append(None)
                self.active_syringes.append(0)
        self.valves: list[Valve | None] = [
            ElectroValve(i) if s is not None else None for i, s in enumerate(self.syringes)
        ]

    def ValidatePosition(self, idx: int, position: int) -> int:
        if self.syringes[idx] is None:
            return 0
        validated_position = position
        if position > self.syringes[idx].parameters.MaxTick:
            validated_position = self.syringes[idx].parameters.MaxTick
        if position < 0:
            validated_position = 0
        return validated_position

    def SetSyringeNames(self, name_dict: dict[int, str]):
        for i, s in enumerate(self.syringes):
            if s is None:
                continue
            if i in name_dict:
                s.Name = name_dict[i]

    def About(self):
        print("count: ", self.pumps_count)
        for i, s in enumerate(self.syringes):
            print(i, s)

    def convertVolumeToTiks(self, pos, volume):
        return round(volume / self.syringes[pos].parameters.VolumeTick)

    def convertTiksToVolume(self, pos, tiks):
        return tiks * self.syringes[pos].parameters.VolumeTick

    def _get_speed_intervals_all(self) -> list[int]:
        out = [0] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                out[i] = int(self.syringes[i].SpeedToInterval(self.syringes[i].Speed))
        return out

    def _get_valve_mode_all(self, manual: bool) -> list[bool]:
        return [bool(manual)] * self.pumps_count

    def _get_motor_on_all(self) -> list[bool]:
        out = [False] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                out[i] = bool(self.syringes[i].MotorWork)
        return out

    def PrepareValveSetManual(self, a: int):
        manual = True if a == 1 else False
        return [(True, COIL_VALVE_MODE_BASE, self._get_valve_mode_all(manual))]

    def PrepareValveChange(self, pos, action):
        if isinstance(pos, int):
            pos = [pos]
            action = [action]
        states = [False] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                states[i] = bool(getattr(self.syringes[i], "ValveMode", False))
        for p, a in zip(pos, action):
            state = True if int(a) == 1 else False
            states[p] = state
            if self.syringes[p] is not None:
                if state:
                    self.syringes[p].valveON()
                else:
                    self.syringes[p].valveOFF()
                self.valves[p].state = int(state)
        return [(True, COIL_VALVE_STATE_BASE, states)]

    def PrepareValveChangeOne(self, pos: int, action: int):
        state = True if action == 1 else False
        if self.syringes[pos] is not None:
            if state:
                self.syringes[pos].valveON()
            else:
                self.syringes[pos].valveOFF()
            self.valves[pos].state = int(state)
        return [(True, COIL_VALVE_STATE_BASE + pos, [state])]

    def PrepareValves(self, pos, opened: bool):
        """
        Open (valve.OPEN) or close (valve.CLOSE) valves. pos: None = all active, int or list.
        Bits of the standard valve block (coils 19..26) go in one write, untouched valves
        keep their known state; coils outside the block are written one by one.
        """
        n = self.pumps_count
        active = [i for i in range(n) if self.active_syringes[i] == 1 and self.valves[i] is not None]
        if pos is None:
            pos_list = list(active)
        elif isinstance(pos, (list, tuple)):
            if not pos:
                raise MFError("valves: empty pump list")
            pos_list = list(pos)
        else:
            pos_list = [pos]

        desired: dict[int, bool] = {}
        new_states: dict[int, Any] = {}
        for p in pos_list:
            if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
                raise MFError(f"valves: pump index must be int, got {p!r}")
            p = int(p)
            if not 0 <= p < n:
                raise MFError(f"valves: pump {p} out of range 0..{n - 1}")
            if p not in active:
                raise MFError(f"valves: pump {p} is disabled in config")
            if p in new_states:
                raise MFError(f"valves: pump {p} listed twice")
            valve = self.valves[p]
            state = valve.OPEN if opened else valve.CLOSE
            desired.update(valve.coils(state))
            new_states[p] = state

        lo, hi = COIL_VALVE_STATE_BASE, COIL_VALVE_STATE_BASE + n
        block = [
            bool(self.syringes[i].ValveMode) if self.active_syringes[i] == 1 and self.syringes[i] is not None else False
            for i in range(n)
        ]
        in_block = False
        packets = []
        for addr, val in sorted(desired.items()):
            if lo <= addr < hi:
                block[addr - lo] = bool(val)
                in_block = True
            else:
                packets.append((True, addr, [bool(val)]))
        if in_block:
            packets.insert(0, (True, lo, block))
            for i in range(n):
                if self.syringes[i] is not None:
                    self.syringes[i].ValveMode = int(block[i])

        for p, state in new_states.items():
            self.valves[p].state = state
        return packets

    def PrepareStart(self, pos="all"):
        if pos == "all":
            pos = list(range(self.pumps_count))
        if isinstance(pos, int):
            pos = [pos]
        states = self._get_motor_on_all()
        for p in pos:
            if self.active_syringes[p] == 1 and self.syringes[p] is not None:
                self.syringes[p].start()
                states[p] = True
        return [(True, COIL_MOTOR_ON_BASE, states)]

    def PrepareStop(self, pos="all"):
        if pos == "all":
            pos = list(range(self.pumps_count))
        if isinstance(pos, int):
            pos = [pos]
        states = self._get_motor_on_all()
        for p in pos:
            if self.active_syringes[p] == 1 and self.syringes[p] is not None:
                self.syringes[p].stop()
                states[p] = False
        return [(True, COIL_MOTOR_ON_BASE, states)]

    def PrepareStartOne(self, pos: int):
        return self.PrepareStart(pos)

    def PrepareStopOne(self, pos: int):
        return self.PrepareStop(pos)

    def PrepareSetSpeed(self, pos, speed):
        if isinstance(pos, int):
            pos, speed = [pos], [speed]
        for p in pos:
            if self.active_syringes[p] == 1 and self.syringes[p] is not None:
                self.syringes[p].Speed = float(speed[pos.index(p)])
        delays = self._get_speed_intervals_all()
        regs = pack_int32_hi_lo([int(x) for x in delays])
        return [
            (False, AO_SPEED_BACK_BASE, regs),
            (False, AO_SPEED_FORW_BASE, regs),
        ]

    def PrepareSetSpeedOne(self, pos: int, speed: float):
        return self.PrepareSetSpeed(pos, speed)

    def PrepareSetSpeedAndVolumeToMove(self, current_positions, pos, speed, volumes):
        """
        speed == 0 -> pump does not move: target = current position, its speed register keeps
        the previous value. Negative speed is treated as abs(speed) (direction comes from target).
        """
        if isinstance(pos, int):
            pos, speed, volumes = [pos], [speed], [volumes]
        moves: dict[int, float] = {}
        for p, sp, v in zip(pos, speed, volumes):
            p = int(p)
            if self.active_syringes[p] != 1 or self.syringes[p] is None:
                continue
            sp = abs(float(sp))
            if sp == 0:
                moves.pop(p, None)
                continue
            self.syringes[p].Speed = sp
            moves[p] = float(v)
        delays = self._get_speed_intervals_all()
        regs_speed = pack_int32_hi_lo([int(x) for x in delays])
        tgt_ticks = [0] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                if i in moves:
                    t = self.convertVolumeToTiks(i, moves[i])
                    t = self.ValidatePosition(i, t)
                    self.syringes[i].VolumeWork = self.convertTiksToVolume(i, t)
                    tgt_ticks[i] = int(t)
                else:
                    tgt_ticks[i] = int(current_positions[i])
            else:
                tgt_ticks[i] = 0
        regs_pos = pack_int32_hi_lo([int(x) for x in tgt_ticks])
        return [
            (False, AO_SPEED_BACK_BASE, regs_speed),
            (False, AO_SPEED_FORW_BASE, regs_speed),
            (False, AO_POS_FOLLOW_BASE, regs_pos),
        ]

    def PrepareMove(self, current_positions, groups, single_write: bool = False):
        """
        groups: iterable of (pumps, speed, volume)
            pumps  - int | list/tuple of int | "all" (all active pumps)
            speed  - µL/s, >= 0; 0 = pump stands (target = current position, volume ignored)
            volume - absolute syringe position in µL, 0..maxVolume
        Pumps not listed or with speed 0 keep their current position and their last speed
        (interval 0 means MAX speed for the controller, so 0 is never written as a speed).
        Raises MFError before anything is sent if any group is invalid.
        Returns (packets, targets_ul) where targets_ul = {pump: target µL after tick rounding}.
        """
        n = self.pumps_count
        if len(current_positions) != n:
            raise MFError(f"expected {n} current positions, got {len(current_positions)}")
        active = [i for i in range(n) if self.active_syringes[i] == 1 and self.syringes[i] is not None]
        if not groups:
            raise MFError("move: no groups given")

        owner: dict[int, int] = {}
        plan: dict[int, tuple[float, int]] = {}
        for g_idx, group in enumerate(groups, start=1):
            if not isinstance(group, (tuple, list)) or len(group) != 3:
                raise MFError(f"group {g_idx}: expected (pumps, speed, volume), got {group!r}")
            pumps, speed, volume = group

            if isinstance(pumps, str):
                if pumps != "all":
                    raise MFError(f"group {g_idx}: unknown pumps selector {pumps!r} (use 'all')")
                pump_list = list(active)
            elif isinstance(pumps, (list, tuple)):
                if not pumps:
                    raise MFError(f"group {g_idx}: empty pump list")
                pump_list = list(pumps)
            else:
                pump_list = [pumps]

            try:
                speed = float(speed)
                volume = float(volume)
            except (TypeError, ValueError):
                raise MFError(f"group {g_idx}: speed and volume must be numbers")
            if not speed >= 0:
                raise MFError(f"group {g_idx}: speed must be >= 0, got {speed}")

            for p in pump_list:
                if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
                    raise MFError(f"group {g_idx}: pump index must be int, got {p!r}")
                p = int(p)
                if not 0 <= p < n:
                    raise MFError(f"group {g_idx}: pump {p} out of range 0..{n - 1}")
                if p not in active:
                    raise MFError(f"group {g_idx}: pump {p} is disabled in config")
                if p in owner:
                    raise MFError(f"pump {p} is listed in groups {owner[p]} and {g_idx}")
                owner[p] = g_idx
                if speed == 0:
                    plan[p] = (0.0, int(current_positions[p]))
                    continue
                max_v = float(self.syringes[p].parameters.volumeS)
                if not 0 <= volume <= max_v:
                    raise MFError(f"group {g_idx}: pump {p} volume {volume} out of range 0..{max_v:g} µL")
                ticks = self.convertVolumeToTiks(p, volume)
                if ticks > self.syringes[p].parameters.MaxTick:
                    ticks = self.syringes[p].parameters.MaxTick
                plan[p] = (speed, int(ticks))

        targets_ul: dict[int, float] = {}
        for p, (speed, ticks) in plan.items():
            if speed > 0:
                self.syringes[p].Speed = speed
            self.syringes[p].VolumeWork = self.convertTiksToVolume(p, ticks)
            targets_ul[p] = self.syringes[p].VolumeWork

        intervals = self._get_speed_intervals_all()
        targets = [0] * n
        for i in active:
            targets[i] = plan[i][1] if i in plan else int(current_positions[i])

        regs_speed = pack_int32_hi_lo(intervals)
        regs_pos = pack_int32_hi_lo(targets)
        contiguous = (
            AO_SPEED_FORW_BASE == AO_SPEED_BACK_BASE + 2 * n
            and AO_POS_FOLLOW_BASE == AO_SPEED_FORW_BASE + 2 * n
        )
        if single_write and contiguous:
            packets = [(False, AO_SPEED_BACK_BASE, regs_speed + regs_speed + regs_pos)]
        else:
            packets = [
                (False, AO_SPEED_BACK_BASE, regs_speed),
                (False, AO_SPEED_FORW_BASE, regs_speed),
                (False, AO_POS_FOLLOW_BASE, regs_pos),
            ]
        return packets, targets_ul

    def PrepareSetVolumeToMove(self, current_positions, pos, volumes):
        if isinstance(pos, int):
            pos, volumes = [pos], [volumes]
        tgt_ticks = [0] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                if i in pos:
                    v = float(volumes[pos.index(i)])
                    t = self.convertVolumeToTiks(i, v)
                    t = self.ValidatePosition(i, t)
                    self.syringes[i].VolumeWork = self.convertTiksToVolume(i, t)
                    tgt_ticks[i] = int(t)
                else:
                    tgt_ticks[i] = int(current_positions[i])
            else:
                tgt_ticks[i] = 0
        regs_pos = pack_int32_hi_lo([int(x) for x in tgt_ticks])
        return [(False, AO_POS_FOLLOW_BASE, regs_pos)]

    def _motor_on_with_pos(self, pos_list, state: bool):
        states = self._get_motor_on_all()
        for p in pos_list:
            if self.active_syringes[p] == 1 and self.syringes[p] is not None:
                states[p] = bool(state)
                if state:
                    self.syringes[p].start()
                else:
                    self.syringes[p].stop()
        return states

    def PrepareCalibrate(self, pos="all active"):
        if isinstance(pos, int):
            pos = [pos]
        if pos == "all active":
            pos = [
                i for i in range(self.pumps_count)
                if self.active_syringes[i] == 1 and self.syringes[i] is not None
            ]
        speeds = []
        for p in pos:
            s = self.syringes[p]
            speeds.append(round(s.parameters.MaxTick * s.parameters.VolumeTick / 20))
        maxpos = [0] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                maxpos[i] = int(self.syringes[i].parameters.MaxTick)
        regs_max = pack_int32_hi_lo(maxpos)
        cal_flags = [False] * self.pumps_count
        for p in pos:
            cal_flags[p] = True
        packets = [
            (True, COIL_MOTOR_ON_BASE, self._motor_on_with_pos(pos, True)),
            (False, AO_POS_MAX_BASE, regs_max),
            (True, COIL_CALIB_BASE, cal_flags),
        ]
        return pos, speeds, packets

    def PrepareCalibrateOne(self, pos: int):
        speed = round(
            self.syringes[pos].parameters.MaxTick
            * self.syringes[pos].parameters.VolumeTick
            / 20
        )
        maxpos = [0] * self.pumps_count
        for i in range(self.pumps_count):
            if self.active_syringes[i] == 1 and self.syringes[i] is not None:
                maxpos[i] = int(self.syringes[i].parameters.MaxTick)
        regs_max = pack_int32_hi_lo(maxpos)
        cal_one = [False] * self.pumps_count
        cal_one[pos] = True
        packets = [
            (True, COIL_MOTOR_ON_BASE, self._motor_on_with_pos([pos], True)),
            (False, AO_POS_MAX_BASE, regs_max),
            (True, COIL_CALIB_BASE, cal_one),
        ]
        return speed, packets

    def DumpStatus(self, positions: list[int]) -> str:
        """Legacy multi-line table (kept for old notebook cells). Prefer format_status()."""
        return self.format_status(positions)

    def format_status(self, positions: list[int]) -> str:
        """
        Compact status for UI / notebook:
          #  name   motor valve     Vnow     Vtgt   speed    ETA
          0  TEOS     ON   WORK   1234.50  5000.00  150.00  00:25.00
        """
        lines = [
            f"{'#':>2}  {'name':<8} {'motor':>5} {'valve':>5} "
            f"{'Vnow':>8} {'Vtgt':>8} {'speed':>7} {'ETA':>8}"
        ]
        lines.append("-" * len(lines[0]))
        for i in range(self.pumps_count):
            if self.active_syringes[i] != 1 or self.syringes[i] is None:
                continue
            s = self.syringes[i]
            cur = float(self.convertTiksToVolume(i, positions[i]))
            tgt = float(s.VolumeWork)
            spd = float(s.Speed)
            motor = "ON" if s.MotorWork else "OFF"
            valve = "FILL" if s.ValveMode else "WORK"
            rem = tgt - cur
            if abs(spd) > 1e-6:
                sec = abs(rem) / abs(spd)
                eta = f"{int(sec // 60):02d}:{sec % 60:05.2f}"
            else:
                eta = "--:--"
            lines.append(
                f"{i:>2}  {str(s.Name)[:8]:<8} {motor:>5} {valve:>5} "
                f"{cur:8.2f} {tgt:8.2f} {spd:7.2f} {eta:>8}"
            )
        if len(lines) == 2:
            lines.append("(no active pumps)")
        return "\n".join(lines)


# =============================================================================
# Modbus link (rewritten: safe reconnect, probe, no auto-reconnect storm)
# =============================================================================

class _ModbusLink:
    """
    Async Modbus RTU over serial. Safe to open/close repeatedly.

    ``_owners`` lets a new MF reclaim COM after Jupyter re-runs
    ``MF = MF(...); await MF.connect()`` when the old object still holds the port.
    """

    _owners: dict[str, "_ModbusLink"] = {}

    def __init__(self, baudrate: int = 115200, timeout: float = 0.7):
        self.port_name = ""
        self.modbus_client: AsyncModbusSerialClient | None = None
        self.baudrate = baudrate
        self.bytesize = 8
        self.parity = "N"
        self.stopbits = 1
        self.timeout = timeout
        # Baseline gap (was raised to 0.08 and broke nothing useful; keep 0.01).
        self.min_gap_s = 0.01
        self._last_io_ms = 0
        self.debug = False

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    async def _sleep_gap(self):
        dt = (self._now_ms() - self._last_io_ms) / 1000.0
        if dt < self.min_gap_s:
            await asyncio.sleep(self.min_gap_s - dt)

    def _touch(self):
        self._last_io_ms = self._now_ms()

    def _require(self):
        if self.modbus_client is None:
            raise MFConnectionError("Not connected. Call await MF.connect() first.")

    def _serial_port(self):
        """Underlying pyserial handle if pymodbus still exposes it."""
        c = self.modbus_client
        if c is None:
            return None
        for attr in ("socket", "serial", "transport"):
            obj = getattr(c, attr, None)
            if obj is None:
                continue
            if hasattr(obj, "reset_input_buffer") or hasattr(obj, "dtr"):
                return obj
            ser = getattr(obj, "serial", None)
            if ser is not None:
                return ser
        return None

    def flush_rx(self) -> None:
        """Drop stale Modbus replies so the next request is not mismatched."""
        ser = self._serial_port()
        if ser is None:
            return
        try:
            if hasattr(ser, "reset_input_buffer"):
                ser.reset_input_buffer()
            if hasattr(ser, "reset_output_buffer"):
                ser.reset_output_buffer()
        except Exception:
            pass

    @property
    def connected(self) -> bool:
        c = self.modbus_client
        if c is None:
            return False
        if hasattr(c, "connected"):
            return bool(c.connected)
        fn = getattr(c, "is_socket_open", None)
        return bool(fn()) if callable(fn) else False

    def _adopt(self, other: "_ModbusLink") -> str:
        """Steal an already-open Modbus client (no port reopen)."""
        if other is self:
            return self.port_name
        com = getattr(other, "port_name", "") or ""
        client = getattr(other, "modbus_client", None)
        if not com or client is None:
            raise MFConnectionError("cannot reclaim: previous MF link has no open port")
        self.modbus_client = client
        self.port_name = com
        other.modbus_client = None
        other.port_name = ""
        _ModbusLink._owners[com] = self
        print(f"[MF] reclaimed {com} from previous MF connection (no reopen)")
        self._touch()
        return com

    async def close(self):
        """Release Modbus + underlying serial. Windows often keeps COM locked if
        only ctx.close() ran after a ModbusIOException (CLOSING CONNECTION)."""
        import asyncio
        import inspect

        com = self.port_name
        client = self.modbus_client
        try:
            if client is not None:
                # Prefer pymodbus close only — walking transport.serial.close() can
                # re-enter connection_lost callbacks and blow the stack on Windows.
                close = getattr(client, "close", None)
                if close is not None:
                    try:
                        res = close()
                        if inspect.isawaitable(res):
                            await res
                    except Exception as e:
                        if self.debug:
                            print(f"[MF] close() warning: {e}")
                # Best-effort: drop pyserial handle if still exposed.
                try:
                    ser = getattr(client, "socket", None) or getattr(client, "serial", None)
                    if ser is not None and callable(getattr(ser, "close", None)):
                        ser.close()
                except Exception:
                    pass
                await asyncio.sleep(0.15)
        except Exception as e:
            if self.debug:
                print(f"[MF] close() warning: {e}")
        finally:
            self.modbus_client = None
            self.port_name = ""
            if com and _ModbusLink._owners.get(com) is self:
                _ModbusLink._owners.pop(com, None)

    async def open(self, com: str) -> None:
        """Open port. On failure leaves link clean. Reclaims if busy by a prior MF link."""
        owner = _ModbusLink._owners.get(com)
        if owner is not None and owner is not self and owner.connected:
            await self.close()
            self._adopt(owner)
            return

        await self.close()
        self.port_name = com
        kwargs = dict(
            port=com,
            baudrate=self.baudrate,
            bytesize=self.bytesize,
            parity=self.parity,
            stopbits=self.stopbits,
            timeout=self.timeout,
        )
        try:
            self.modbus_client = AsyncModbusSerialClient(
                **kwargs,
                reconnect_delay=0,
                reconnect_delay_max=0,
                # 1 was too brittle: one missed frame → CLOSING CONNECTION + COM lock
                retries=3,
            )
        except TypeError:
            self.modbus_client = AsyncModbusSerialClient(**kwargs)

        try:
            ok = await self.modbus_client.connect()
        except Exception as e:
            await self.close()
            owner = _ModbusLink._owners.get(com)
            if owner is not None and owner is not self and owner.connected:
                self._adopt(owner)
                return
            raise MFConnectionError(f"Cannot open {com}: {e}", e)

        if not ok:
            await self.close()
            owner = _ModbusLink._owners.get(com)
            if owner is not None and owner is not self and owner.connected:
                self._adopt(owner)
                return
            raise MFConnectionError(
                f"Cannot open {com}. Check: port busy (close other notebook), "
                f"device power, baudrate={self.baudrate}."
            )

        try:
            ser = self._serial_port()
            if ser is not None:
                if hasattr(ser, "dtr"):
                    ser.dtr = False
                if hasattr(ser, "rts"):
                    ser.rts = False
                if hasattr(ser, "reset_input_buffer"):
                    ser.reset_input_buffer()
                if hasattr(ser, "reset_output_buffer"):
                    ser.reset_output_buffer()
        except Exception:
            pass

        _ModbusLink._owners[com] = self
        self._touch()

    async def read_holding_registers(self, address: int, count: int, device_id: int = 1):
        await self._sleep_gap()
        self._require()
        rr = await self.modbus_client.read_holding_registers(
            address=address, count=count, device_id=device_id
        )
        self._touch()
        return rr

    async def write_registers(self, address: int, values, device_id: int = 1):
        await self._sleep_gap()
        self._require()
        rr = await self.modbus_client.write_registers(
            address=address, values=values, device_id=device_id
        )
        self._touch()
        return rr

    async def read_coils(self, address: int, count: int, device_id: int = 1):
        await self._sleep_gap()
        self._require()
        rr = await self.modbus_client.read_coils(
            address=address, count=count, device_id=device_id
        )
        self._touch()
        return rr

    async def write_coils(self, address: int, values, device_id: int = 1):
        await self._sleep_gap()
        self._require()
        rr = await self.modbus_client.write_coils(
            address=address, values=values, device_id=device_id
        )
        self._touch()
        return rr

    async def read_discrete_inputs(self, address: int, count: int, device_id: int = 1):
        await self._sleep_gap()
        self._require()
        rr = await self.modbus_client.read_discrete_inputs(
            address=address, count=count, device_id=device_id
        )
        self._touch()
        return rr

    async def probe_is_mf(self, com: str, n_regs: int = 16) -> tuple[bool, str]:
        """
        Open port, try Modbus read of position registers.
        On success leaves link open; on failure always closes.
        """
        owner = _ModbusLink._owners.get(com)
        if owner is not None and owner is not self and owner.connected:
            await self.close()
            self._adopt(owner)
        else:
            try:
                await self.open(com)
            except MFConnectionError as e:
                return False, str(e.message)

        try:
            # Give USB-CDC a beat after open (STM32 heads need this sometimes).
            await asyncio.sleep(0.2)
            rr = await asyncio.wait_for(
                self.read_holding_registers(AO_POS_CUR_BASE, n_regs, device_id=1),
                timeout=max(3.5, float(self.timeout) * 4 + 0.5),
            )
        except Exception as e:
            await self.close()
            return False, f"no Modbus response ({e!r})"

        if rr is None or getattr(rr, "isError", lambda: False)():
            await self.close()
            return False, "Modbus error / not MF"

        regs = getattr(rr, "registers", None)
        if not regs or len(regs) < n_regs:
            await self.close()
            return False, f"unexpected register count ({0 if not regs else len(regs)})"

        return True, "ok"


# =============================================================================
# MF client (constructor separate from connect)
# =============================================================================

class MF:
    """
    MultiFluid pump client.

    Create without connecting:
        mf = MF("sample_config.yml")
        mf = MF("sample_config.yml", names={0: "TEOS", 1: "AG"})  # optional

    Connect (finds correct COM by Modbus probe; safe to retry):
        await mf.connect()
        await mf.connect("COM8")
        await mf.connect(exclude=["COM10"])
        await mf.connect(printer=printer)

    Notebook re-run: ``MF = MF(...); await MF.connect()`` reclaims the previous
    open COM without reopening. Live printer ports are skipped automatically.
    """

    def __init__(
        self,
        config: Union[str, dict, os.PathLike] = "sample_config.yml",
        names: Union[dict[int, str], list[str], None] = None,
        baudrate: int = 115200,
    ):
        cfg = load_config(config)
        self.device = PumpDevice(cfg)
        self._link = _ModbusLink(baudrate=baudrate)
        self.com = "none"
        self.messenger = self._link
        # move(): the controller does not answer a single 48-register write, so use 3 writes
        self.move_single_write = False
        self.runner = None   # ScheduleRunner, if any
        self.printer = None  # Printer3DClient, if any
        self.response_devices: List[Any] = []  # ResponseDevice instances (Ocean, …)
        self._aio_loop: asyncio.AbstractEventLoop | None = None
        self._modbus_lock: asyncio.Lock | None = None
        if names is not None:
            self.rename(names)

    def _ensure_modbus_lock(self) -> asyncio.Lock:
        """Serialize Modbus I/O (status window + schedule share one client)."""
        if self._modbus_lock is None:
            self._modbus_lock = asyncio.Lock()
        return self._modbus_lock

    def bind_aio_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Remember the Jupyter/asyncio loop for status_window thread callbacks."""
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        self._aio_loop = loop

    def attach(self, *, runner=None, printer=None, response_devices=None):
        """Remember schedule / printer / response devices for stop / pause / signals."""
        if runner is not None:
            self.runner = runner
        if printer is not None:
            self.printer = printer
        if response_devices is not None:
            if isinstance(response_devices, (list, tuple)):
                for dev in response_devices:
                    self.attach_response_device(dev)
            else:
                self.attach_response_device(response_devices)
        return self

    def attach_response_device(self, device) -> "MF":
        """Attach a ResponseDevice (idempotent)."""
        if device is None:
            return self
        if device not in self.response_devices:
            self.response_devices.append(device)
        # Ocean can pause/close this MF's status window around sync USB / tuner.
        bind = getattr(device, "bind_mf", None)
        if callable(bind):
            try:
                bind(self)
            except Exception:
                pass
        return self

    async def notify_response_devices(self, event: str, **ctx) -> None:
        """
        Emit a lifecycle signal to attached response devices.

        Optional ``device_kinds`` in ctx (e.g. ``("ocean",)`` or ``("pilatus",)``)
        filters which devices receive the event. When omitted, all devices
        are notified — same as before (UV-only notebooks unchanged).

        Sync handlers run on the *current* thread (not to_thread):
        seabreeze USB and Jupyter ``input()`` are not safe across threads —
        that was crashing the notebook kernel on calibrate + capture.
        Long async handlers (e.g. Ocean.on_acquire) may still offload themselves.
        """
        method_name = f"on_{event}"
        payload = dict(ctx)
        payload.setdefault("mf", self)
        payload.setdefault("event", event)
        allowed = payload.pop("device_kinds", None)
        if allowed is not None:
            if isinstance(allowed, str):
                allowed_set = {allowed.strip().lower()}
            else:
                allowed_set = {str(x).strip().lower() for x in allowed}
        else:
            allowed_set = None
        for device in list(self.response_devices):
            if allowed_set is not None:
                if _response_device_kind(device) not in allowed_set:
                    continue
            handler = getattr(device, method_name, None)
            if handler is None or not callable(handler):
                continue
            try:
                if inspect.iscoroutinefunction(handler):
                    await handler(payload)
                else:
                    result = handler(payload)
                    if inspect.isawaitable(result):
                        await result
            except Exception as e:
                print(
                    f"[MF] response_device {type(device).__name__}.{method_name} "
                    f"failed: {e}"
                )

    async def signal_calibrate(self, kind: str, **ctx) -> None:
        """
        Explicit calibration signal for attached response devices.

        kind: \"dark\" | \"background\"
        Example: await mf.signal_calibrate(\"background\") during wash.
        Devices must not guess calibration timing from pump rows.

        Pauses the status window around Ocean USB unless already paused
        (e.g. by ScheduleRunner / MFHeads).
        """
        kind = str(kind).strip().lower()
        if kind not in ("dark", "background"):
            raise ValueError(f"unknown calibrate kind {kind!r}; use 'dark' or 'background'")
        # Manual calibrate always re-takes (force). Auto schedule calibrate_dark
        # skips if already set — see OceanSpectrometer.on_calibrate_dark.
        ctx = dict(ctx)
        ctx.setdefault("force", True)
        async with self.ocean_usb_section():
            await self.notify_response_devices(f"calibrate_{kind}", **ctx)

    async def signal_acquire(self, **ctx) -> None:
        """
        Run one UV-Vis acquire session on all response devices that implement it.
        Blocks until each device reports acquire finished (done / stopped / error).
        Acquire length comes from device settings (n_scans / duration), not from ctx time.

        Pauses the status window around Ocean USB unless already paused.
        """
        async with self.ocean_usb_section():
            await self.notify_response_devices("acquire", **ctx)

    def rename(self, names: Union[dict[int, str], list[str], tuple]):
        if isinstance(names, (list, tuple)):
            name_dict = {i: str(n) for i, n in enumerate(names)}
        else:
            name_dict = {int(k): str(v) for k, v in names.items()}
        self.device.SetSyringeNames(name_dict)

    def SetSyringeNames(self, name_dict: dict[int, str]):
        self.rename(name_dict)

    def About(self):
        return self.device.About()

    @property
    def connected(self) -> bool:
        return self._link.connected

    @property
    def debug(self) -> bool:
        return self._link.debug

    @debug.setter
    def debug(self, value: bool):
        self._link.debug = bool(value)

    @staticmethod
    def list_ports() -> list[dict]:
        out = []
        for p in serial.tools.list_ports.comports():
            out.append({
                "device": p.device,
                "description": p.description,
                "hwid": p.hwid,
                "vid": p.vid,
                "pid": p.pid,
                "serial_number": p.serial_number,
            })
        return out

    @staticmethod
    def resolve_com_by_serial(serial_number: str) -> str:
        """Map USB serial_number → current COM port name. Raises if missing/ambiguous."""
        sn = str(serial_number or "").strip()
        if not sn:
            raise MFConnectionError("serial_number is empty")
        hits = [
            p for p in MF.list_ports()
            if str(p.get("serial_number") or "").strip() == sn
        ]
        if not hits:
            visible = [
                (p["device"], p.get("serial_number"))
                for p in MF.list_ports()
            ]
            raise MFConnectionError(
                f"No COM port with serial_number={sn!r}. Visible: {visible}"
            )
        if len(hits) > 1:
            raise MFConnectionError(
                f"Ambiguous serial_number={sn!r} on {[h['device'] for h in hits]}"
            )
        return str(hits[0]["device"])

    def port_meta(self, com: str | None = None) -> dict:
        """USB/COM metadata for ``com`` (default: this MF's connected port)."""
        target = com or (None if self.com in (None, "", "none") else self.com)
        if not target:
            return {
                "device": None,
                "description": None,
                "hwid": None,
                "vid": None,
                "pid": None,
                "serial_number": None,
            }
        for p in self.list_ports():
            if p.get("device") == target:
                return dict(p)
        return {
            "device": target,
            "description": None,
            "hwid": None,
            "vid": None,
            "pid": None,
            "serial_number": None,
        }

    def identity(self) -> dict:
        """Stable identity of the connected head (COM + USB serial_number if any)."""
        meta = self.port_meta()
        return {
            "com": None if self.com in (None, "", "none") else self.com,
            "connected": bool(self.connected),
            "serial_number": meta.get("serial_number"),
            "vid": meta.get("vid"),
            "pid": meta.get("pid"),
            "hwid": meta.get("hwid"),
            "description": meta.get("description"),
        }

    async def connect_by_serial(
        self,
        serial_number: str,
        *,
        exclude=None,
        printer=None,
        set_valves_work: bool = True,
        pause_status: bool = True,
    ) -> str:
        """Connect to the COM that currently exposes ``serial_number`` (no probe scan)."""
        com = self.resolve_com_by_serial(serial_number)
        return await self.connect(
            com,
            exclude=exclude,
            printer=printer,
            search=False,
            set_valves_work=set_valves_work,
            pause_status=pause_status,
        )

    def _exclude_set(self, exclude, printer) -> set[str]:
        ex: set[str] = set()
        if exclude:
            if isinstance(exclude, str):
                ex.add(exclude)
            else:
                ex.update(str(x) for x in exclude)
        # explicit printer=... or already attached on this MF
        use_printer = printer if printer is not None else self.printer
        if use_printer is not None:
            for attr in ("port_name", "port"):
                v = getattr(use_printer, attr, None)
                if isinstance(v, str) and v:
                    ex.add(v)
        # any live Printer3DClient in this process (notebook re-run)
        owners = getattr(Printer3DClient, "_owners", None)
        if isinstance(owners, dict):
            for com, owner in list(owners.items()):
                live = getattr(Printer3DClient, "_live_port_name", None)
                if callable(live):
                    if live(owner):
                        ex.add(com)
                elif isinstance(com, str) and com:
                    ex.add(com)
        return ex

    def _candidate_ports(self, prefer: str | None, exclude: set[str]) -> list[str]:
        available = [p.device for p in serial.tools.list_ports.comports()]
        ordered: list[str] = []
        if prefer and prefer not in exclude:
            ordered.append(prefer)
        for d in available:
            if d in exclude:
                print(f"[MF] {d}: excluded (printer/busy list), skipped")
                continue
            if d not in ordered:
                ordered.append(d)
        if prefer and prefer not in exclude and prefer not in available:
            if prefer not in ordered:
                ordered.insert(0, prefer)
        return ordered

    async def _pause_status_for_modbus(self) -> None:
        """Ocean-style: soft → short wait → hard (don't block connect for seconds)."""
        holder = getattr(self, "_status_window_holder", None)
        if not isinstance(holder, dict):
            return
        # Nothing in flight → return immediately (was adding ~1–2s before head B).
        fut = holder.get("fut")
        fut_alive = fut is not None and not fut.done()
        if not (holder.get("busy") or holder.get("draining") or fut_alive):
            self.pause_status_poll(True, hard=True)
            return
        self.pause_status_poll(True, hard=False)
        await self._wait_status_poll_idle(0.6)
        self.pause_status_poll(True, hard=True)
        await self._wait_status_poll_idle(0.5)
        try:
            self._link.flush_rx()
        except Exception:
            pass

    @asynccontextmanager
    async def _exclusive_modbus(self):
        """
        Pause status-window poll for the duration of a manual Modbus command.

        Without this, status A+B keeps reading coils/positions on the same COM
        while ``move``/``Start`` wait on the lock → UI looks frozen and move
        feels many seconds slow.
        """
        already = self.status_poll_blocked()
        if not already:
            await self._pause_status_for_modbus()
        try:
            yield
        finally:
            if not already:
                self.pause_status_poll(False)

    async def disconnect(self, *, pause_status: bool = True):
        if pause_status:
            await self._pause_status_for_modbus()
        try:
            # Wait out any in-flight status()/schedule Modbus under the lock.
            async with self._ensure_modbus_lock():
                await self._link.close()
                self.com = "none"
        finally:
            if pause_status:
                self.pause_status_poll(False)
        print("[MF] disconnected")

    async def connect(
        self,
        port: str | None = None,
        *,
        exclude=None,
        printer=None,
        search: bool = True,
        set_valves_work: bool = True,
        pause_status: bool = True,
    ) -> str:
        """
        One command: connect to MF by Modbus probe.

        Safe to call again after failure (closes previous attempt).
        Reclaims COM held by a previous MF instance in this process.

        Pauses the Tk status-window Modbus poll for the duration (unless
        ``pause_status=False`` — used by ``MFHeads.connect_saved`` which
        pauses once for all heads). Soft→wait_idle→hard so an in-flight
        status FC3 cannot collide with valve FC15 on the same COM.
        """
        if pause_status:
            await self._pause_status_for_modbus()
        try:
            # Hold lock across close→probe→valve setup so status cannot
            # interleave once resume happens (and schedule cannot either).
            async with self._ensure_modbus_lock():
                await self._link.close()
                self.com = "none"

                ex = self._exclude_set(exclude, printer)

                if port is None and not search:
                    raise MFConnectionError("port is required when search=False")

                if search:
                    candidates = self._candidate_ports(port, ex)
                else:
                    if port in ex:
                        raise MFConnectionError(f"Port {port} is excluded (printer?)")
                    candidates = [port]

                if not candidates:
                    ports = self.list_ports()
                    raise MFConnectionError(
                        "No COM ports to try. "
                        f"Visible: {[p['device'] for p in ports] or 'none'}. "
                        f"Excluded: {sorted(ex) or 'none'}."
                    )

                errors: list[str] = []
                for com in candidates:
                    print(f"[MF] probing {com} ...")
                    ok, reason = await self._link.probe_is_mf(
                        com, n_regs=self.device.pumps_count * 2
                    )
                    if not ok:
                        print(f"[MF] {com}: {reason}")
                        errors.append(f"{com}: {reason}")
                        continue

                    self.com = com
                    self.bind_aio_loop()
                    print(f"[MF] connected: {com}")
                    if printer is not None:
                        self.attach(printer=printer)
                    try:
                        # Unlocked helpers: we already hold _modbus_lock.
                        await self._valve_set_manual_unlocked(1)
                        if set_valves_work:
                            for i in range(self.device.pumps_count):
                                if self.device.active_syringes[i]:
                                    await self._valve_change_one_unlocked(i, 0)
                            print("[MF] valves -> WORK (state=0)")
                    except Exception as e:
                        await self._link.close()
                        self.com = "none"
                        errors.append(f"{com}: setup failed ({e!r})")
                        continue
                    return com

                raise MFConnectionError("MF not found.\n  " + "\n  ".join(errors))
        finally:
            if pause_status:
                self.pause_status_poll(False)

    async def Connect(self, com: str):
        return await self.connect(com)

    async def FindPortAndConnect(self, port_glob: str = "*"):
        return await self.connect()

    async def write_coils(self, address: int, values: list[Any]):
        async with self._ensure_modbus_lock():
            return await self._link.write_coils(address, values, device_id=1)

    async def write_registers_u16(self, address: int, values_u16: list[int]):
        vals = [_u16(v) for v in values_u16]
        async with self._ensure_modbus_lock():
            return await self._link.write_registers(address, vals, device_id=1)

    async def read_holding_u16(self, address: int, count_u16: int) -> list[int]:
        async with self._ensure_modbus_lock():
            rr = await self._link.read_holding_registers(
                address=address, count=count_u16, device_id=1
            )
        if rr is None or (callable(getattr(rr, "isError", None)) and rr.isError()):
            raise MFError(f"Modbus read_holding failed @ {address}: {rr!r}")
        regs = getattr(rr, "registers", None)
        if not regs:
            raise MFError(f"Modbus read_holding empty @ {address}")
        return [int(x) & 0xFFFF for x in regs]

    async def read_coils(self, address: int, count: int) -> list[bool]:
        async with self._ensure_modbus_lock():
            rr = await self._link.read_coils(address=address, count=count, device_id=1)
        if rr is None or (callable(getattr(rr, "isError", None)) and rr.isError()):
            raise MFError(f"Modbus read_coils failed @ {address}: {rr!r}")
        bits = getattr(rr, "bits", None)
        if bits is None:
            raise MFError(f"Modbus read_coils empty @ {address}")
        return [bool(x) for x in bits[:count]]

    async def read_discrete_inputs(self, address: int, count: int) -> list[bool]:
        async with self._ensure_modbus_lock():
            rr = await self._link.read_discrete_inputs(
                address=address, count=count, device_id=1
            )
        if rr is None or (callable(getattr(rr, "isError", None)) and rr.isError()):
            raise MFError(f"Modbus read_discrete failed @ {address}: {rr!r}")
        bits = getattr(rr, "bits", None)
        if bits is None:
            raise MFError(f"Modbus read_discrete empty @ {address}")
        return [bool(x) for x in bits[:count]]

    async def _write_coils_unlocked(self, address: int, values: list[Any]):
        """Caller must already hold ``_ensure_modbus_lock()`` (connect path)."""
        return await self._link.write_coils(address, values, device_id=1)

    async def _valve_set_manual_unlocked(self, a: int):
        for is_coil, addr, vals in self.device.PrepareValveSetManual(a):
            if is_coil:
                await self._write_coils_unlocked(addr, vals)

    async def _valve_change_one_unlocked(self, pos: int, action: int):
        for is_coil, addr, vals in self.device.PrepareValveChangeOne(pos, action):
            await self._write_coils_unlocked(addr, vals)

    async def ValveSetManual(self, a: int):
        for is_coil, addr, vals in self.device.PrepareValveSetManual(a):
            if is_coil:
                await self.write_coils(addr, vals)

    async def ValveChange(self, pos, action):
        for is_coil, addr, vals in self.device.PrepareValveChange(pos, action):
            await self.write_coils(addr, vals)

    async def ValveChangeOne(self, pos: int, action: int):
        for is_coil, addr, vals in self.device.PrepareValveChangeOne(pos, action):
            await self.write_coils(addr, vals)

    async def valves_open(self, pumps=None):
        """All active valves (or given pumps) -> OPEN. ElectroValve: 1 = fill syringe."""
        for _, addr, vals in self.device.PrepareValves(pumps, opened=True):
            await self.write_coils(addr, vals)

    async def valves_close(self, pumps=None):
        """All active valves (or given pumps) -> CLOSE. ElectroValve: 0 = to system."""
        for _, addr, vals in self.device.PrepareValves(pumps, opened=False):
            await self.write_coils(addr, vals)

    @property
    def valves(self) -> list[Valve | None]:
        return self.device.valves

    async def GetValveStates(self) -> list[bool]:
        """Read valve coils 19.. True=FILL(1), False=WORK(0)."""
        return await self.read_coils(COIL_VALVE_STATE_BASE, self.device.pumps_count)

    async def Start(self, pos="all", *, force: bool = False):
        """
        Manual mode: turn motors ON.
        Forbidden while a schedule is running or paused (unless force=True for runner internals).
        """
        if not force:
            blocked = self._manual_blocked_by_schedule()
            if blocked:
                raise MFError(blocked)
        async with self._exclusive_modbus():
            for is_coil, addr, vals in self.device.PrepareStart(pos):
                await self.write_coils(addr, vals)

    async def start(self, pos="all", *, force: bool = False):
        return await self.Start(pos, force=force)

    async def StartOne(self, pos: int):
        await self.Start(pos)

    def _manual_blocked_by_schedule(self) -> str | None:
        """Start/manual jog must not fight an active schedule."""
        if not self.schedule_running:
            return None
        runner = self.runner
        paused = (
            runner is not None
            and hasattr(runner, "_pause_evt")
            and not runner._pause_evt.is_set()
        )
        if paused:
            return (
                "Schedule is on pause. Use MF.resume() to continue or "
                "await MF.stop() to end — not Start()."
            )
        return (
            "Schedule is running. Use MF.pause()/MF.resume() or "
            "await MF.stop() — not Start()."
        )

    @property
    def schedule_paused(self) -> bool:
        r = self.runner
        return (
            self.schedule_running
            and r is not None
            and hasattr(r, "_pause_evt")
            and not r._pause_evt.is_set()
        )

    def pause(self):
        """System pause: freeze schedule and immediately stop pumps + printer."""
        runner = self.runner
        if runner is None:
            print("[MF] pause: no schedule attached")
            return
        runner.pause()
        print("[MF] pause")

    def resume(self):
        """System resume after pause."""
        runner = self.runner
        if runner is None:
            print("[MF] resume: no schedule attached")
            return
        runner.resume()
        print("[MF] resume")

    async def Stop(self, pos="all"):
        """Manual mode: turn motors OFF only (does not touch schedule / printer)."""
        async with self._exclusive_modbus():
            for is_coil, addr, vals in self.device.PrepareStop(pos):
                await self.write_coils(addr, vals)

    async def StopOne(self, pos: int):
        await self.Stop(pos)

    async def stop(self):
        """
        System stop: schedule -> motors -> printer.
        Use this for emergency / end of work. For manual pump jogging use Stop() (capital S).
        """
        errors: list[str] = []
        runner = self.runner
        if runner is not None:
            try:
                runner.stop(emergency=True)
            except TypeError:
                try:
                    runner.stop()
                except Exception as e:
                    errors.append(f"runner: {e}")
            except Exception as e:
                errors.append(f"runner: {e}")
        try:
            await self.Stop()
        except Exception as e:
            errors.append(f"motors: {e}")
        printer = self.printer
        if printer is not None:
            try:
                printer.stop()
            except Exception as e:
                errors.append(f"printer: {e}")
        if errors:
            print("[MF] stop done with errors: " + "; ".join(errors))
        else:
            print("[MF] stop: system halted")

    @property
    def schedule_running(self) -> bool:
        t = getattr(self, "_run_task", None)
        return t is not None and not t.done()

    async def wait_run(self):
        """Await the background schedule task (if any)."""
        t = getattr(self, "_run_task", None)
        if t is None:
            return None
        return await t

    async def run(
        self,
        schedule,
        *,
        printer=None,
        response_devices=None,
        coordinates_file="tube_coordinates.json",
        start_idx=0,
        tick_sleep=0.01,
        background: bool = True,
        **runner_attrs,
    ):
        """
        Start a CSV/DataFrame schedule via ScheduleRunner.

        By default (background=True) starts as an asyncio task and returns
        immediately so the Jupyter cell finishes; control with
        MF.pause() / MF.resume() / await MF.stop() from other cells.
        Use background=False to block until the schedule finishes.
        printer=None -> pumps only; printer=... -> also move to tubes (needs index).
        response_devices — optional ResponseDevice or list (e.g. OceanSpectrometer).
        """
        if printer is not None or response_devices is not None:
            self.attach(printer=printer, response_devices=response_devices)
        use_printer = printer if printer is not None else self.printer

        prev = getattr(self, "_run_task", None)
        if prev is not None and not prev.done():
            print("[MF] previous schedule still running — stopping it first")
            if self.runner is not None:
                try:
                    self.runner.stop(emergency=True)
                except Exception:
                    pass
            prev.cancel()
            try:
                await prev
            except asyncio.CancelledError:
                pass
            except Exception as e:
                print(f"[MF] previous schedule ended with: {e}")

        runner = ScheduleRunner(
            MF=self,
            printer=use_printer,
            pumps=(0, 1, 2, 3, 4, 5, 6, 7),
            tick_sleep=tick_sleep,
            coordinates_file=coordinates_file,
        )
        for k, v in runner_attrs.items():
            if hasattr(runner, k):
                setattr(runner, k, v)
        runner.syringe_budget = getattr(self, "syringe_budget", None) or getattr(
            self, "_syringe_budget", None
        )
        runner.head_role = str(getattr(self, "head_role", None) or getattr(self, "role", None) or "A")
        runner.load(schedule)

        async def _guarded():
            try:
                return await runner.run(start_idx=start_idx)
            except asyncio.CancelledError:
                try:
                    runner.stop(emergency=True)
                except Exception:
                    pass
                print("[MF] schedule cancelled")
                raise
            except Exception as e:
                print(f"[MF] schedule error: {e}")
                # pymodbus already marked the link inactive ("CLOSING CONNECTION").
                # Force-release the Win32 COM handle so the next await mf.connect()
                # is not blocked by PermissionError on the same port.
                try:
                    await self._link.close()
                    print("[MF] Modbus link force-closed after schedule error — reconnect with await mf.connect()")
                except Exception as ce:
                    print(f"[MF] force-close after error failed: {ce}")
                raise

        if not background:
            return await _guarded()

        task = asyncio.create_task(_guarded(), name="MF.schedule")
        self._run_task = task

        def _done(t: asyncio.Task):
            try:
                exc = t.exception()
            except asyncio.CancelledError:
                return
            except Exception:
                return
            if exc is None:
                print("[MF] schedule finished")

        task.add_done_callback(_done)
        print(
            "[MF] schedule started in background "
            "(MF.pause / MF.resume / await MF.stop / await MF.wait_run())"
        )
        return task


    async def SetSpeed(self, pos, speed):
        for is_coil, addr, vals in self.device.PrepareSetSpeed(pos, speed):
            await self.write_registers_u16(addr, vals)

    async def SetSpeedOne(self, pos: int, speed: float):
        await self.SetSpeed(pos, speed)

    async def GetPositionsMF(self) -> list[int]:
        n = int(self.device.pumps_count)
        regs = await self.read_holding_u16(AO_POS_CUR_BASE, n * 2)
        pos = unpack_int32_hi_lo(regs)
        if len(pos) < n:
            raise MFError(
                f"GetPositionsMF: got {len(pos)} positions, expected {n} "
                f"(regs={len(regs)})"
            )
        return pos[:n]

    async def GetPositionMF(self, pos: int) -> int:
        regs = await self.read_holding_u16(AO_POS_CUR_BASE + pos * 2, 2)
        v = unpack_int32_hi_lo(regs)
        return v[0] if v else 0

    async def refresh_syringe_flags_from_hw(self) -> None:
        """Update in-memory MotorWork / ValveMode from controller coils."""
        n = int(self.device.pumps_count)
        try:
            motors = await self.read_coils(COIL_MOTOR_ON_BASE, n)
            for i, on in enumerate(motors):
                s = self.device.syringes[i] if i < len(self.device.syringes) else None
                if s is not None:
                    s.MotorWork = 1 if on else 0
        except Exception as e:
            print(f"[MF] refresh motors warning: {e}")
        try:
            valves = await self.read_coils(COIL_VALVE_STATE_BASE, n)
            for i, opened in enumerate(valves):
                s = self.device.syringes[i] if i < len(self.device.syringes) else None
                if s is not None:
                    s.ValveMode = 1 if opened else 0
        except Exception as e:
            print(f"[MF] refresh valves warning: {e}")

    async def SetSpeedAndVolumeToMove(self, pos, speed, volumes):
        current_positions = await self.GetPositionsMF()
        packets = self.device.PrepareSetSpeedAndVolumeToMove(
            current_positions, pos, speed, volumes
        )
        for is_coil, addr, vals in packets:
            await self.write_registers_u16(addr, vals)

    async def move(self, *groups):
        """
        Set speed + absolute target for any number of pump groups in one call.
        Motors are NOT switched on here: call await MF.Start(...) to actually run.

            await MF.move(("all", 100, 5000))
            await MF.move(([0, 1, 2, 3, 4], 100, 5000), ([5, 6, 7], 50, 2000))
            await MF.move((3, 20, 1500))

        Returns {pump: target µL after rounding to syringe tick}.
        """
        async with self._exclusive_modbus():
            current_positions = await self.GetPositionsMF()
            if len(current_positions) != self.device.pumps_count:
                raise MFError(
                    f"cannot read current positions (got {current_positions!r})"
                )
            packets, targets = self.device.PrepareMove(
                current_positions, groups, single_write=self.move_single_write
            )
            for _, addr, vals in packets:
                rr = await self.write_registers_u16(addr, vals)
                if rr is not None and getattr(rr, "isError", lambda: False)():
                    raise MFError(
                        f"move: controller rejected write at {addr} x{len(vals)}: {rr}"
                    )
            return targets

    async def SetVolumeToMove(self, pos, volumes):
        current_positions = await self.GetPositionsMF()
        packets = self.device.PrepareSetVolumeToMove(current_positions, pos, volumes)
        for is_coil, addr, vals in packets:
            await self.write_registers_u16(addr, vals)

    async def Calibrate(self, pos="all active"):
        async with self._exclusive_modbus():
            pos_list, speeds, packets = self.device.PrepareCalibrate(pos)
            await self.SetSpeed(pos_list, speeds)
            for is_coil, addr, vals in packets:
                if is_coil:
                    await self.write_coils(addr, vals)
                else:
                    await self.write_registers_u16(addr, vals)

    async def CalibrateOne(self, pos: int):
        speed, packets = self.device.PrepareCalibrateOne(pos)
        await self.SetSpeedOne(pos, speed)
        for is_coil, addr, vals in packets:
            if is_coil:
                await self.write_coils(addr, vals)
            else:
                await self.write_registers_u16(addr, vals)

    async def status(self) -> str:
        """Compact live status (pumps + schedule/printer one-liners)."""
        self.bind_aio_loop()
        _quiet_pymodbus()
        if not self.connected:
            return "[MF] not connected — await mf.connect() then reopen status window"
        # Positions every poll; coils every 5th — dual-head status was doing
        # 6 Modbus ops/cycle and starving move/Start on the same COM.
        n = int(self.device.pumps_count)
        tick = int(getattr(self, "_status_poll_i", 0)) + 1
        self._status_poll_i = tick
        refresh_coils = (tick % 5) == 1
        async with self._ensure_modbus_lock():
            regs = await self._link.read_holding_registers(
                AO_POS_CUR_BASE, n * 2, device_id=1
            )
            if regs is None or (
                callable(getattr(regs, "isError", None)) and regs.isError()
            ):
                raise MFError(f"Modbus read_holding failed @ {AO_POS_CUR_BASE}: {regs!r}")
            positions = unpack_int32_hi_lo(
                [int(x) & 0xFFFF for x in (regs.registers or [])]
            )[:n]
            if len(positions) < n:
                raise MFError(
                    f"GetPositionsMF: got {len(positions)} positions, expected {n}"
                )
            if refresh_coils:
                try:
                    motors = await self._link.read_coils(
                        COIL_MOTOR_ON_BASE, n, device_id=1
                    )
                    bits = getattr(motors, "bits", None) if motors is not None else None
                    if bits is not None:
                        for i, on in enumerate(bits[:n]):
                            s = (
                                self.device.syringes[i]
                                if i < len(self.device.syringes)
                                else None
                            )
                            if s is not None:
                                s.MotorWork = 1 if on else 0
                except Exception as e:
                    print(f"[MF] refresh motors warning: {e}")
                try:
                    valves = await self._link.read_coils(
                        COIL_VALVE_STATE_BASE, n, device_id=1
                    )
                    bits = getattr(valves, "bits", None) if valves is not None else None
                    if bits is not None:
                        for i, opened in enumerate(bits[:n]):
                            s = (
                                self.device.syringes[i]
                                if i < len(self.device.syringes)
                                else None
                            )
                            if s is not None:
                                s.ValveMode = 1 if opened else 0
                except Exception as e:
                    print(f"[MF] refresh valves warning: {e}")
        text = self.device.format_status(positions)
        # raw ticks help debug "all zeros" vs real empty syringes
        ticks = ", ".join(str(int(p)) for p in positions)
        extra = []
        extra.append(f"port={self.com}  connected={self.connected}")
        extra.append(f"ticks=[{ticks}]")
        runner = self.runner
        if runner is not None:
            paused = (not runner._pause_evt.is_set()) if hasattr(runner, "_pause_evt") else False
            stopped = runner._stop_evt.is_set() if hasattr(runner, "_stop_evt") else False
            running = self.schedule_running
            if stopped and not running:
                rstate = "stop"
            elif paused and running:
                rstate = "pause"
            elif running:
                rstate = f"run row={getattr(runner, 'idx', 0) + 1}/{getattr(runner, 'sch_len', 0)}"
            elif getattr(runner, "sch", None) is not None:
                rstate = f"loaded row={getattr(runner, 'idx', 0)}/{getattr(runner, 'sch_len', 0)}"
            else:
                rstate = "idle"
            extra.append(f"schedule={rstate}")
        else:
            extra.append("schedule=—")
        printer = self.printer
        if printer is not None and getattr(printer, "is_connected", lambda: False)():
            extra.append(f"printer={getattr(printer, 'port_name', '?')}")
        else:
            extra.append("printer=—")
        return text + "\n" + " | ".join(extra)

    async def StatusThread(self) -> str:
        """Alias for status() (old notebook name)."""
        return await self.status()

    def open_status_window(
        self,
        *,
        interval: float = 2.0,
        title: str = "MF status",
        force: bool = False,
        ocean=None,
        spectrum_interval: float = 5.0,
        lab=None,
    ):
        """Open status window: Pause / Resume / Start motors / Stop system."""
        self.bind_aio_loop()
        _quiet_pymodbus()
        from status_window import open_status_window
        return open_status_window(
            self,
            interval=interval,
            title=title,
            force=force,
            ocean=ocean,
            spectrum_interval=spectrum_interval,
            lab=lab,
        )

    def pause_status_poll(self, paused: bool = True, *, hard: bool = True) -> None:
        """
        Freeze status-window Modbus/Tk refresh.

        Required around Ocean USB (calibrate / acquire / tuner): on this PC
        Tk status + seabreeze in parallel hard-kills the Jupyter kernel.

        soft (hard=False): only set pause_poll so no *new* polls start.
        hard (default): also drop stuck in-flight status (busy/fut).

        Resume does NOT call ``root.after`` from the asyncio thread (Tk is not
        thread-safe). The Tk refresh loop notices ``kick`` / ``pause_poll``.
        """
        holder = getattr(self, "_status_window_holder", None)
        if not isinstance(holder, dict):
            return
        holder["pause_poll"] = bool(paused)
        if hard or not paused:
            # Invalidate in-flight callbacks so a cancelled status() cannot
            # clear busy for a newer poll (generation guard in status_window).
            holder["poll_gen"] = int(holder.get("poll_gen") or 0) + 1
            fut = holder.get("fut")
            holder["fut"] = None
            holder["busy"] = False
            holder["busy_since"] = 0.0
            if fut is not None and not fut.done():
                try:
                    fut.cancel()
                except Exception:
                    pass
        if paused:
            print("[MF] status window poll PAUSED (Ocean/schedule safe)")
        else:
            # Sticky campaign pause still blocks Modbus even if schedule resumes.
            if holder.get("campaign_pause"):
                print("[MF] status schedule-pause cleared; campaign_pause still ON")
            else:
                holder["kick"] = True
                print("[MF] status window poll RESUMED")

    def set_status_campaign_pause(self, paused: bool = True) -> None:
        """
        Sticky pause for the whole ClosedLoopCampaign.

        ScheduleRunner may clear ``pause_poll`` between points; this flag keeps
        Modbus status dead until the campaign ends (prevents A+B status overlapping
        Ocean USB → Jupyter kernel death on this PC).
        """
        holder = getattr(self, "_status_window_holder", None)
        if not isinstance(holder, dict):
            return
        holder["campaign_pause"] = bool(paused)
        if paused:
            self.pause_status_poll(True, hard=True)
            print("[MF] status CAMPAIGN pause ON (sticky until camp ends)")
        else:
            holder["campaign_pause"] = False
            if not holder.get("pause_poll"):
                holder["kick"] = True
            print("[MF] status CAMPAIGN pause OFF")

    def status_poll_blocked(self) -> bool:
        holder = getattr(self, "_status_window_holder", None)
        if not isinstance(holder, dict):
            return False
        return bool(holder.get("pause_poll") or holder.get("campaign_pause"))

    def close_status_window(self, *, wait: float = 2.5) -> bool:
        """
        Close Tk status window if open.

        Thread-safe: ``root.destroy`` is scheduled on the Tk thread via
        ``root.after`` (calling destroy from Jupyter/asyncio thread hard-kills
        the kernel on this Windows PC).

        Returns True if a window was open / join was attempted.
        """
        holder = getattr(self, "_status_window_holder", None)
        th = getattr(self, "_status_window_thread", None)
        was = bool(th is not None and th.is_alive()) or isinstance(holder, dict)
        if not isinstance(holder, dict):
            return False
        holder["stop"] = True
        holder["pause_poll"] = True
        # cancel in-flight Modbus status
        holder["poll_gen"] = int(holder.get("poll_gen") or 0) + 1
        fut = holder.get("fut")
        holder["fut"] = None
        holder["busy"] = False
        if fut is not None and not fut.done():
            try:
                fut.cancel()
            except Exception:
                pass
        root = holder.get("root")
        close = holder.get("close")

        def _do_close():
            if callable(close):
                try:
                    close()
                    return
                except Exception:
                    pass
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass

        if root is not None:
            try:
                root.after(0, _do_close)
            except Exception:
                _do_close()
        else:
            _do_close()
        if th is not None and th.is_alive():
            th.join(timeout=max(0.2, float(wait)))
        # drop refs so a later open_status_window starts clean
        if th is None or not th.is_alive():
            self._status_window_thread = None
            if getattr(self, "_status_window_holder", None) is holder:
                self._status_window_holder = None
        print("[MF] status window closed" + (" (join timeout)" if th is not None and th.is_alive() else ""))
        return was

    def status_window_open(self) -> bool:
        th = getattr(self, "_status_window_thread", None)
        return bool(th is not None and th.is_alive())

    def pause_for_ocean_sync(self, *, settle_s: float = 0.35) -> None:
        """Sync helper for Ocean Tk/USB paths (soft → settle → hard)."""
        self.pause_status_poll(True, hard=False)
        time.sleep(max(0.05, float(settle_s)))
        self.pause_status_poll(True, hard=True)

    def resume_after_ocean_sync(self) -> None:
        self.pause_status_poll(False)

    def _status_poll_is_paused(self) -> bool:
        return self.status_poll_blocked()

    @asynccontextmanager
    async def ocean_usb_section(self):
        """
        Async context: pause status polls for Ocean USB critical section.

            async with mf.ocean_usb_section():
                ...

        Nested-safe: if schedule/campaign already paused, do not resume early.
        """
        already = self._status_poll_is_paused()
        if not already:
            self.pause_status_poll(True, hard=False)
            await self._wait_status_poll_idle(8.0)
            self.pause_status_poll(True, hard=True)
            # Let cancelled Modbus I/O unwind before seabreeze touches USB.
            await asyncio.sleep(0.5)
        try:
            yield
        finally:
            if not already:
                self.pause_status_poll(False)

    async def _wait_status_poll_idle(self, timeout: float = 8.0) -> None:
        """Wait until status window finishes an in-flight Modbus read."""
        holder = getattr(self, "_status_window_holder", None)
        if not isinstance(holder, dict):
            return
        t0 = time.time()
        while (time.time() - t0) < timeout:
            fut = holder.get("fut")
            fut_alive = fut is not None and not fut.done()
            if not (
                holder.get("busy") or holder.get("draining") or fut_alive
            ):
                return
            await asyncio.sleep(0.05)


PumpClient = MF


# =============================================================================
# MFHeads — two (or more) MF control heads on separate COM ports
# =============================================================================

class MFHeads:
    """
    Manage multiple MF heads. Each head = its own ``MF`` + COM (Modbus slave id
    stays 1 on every link). Distinguish heads by COM / USB ``serial_number``.

    Sequential enroll (recommended first time)::

        heads = MFHeads("sample_config.yml")
        await heads.enroll("A")   # only head A plugged
        await heads.enroll("B")   # plug B; A is auto-excluded
        heads.save("mf_heads.json")

    Later sessions::

        await heads.connect_saved("mf_heads.json")
        mf_a, mf_b = heads["A"], heads["B"]
    """

    def __init__(
        self,
        config: Union[str, dict, os.PathLike] = "sample_config.yml",
        *,
        configs: dict[str, Union[str, dict, os.PathLike]] | None = None,
        baudrate: int = 115200,
        names: dict[str, Union[dict[int, str], list[str], None]] | None = None,
    ):
        self._default_config = config
        self._configs = {str(k): v for k, v in (configs or {}).items()}
        self._baudrate = int(baudrate)
        self._names = {str(k): v for k, v in (names or {}).items()}
        self._heads: dict[str, MF] = {}
        self._roles: dict[str, dict] = {}  # role -> saved identity

    def __contains__(self, role: object) -> bool:
        return str(role) in self._heads

    def __getitem__(self, role: str) -> MF:
        key = str(role)
        if key not in self._heads:
            raise KeyError(f"unknown head role {key!r}; known={list(self._heads)}")
        return self._heads[key]

    def get(self, role: str, default=None):
        return self._heads.get(str(role), default)

    @property
    def roles(self) -> list[str]:
        return list(self._heads.keys())

    def connected_coms(self) -> list[str]:
        out: list[str] = []
        for mf in self._heads.values():
            if mf.connected and mf.com not in (None, "", "none"):
                out.append(str(mf.com))
        return out

    def _config_for(self, role: str):
        return self._configs.get(str(role), self._default_config)

    def _ensure_mf(self, role: str) -> MF:
        key = str(role)
        mf = self._heads.get(key)
        if mf is None:
            mf = MF(
                self._config_for(key),
                names=self._names.get(key),
                baudrate=self._baudrate,
            )
            self._heads[key] = mf
        return mf

    def _exclude_others(self, role: str, extra=None) -> list[str]:
        ex: set[str] = set()
        if extra:
            if isinstance(extra, str):
                ex.add(extra)
            else:
                ex.update(str(x) for x in extra)
        for other_role, mf in self._heads.items():
            if other_role == str(role):
                continue
            if mf.connected and mf.com not in (None, "", "none"):
                ex.add(str(mf.com))
            saved = self._roles.get(other_role) or {}
            com = saved.get("com")
            if com:
                ex.add(str(com))
        return sorted(ex)

    def snapshot(self) -> dict:
        """Serializable mapping role → identity (for mf_heads.json)."""
        heads = {}
        for role, mf in self._heads.items():
            prev = dict(self._roles.get(role) or {})
            ident = dict(prev)
            if mf.connected:
                live = mf.identity()
                # Keep previously learned USB serial if OS meta is temporarily empty
                # (common right after reconnect / in tests without list_ports patch).
                if not live.get("serial_number") and prev.get("serial_number"):
                    if not prev.get("com") or prev.get("com") == live.get("com"):
                        live["serial_number"] = prev.get("serial_number")
                        for k in ("vid", "pid", "hwid", "description"):
                            if live.get(k) is None and prev.get(k) is not None:
                                live[k] = prev.get(k)
                ident.update(live)
            ident["role"] = role
            heads[role] = ident
        return {"version": 1, "heads": heads}

    def save(self, path: str | os.PathLike = "mf_heads.json") -> Path:
        path = Path(path)
        data = self.snapshot()
        new_heads = data.get("heads") or {}
        # Refuse accidental wipe: empty snapshot must not overwrite a good registry.
        if not new_heads and path.is_file():
            try:
                prev = json.loads(path.read_text(encoding="utf-8"))
                prev_heads = prev.get("heads") or {}
            except Exception:
                prev_heads = {}
            if prev_heads:
                raise MFConfigError(
                    f"refuse save {path}: in-memory roles empty, but file already has "
                    f"{list(prev_heads)}. Enroll/connect first, or delete the file on purpose."
                )
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[MFHeads] saved {path} roles={list(data['heads'])}")
        return path

    def load(self, path: str | os.PathLike = "mf_heads.json") -> dict:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        heads = data.get("heads") or {}
        if not isinstance(heads, dict):
            raise MFConfigError(f"bad heads mapping in {path}")
        self._roles = {str(k): dict(v or {}) for k, v in heads.items()}
        for role in self._roles:
            self._ensure_mf(role)
        print(f"[MFHeads] loaded {path} roles={list(self._roles)}")
        return data

    async def enroll(
        self,
        role: str,
        *,
        port: str | None = None,
        serial_number: str | None = None,
        exclude=None,
        printer=None,
        search: bool = True,
        set_valves_work: bool = True,
    ) -> MF:
        """
        Connect one head and remember its identity under ``role``.

        Typical first-time flow: plug only this head (or pass ``port`` /
        ``serial_number``), call ``enroll``, then plug the next head.
        Already-connected sibling COMs are always excluded.
        """
        role = str(role)
        mf = self._ensure_mf(role)
        ex = self._exclude_others(role, exclude)
        if serial_number:
            com = await mf.connect_by_serial(
                serial_number,
                exclude=ex,
                printer=printer,
                set_valves_work=set_valves_work,
            )
        else:
            # Explicit COM → pin it; otherwise probe remaining ports.
            use_search = bool(search) if port is None else False
            com = await mf.connect(
                port,
                exclude=ex,
                printer=printer,
                search=use_search,
                set_valves_work=set_valves_work,
            )
        ident = mf.identity()
        ident["role"] = role
        self._roles[role] = ident
        print(
            f"[MFHeads] enrolled role={role!r} com={com} "
            f"serial_number={ident.get('serial_number')!r}"
        )
        return mf

    async def connect_saved(
        self,
        path: str | os.PathLike = "mf_heads.json",
        *,
        printer=None,
        set_valves_work: bool = True,
        prefer_serial: bool = True,
    ) -> dict[str, MF]:
        """
        Reconnect all roles from a saved mapping.

        Prefers USB ``serial_number`` (stable across COM renumbering); falls
        back to saved COM with search disabled.
        """
        self.load(path)
        # Freeze status once for A+B: soft → wait idle → hard (Ocean order).
        # Per-head connect(..., pause_status=False) so we don't resume mid-way.
        primary = next(iter(self._heads.values()), None)
        if primary is None:
            # Ensure MF objects exist so they share status holder after load.
            for role in sorted(self._roles.keys()):
                self._ensure_mf(role)
            primary = next(iter(self._heads.values()), None)
        if primary is not None:
            await primary._pause_status_for_modbus()
        else:
            self.pause_status_poll(True, hard=False)
            self.pause_status_poll(True, hard=True)
        try:
            # Connect in stable role order; each call excludes already-up siblings.
            roles = sorted(self._roles.keys())
            for idx, role in enumerate(roles):
                if idx > 0:
                    # USB hub: give the next STM32 CDC head time after sibling open.
                    await asyncio.sleep(0.4)
                saved = self._roles[role]
                sn = str(saved.get("serial_number") or "").strip()
                com = saved.get("com")
                ex = self._exclude_others(role)
                mf = self._ensure_mf(role)
                if prefer_serial and sn:
                    try:
                        await mf.connect_by_serial(
                            sn,
                            exclude=ex,
                            printer=printer,
                            set_valves_work=set_valves_work,
                            pause_status=False,
                        )
                    except MFConnectionError as e:
                        if not com:
                            raise
                        print(
                            f"[MFHeads] role={role!r}: serial reconnect failed ({e}); "
                            f"retry saved COM {com} after settle"
                        )
                        try:
                            await mf._link.close()
                        except Exception:
                            pass
                        await asyncio.sleep(0.5)
                        await mf.connect(
                            str(com),
                            exclude=ex,
                            printer=printer,
                            search=False,
                            set_valves_work=set_valves_work,
                            pause_status=False,
                        )
                elif com:
                    await mf.connect(
                        str(com),
                        exclude=ex,
                        printer=printer,
                        search=False,
                        set_valves_work=set_valves_work,
                        pause_status=False,
                    )
                else:
                    raise MFConnectionError(
                        f"role {role!r} has neither serial_number nor com in {path}"
                    )
                ident = mf.identity()
                ident["role"] = role
                self._roles[role] = ident
                print(
                    f"[MFHeads] connected role={role!r} com={mf.com} "
                    f"serial_number={ident.get('serial_number')!r}"
                )
            return dict(self._heads)
        finally:
            self.pause_status_poll(False)

    async def disconnect_all(self) -> None:
        for role, mf in list(self._heads.items()):
            if mf.connected:
                await mf.disconnect()
                print(f"[MFHeads] disconnected role={role!r}")

    def status(self) -> dict[str, dict]:
        out = {}
        for role, mf in self._heads.items():
            info = mf.identity()
            info["role"] = role
            out[role] = info
        return out

    def open_status_window(
        self,
        *,
        interval: float = 0.75,
        title: str | None = None,
        force: bool = False,
        ocean=None,
        spectrum_interval: float = 2.0,
        lab=None,
    ):
        """
        ONE Tk window polling all enrolled heads (A+B together).

        Prefer this over opening a window per head (dual Tk kills Jupyter here).
        Optional ``ocean=`` adds a live spectrum panel (update every
        ``spectrum_interval`` s; skipped during official acquire).
        Pass ``lab=`` to block Snap while a campaign point holds USB.
        """
        for mf in self._heads.values():
            bind = getattr(mf, "bind_aio_loop", None)
            if callable(bind):
                bind()
        _quiet_pymodbus()
        from status_window import open_status_window

        return open_status_window(
            heads=self,
            interval=interval,
            title=title,
            force=force,
            ocean=ocean,
            spectrum_interval=spectrum_interval,
            lab=lab,
        )

    def close_status_window(self, *, wait: float = 2.5) -> bool:
        """Close shared A+B status window (thread-safe). Returns if it was open."""
        holder = getattr(self, "_status_window_holder", None)
        if not isinstance(holder, dict):
            was = False
            for mf in self._heads.values():
                close = getattr(mf, "close_status_window", None)
                if callable(close):
                    was = bool(close(wait=wait)) or was
            return was
        # Prefer primary head helper (shared holder) so join/after path is used once.
        for mf in self._heads.values():
            close = getattr(mf, "close_status_window", None)
            if callable(close) and getattr(mf, "_status_window_holder", None) is holder:
                was = bool(close(wait=wait))
                self._status_window_thread = None
                self._status_window_holder = None
                return was
        return False

    def status_window_open(self) -> bool:
        th = getattr(self, "_status_window_thread", None)
        if th is not None and th.is_alive():
            return True
        return any(
            bool(getattr(mf, "status_window_open", lambda: False)())
            for mf in self._heads.values()
        )

    def pause_status_poll(self, paused: bool = True, *, hard: bool = True) -> None:
        """Pause shared A+B status poll (same holder as each head)."""
        for mf in self._heads.values():
            pause = getattr(mf, "pause_status_poll", None)
            if callable(pause):
                pause(paused, hard=hard)
                return
        holder = getattr(self, "_status_window_holder", None)
        if isinstance(holder, dict):
            holder["pause_poll"] = bool(paused)

    def set_status_campaign_pause(self, paused: bool = True) -> None:
        for mf in self._heads.values():
            fn = getattr(mf, "set_status_campaign_pause", None)
            if callable(fn):
                fn(paused)
                return
        holder = getattr(self, "_status_window_holder", None)
        if isinstance(holder, dict):
            holder["campaign_pause"] = bool(paused)

    async def Start(self, roles=None):
        """Start motors on all (or selected) heads. Needed after move() on B."""
        keys = list(roles) if roles is not None else list(self._heads.keys())
        await asyncio.gather(*(self[r].Start() for r in keys))

    async def stop(self, roles=None):
        keys = list(roles) if roles is not None else list(self._heads.keys())
        await asyncio.gather(*(self[r].stop() for r in keys))

    def pause(self) -> None:
        for mf in self._heads.values():
            mf.pause()

    def resume(self) -> None:
        for mf in self._heads.values():
            mf.resume()

    async def run_multihead_schedule(
        self,
        sch,
        *,
        printer=None,
        fill_speed: float = 100.0,
        primary: str = "A",
        n_channels: int = 8,
        tick_sleep: float = 0.01,
        coordinates_file: str = "tube_coordinates.json",
        syringe_budget=None,
    ):
        """
        Run a multi-head schedule (columns A0..A7, B0..B7, time, index, uvvis*).

        One printer / one Ocean (on primary head). Nonzero pumps on several
        heads in the same row → ``asyncio.gather`` dose (parallel Start).
        """
        import pandas as pd

        # ScheduleRunner is defined later in this module; resolve at call time.
        runner_cls = globals().get("ScheduleRunner")
        if runner_cls is None:
            raise RuntimeError("ScheduleRunner not loaded yet")
        if syringe_budget is not None:
            self._syringe_budget = syringe_budget
            self.syringe_budget = syringe_budget

        if not isinstance(sch, pd.DataFrame):
            # allow path / normalize via primary MF.run loader
            primary_mf = self[str(primary)] if str(primary) in self._heads else next(
                iter(self._heads.values())
            )
            tmp = runner_cls(
                MF=primary_mf,
                printer=None,
                pumps=list(range(int(n_channels))),
                tick_sleep=tick_sleep,
                coordinates_file=coordinates_file,
            )
            tmp.load(sch)
            df = tmp.sch
        else:
            df = sch.copy()

        roles = list(self._heads.keys())
        if str(primary) in self._heads:
            primary_role = str(primary)
        else:
            primary_role = roles[0]
        primary_mf = self._heads[primary_role]
        use_printer = printer if printer is not None else getattr(primary_mf, "printer", None)

        # Per-head runners (printer only on primary for tube moves)
        runners: dict[str, Any] = {}
        for role, mf in self._heads.items():
            r = runner_cls(
                MF=mf,
                printer=use_printer if role == primary_role else None,
                pumps=list(range(int(n_channels))),
                tick_sleep=tick_sleep,
                coordinates_file=coordinates_file,
            )
            r.fill_speed = float(fill_speed)
            r.head_role = str(role)
            r.syringe_budget = getattr(self, "_syringe_budget", None) or getattr(
                self, "syringe_budget", None
            )
            r._stop_evt.clear()
            r._pause_evt.set()
            runners[role] = r
            mf.attach(runner=r)

        # If Ocean uses USB subprocess isolation, keep status LIVE so pumps
        # stay visible during wash/synth. Otherwise pause whole schedule.
        ocean_iso = any(
            bool(getattr(d, "usb_isolation", False))
            for d in (getattr(primary_mf, "response_devices", None) or [])
        )
        paused_once = False
        if not ocean_iso:
            for mf in self._heads.values():
                pause_status = getattr(mf, "pause_status_poll", None)
                wait_idle = getattr(mf, "_wait_status_poll_idle", None)
                if callable(pause_status) and not paused_once:
                    pause_status(True, hard=False)
                    if callable(wait_idle):
                        await wait_idle(8.0)
                    pause_status(True, hard=True)
                    paused_once = True
            await asyncio.sleep(0.5)
        else:
            print(
                "[MFHeads] status window stays LIVE "
                "(Ocean usb_isolation — pumps monitorable)"
            )

        notify = getattr(primary_mf, "notify_response_devices", None)

        try:
            if use_printer is not None:
                use_printer.setup_mm_absolute()
                await asyncio.sleep(0.2)

            for role, r in runners.items():
                await r._set_valves_work(r.pumps)

            if callable(notify):
                await notify("schedule_start", start_idx=0, sch_len=len(df))
                await notify("calibrate_dark", start_idx=0)

            for k in range(len(df)):
                row = df.iloc[k]
                t = float(row["time"]) if "time" in df.columns else 0.0

                # speeds per enrolled head
                by_head: dict[str, dict[int, float]] = {}
                for role in roles:
                    sm = {
                        ch: float(row[f"{role}{ch}"]) if f"{role}{ch}" in df.columns else 0.0
                        for ch in range(int(n_channels))
                    }
                    if any(abs(v) > 1e-12 for v in sm.values()) or t > 0:
                        # include idle wait only on primary if all zero — handled below
                        if any(abs(v) > 1e-12 for v in sm.values()):
                            by_head[role] = sm

                big_index = None
                if "index" in df.columns and pd.notna(row.get("index")):
                    try:
                        big_index = int(row["index"])
                    except (ValueError, TypeError):
                        big_index = None

                if callable(notify):
                    await notify(
                        "row_start",
                        row_idx=k,
                        row=row,
                        t_seconds=t,
                        tube_index=big_index,
                        flows=by_head,
                    )

                # Printer once (primary runner helpers)
                if big_index is not None and use_printer is not None:
                    pr = runners[primary_role]
                    if big_index not in pr.tube_coordinates:
                        raise RuntimeError(
                            f"Tube index {big_index} missing in {coordinates_file}"
                        )
                    coords = pr.tube_coordinates[big_index]
                    x, y, z = pr._tube_xyz(coords)
                    use_printer.move_xy_mm(x, y, wait=False)
                    await pr._wait_printer_or_stop()
                    if abs(float(z)) > 1e-9:
                        use_printer.move_z_mm(z, wait=False)
                        await pr._wait_printer_or_stop()
                    await pr._sleep_check(pr.PRE_PUMP_DELAY)

                # Parallel dose on heads that have nonzero flows;
                # pure dwell (all zero, time>0) → wait on primary only.
                if by_head:
                    await asyncio.gather(
                        *[
                            runners[role].dose_speeds(sm, t, row_idx=k)
                            for role, sm in by_head.items()
                        ]
                    )
                elif t > 0:
                    await runners[primary_role].dose_speeds(
                        {ch: 0.0 for ch in range(int(n_channels))},
                        t,
                        row_idx=k,
                    )

                # UV-Vis blank → Ocean only (never Pilatus flat on solvent blank).
                if "uvvis_bg" in df.columns and _schedule_truthy(row.get("uvvis_bg")):
                    fpath = None
                    if "uvvis_file" in df.columns:
                        fpath = runner_cls._clean_uvvis_file(row.get("uvvis_file"))
                    await asyncio.sleep(0.2)
                    bg_ctx = {
                        "row_idx": k,
                        "path": fpath,
                        "uvvis_file": fpath,
                        "filename": fpath,
                        "sample_file": fpath,
                        "tube_index": big_index,
                        "device_kinds": ("ocean",),
                    }
                    if callable(notify):
                        if ocean_iso:
                            await notify("calibrate_background", **bg_ctx)
                        else:
                            section = getattr(primary_mf, "ocean_usb_section", None)
                            if callable(section):
                                async with section():
                                    await notify("calibrate_background", **bg_ctx)
                            else:
                                await notify("calibrate_background", **bg_ctx)
                    else:
                        cal = getattr(primary_mf, "signal_calibrate", None)
                        if callable(cal):
                            await cal("background", **bg_ctx)

                # SAXS per-point background → Pilatus only.
                if "saxs_bg" in df.columns and _schedule_truthy(row.get("saxs_bg")):
                    fpath = None
                    if "saxs_file" in df.columns:
                        fpath = runner_cls._clean_uvvis_file(row.get("saxs_file"))
                    await asyncio.sleep(0.2)
                    saxs_bg_ctx = {
                        "row_idx": k,
                        "path": fpath,
                        "saxs_file": fpath,
                        "filename": fpath,
                        "sample_file": fpath,
                        "tube_index": big_index,
                        "device_kinds": ("pilatus",),
                    }
                    if callable(notify):
                        await notify("calibrate_background", **saxs_bg_ctx)
                    else:
                        cal = getattr(primary_mf, "signal_calibrate", None)
                        if callable(cal):
                            await cal("background", **saxs_bg_ctx)

                if "uvvis" in df.columns and _schedule_truthy(row.get("uvvis")):
                    fpath = None
                    if "uvvis_file" in df.columns:
                        fpath = runner_cls._clean_uvvis_file(row.get("uvvis_file"))
                    await asyncio.sleep(0.2)
                    acq_ctx = {
                        "row_idx": k,
                        "path": fpath,
                        "uvvis_file": fpath,
                        "filename": fpath,
                        "sample_file": fpath,
                        "tube_index": big_index,
                        "device_kinds": ("ocean",),
                    }
                    if callable(notify):
                        if ocean_iso:
                            await notify("acquire", **acq_ctx)
                        else:
                            section = getattr(primary_mf, "ocean_usb_section", None)
                            if callable(section):
                                async with section():
                                    await notify("acquire", **acq_ctx)
                            else:
                                await notify("acquire", **acq_ctx)
                    else:
                        acq = getattr(primary_mf, "signal_acquire", None)
                        if callable(acq):
                            await acq(**acq_ctx)

                # SAXS / Pilatus acquire (optional column; UV notebooks omit it).
                if "saxs" in df.columns and _schedule_truthy(row.get("saxs")):
                    fpath = None
                    if "saxs_file" in df.columns:
                        fpath = runner_cls._clean_uvvis_file(row.get("saxs_file"))
                    await asyncio.sleep(0.2)
                    saxs_ctx = {
                        "row_idx": k,
                        "path": fpath,
                        "saxs_file": fpath,
                        "filename": fpath,
                        "sample_file": fpath,
                        "tube_index": big_index,
                        "device_kinds": ("pilatus",),
                    }
                    if callable(notify):
                        await notify("acquire", **saxs_ctx)
                    else:
                        acq = getattr(primary_mf, "signal_acquire", None)
                        if callable(acq):
                            await acq(**saxs_ctx)

                if callable(notify):
                    await notify("row_end", row_idx=k, tube_index=big_index)

            if callable(notify):
                await notify("schedule_end", start_idx=0, sch_len=len(df))
        finally:
            if paused_once:
                for mf in self._heads.values():
                    pause_status = getattr(mf, "pause_status_poll", None)
                    if callable(pause_status):
                        pause_status(False)
                        break


# =============================================================================
# Printer3DClient + profiles (small / big / extend later)
# =============================================================================

class PrinterConnectionError(MFError):
    pass


class Printer3DClient:
    """
    Ender / Marlin helper: connect, home, jog, G92 origin, moves.

        printer = Printer3DClient()                 # generic
        printer = SmallPrinter()                   # small rack defaults
        printer = BigPrinter()                     # big tubes defaults
        printer = create_printer("small")          # by name (add more later)

        printer.connect(mf=MF)
        printer.calibrate()
    """

    # port -> live client (notebook re-run reclaim)
    _owners: dict[str, "Printer3DClient"] = {}

    # nested profiles — add new kinds here, then register in PRINTERS below
    class Profile:
        name = "generic"
        calibrate_z = (35.0, 75.0)
        xy_feed = 3000.0
        z_feed = 1200.0

    class SmallProfile(Profile):
        name = "small"
        pitch_x = 30.0
        pitch_y = 30.0
        cols = 10
        rows = 5

    class BigProfile(Profile):
        name = "big"
        # local centers after mark_origin (edit to match your rack)
        tubes = {
            1: (20.0, 95.0),
            2: (70.0, 95.0),
            3: (115.0, 95.0),
        }

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = 115200,
        timeout: float = 0.5,
        boot_wait: float = 5.0,
        *,
        profile: "Printer3DClient.Profile | None" = None,
    ):
        self.port_name = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.boot_wait = float(boot_wait)
        self.ser = None

        self.profile = profile or self.Profile()
        self.kind = getattr(self.profile, "name", "generic")

        # rack geometry (filled from profile)
        self.small_pitch_x = 10.0
        self.small_pitch_y = 10.0
        self.small_cols = 10
        self.small_rows = 5
        self.big_tubes = {
            1: (20.0, 95.0),
            2: (70.0, 95.0),
            3: (115.0, 95.0),
        }
        self._apply_profile(self.profile)

    def _apply_profile(self, profile):
        self.profile = profile
        self.kind = getattr(profile, "name", "generic")
        if hasattr(profile, "pitch_x"):
            self.set_small_rack_geometry(
                pitch_x=profile.pitch_x,
                pitch_y=profile.pitch_y,
                cols=profile.cols,
                rows=profile.rows,
            )
        if hasattr(profile, "tubes"):
            self.set_big_tube_positions(profile.tubes)

    def use_profile(self, profile):
        """Switch geometry profile without reconnecting."""
        self._apply_profile(profile)
        print(f"[PRINTER] profile={self.kind}")
        return self

    # =========================================================
    # connection
    # =========================================================
    def _open_serial(self, com: str):
        return serial.Serial(
            port=com,
            baudrate=self.baudrate,
            timeout=self.timeout,
            write_timeout=5,
            dsrdtr=False,
            rtscts=False,
        )

    def _probe_marlin(self, ser, *, boot_wait: float | None = None) -> tuple[bool, str]:
        """Send M115 and wait for a Marlin text reply; drain it up to the final ok."""
        wait = self.boot_wait if boot_wait is None else float(boot_wait)
        # Opening COM often resets Marlin — give it time, then drain boot chatter.
        time.sleep(wait)
        try:
            ser.reset_input_buffer()
            ser.reset_output_buffer()
        except Exception:
            pass
        drain_end = time.time() + 1.5
        while time.time() < drain_end:
            raw = ser.readline()
            if not raw:
                break

        for _ in range(3):
            try:
                ser.write(b"M115\n")
                ser.flush()
            except Exception as e:
                return False, f"write failed ({e})"
            found = None
            end_t = time.time() + 6.0
            while time.time() < end_t:
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode(errors="ignore").strip()
                if not line:
                    continue
                low = line.lower()
                if "firmware_name" in low or "marlin" in low:
                    found = line
                if low == "ok" or low.startswith("ok "):
                    if found is None:
                        found = line
                    break
            if found is not None:
                # leftover "ok" from M115 would satisfy the next send() early
                try:
                    ser.reset_input_buffer()
                except Exception:
                    pass
                return True, found
            time.sleep(0.4)
        return False, "no Marlin reply to M115 (timeout — retry connect())"

    def _candidate_ports(self, prefer: str | None, exclude: set[str]) -> list[str]:
        available = [p.device for p in serial.tools.list_ports.comports()]
        ordered: list[str] = []
        if prefer and prefer not in exclude:
            ordered.append(prefer)
        for d in available:
            if d in exclude:
                print(f"[PRINTER] {d}: excluded (MF port), skipped")
                continue
            if d not in ordered:
                ordered.append(d)
        return ordered

    @staticmethod
    def _live_port_name(client) -> str | None:
        """Return COM name only for a real open serial (not MagicMock placeholders)."""
        ser = getattr(client, "ser", None)
        if ser is None:
            return None
        if getattr(ser, "is_open", None) is not True:
            return None
        port = getattr(client, "port_name", None)
        if not isinstance(port, str) or not port:
            return None
        return port

    def _take_over(self, other, *, mf=None) -> str:
        """Steal an already-open serial from another client (no board reset)."""
        if other is self:
            return self.port_name
        com = self._live_port_name(other)
        ser = getattr(other, "ser", None)
        if not com or ser is None:
            raise PrinterConnectionError("cannot reclaim: previous client is not connected")
        self.ser = ser
        self.port_name = com
        try:
            other.ser = None
        except Exception:
            pass
        try:
            other.port_name = None
        except Exception:
            pass
        Printer3DClient._owners[com] = self
        if mf is not None and hasattr(mf, "attach"):
            mf.attach(printer=self)
        print(f"[PRINTER] reclaimed {com} from previous Printer3DClient (no reopen)")
        return com

    @staticmethod
    def _is_port_busy_error(exc: BaseException) -> bool:
        text = str(exc).lower()
        if isinstance(exc, PermissionError):
            return True
        return (
            "permission" in text
            or "access is denied" in text
            or "отказано в доступе" in text
            or "busy" in text
        )

    def connect(
        self,
        port: str | None = None,
        *,
        exclude=None,
        mf=None,
        search: bool = True,
    ) -> str:
        """
        One command: find the printer (Marlin) and connect.

        Already connected -> returns current port without reopening
        (reopening resets the board and loses home / G92). Call disconnect() first to switch.
        Safe to call again after failure.

        If the COM is busy because a previous Printer3DClient in this process still
        holds it (typical Jupyter re-run), the handle is reclaimed without reopen.
        """
        if self.is_connected():
            if port is None or port == self.port_name:
                print(f"[PRINTER] already connected on {self.port_name}")
                return self.port_name
            self.disconnect()

        # Prefer MF-attached live printer (same notebook session, new variable / reload)
        if mf is not None:
            attached = getattr(mf, "printer", None)
            if (
                attached is not None
                and attached is not self
                and self._live_port_name(attached)
                and (port is None or port == getattr(attached, "port_name", None))
            ):
                return self._take_over(attached, mf=mf)

        ex: set[str] = set()
        if exclude:
            ex.update([exclude] if isinstance(exclude, str) else [str(x) for x in exclude])
        if mf is not None:
            mf_port = getattr(mf, "com", None)
            if isinstance(mf_port, str) and mf_port and mf_port != "none":
                ex.add(mf_port)

        prefer = port or self.port_name
        if search:
            candidates = self._candidate_ports(prefer, ex)
        else:
            if not prefer:
                raise PrinterConnectionError("port is required when search=False")
            candidates = [prefer]

        if not candidates:
            raise PrinterConnectionError(
                "No COM ports to try. "
                f"Visible: {[p.device for p in serial.tools.list_ports.comports()] or 'none'}. "
                f"Excluded: {sorted(ex) or 'none'}."
            )

        errors: list[str] = []
        # First open after USB-serial often needs a longer Marlin reset wait.
        boot_schedule = [self.boot_wait, max(self.boot_wait, 8.0)]

        for com in candidates:
            owner = Printer3DClient._owners.get(com)
            if owner is not None and owner is not self and self._live_port_name(owner):
                print(f"[PRINTER] {com}: already held — reclaiming")
                return self._take_over(owner, mf=mf)

            last_reply = "no attempt"
            for attempt, boot_wait in enumerate(boot_schedule, start=1):
                print(
                    f"[PRINTER] probing {com} "
                    f"(attempt {attempt}/{len(boot_schedule)}, wait {boot_wait:.0f}s) ..."
                )
                try:
                    ser = self._open_serial(com)
                except Exception as e:
                    if self._is_port_busy_error(e):
                        owner = Printer3DClient._owners.get(com)
                        if owner is not None and owner is not self and self._live_port_name(owner):
                            print(f"[PRINTER] {com}: busy — reclaiming previous client")
                            return self._take_over(owner, mf=mf)
                        Printer3DClient._owners.pop(com, None)
                        hint = (
                            f"{com}: busy/PermissionError — close other apps or "
                            f"reuse MF.printer / call disconnect() on the old object"
                        )
                        print(f"[PRINTER] {hint}")
                        errors.append(hint)
                        break
                    print(f"[PRINTER] {com}: cannot open ({e})")
                    errors.append(f"{com}: cannot open ({e})")
                    break

                try:
                    ok, reply = self._probe_marlin(ser, boot_wait=boot_wait)
                except TimeoutError as e:
                    ok, reply = False, f"timeout ({e})"
                if not ok:
                    try:
                        ser.close()
                    except Exception:
                        pass
                    last_reply = reply
                    print(f"[PRINTER] {com}: {reply}")
                    time.sleep(0.5)
                    continue

                self.ser = ser
                self.port_name = com
                Printer3DClient._owners[com] = self
                if mf is not None and hasattr(mf, "attach"):
                    mf.attach(printer=self)
                print(f"[PRINTER] connected on {com} | {reply[:80]}")
                return com

            errors.append(f"{com}: {last_reply}")

        raise PrinterConnectionError("Printer not found.\n  " + "\n  ".join(errors))

    def disconnect(self):
        com = self.port_name
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        finally:
            self.ser = None
            if com and Printer3DClient._owners.get(com) is self:
                Printer3DClient._owners.pop(com, None)
            print("[PRINTER] disconnected")

    def is_connected(self) -> bool:
        return self.ser is not None and self.ser.is_open is True

    def stop(self):
        """
        Stop planned motion now (Marlin M410 Quickstop).
        Does not lock the board (unlike M112). Safe to home / move again after.
        """
        if not self.is_connected():
            print("[PRINTER] stop: not connected")
            return
        try:
            try:
                self.ser.reset_output_buffer()
            except Exception:
                pass
            self.ser.write(b"M410\n")
            self.ser.flush()
            end_t = time.time() + 1.0
            while time.time() < end_t:
                raw = self.ser.readline()
                if not raw:
                    continue
                line = raw.decode(errors="ignore").strip().lower()
                if line == "ok" or line.startswith("ok "):
                    break
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
            print("[PRINTER] stop (M410)")
        except Exception as e:
            print(f"[PRINTER] stop failed: {e!r}")
            raise

    def pause(self):
        raise NotImplementedError("printer.pause() not supported yet — use printer.stop()")

    def resume(self):
        raise NotImplementedError("printer.resume() not supported yet")

    # =========================================================
    # low-level send
    # =========================================================
    def _clean(self, line: str) -> str:
        if ";" in line:
            line = line.split(";", 1)[0]
        return line.strip()

    def _timeout_for_cmd(self, cmd: str) -> float:
        up = cmd.upper().strip()

        if up.startswith("G28"):
            return 120.0
        if up.startswith("G29"):
            return 180.0
        if up.startswith("M400"):
            # wait until planner empty — long moves need headroom
            return 180.0
        if up.startswith("M114"):
            return 5.0
        if up.startswith("G4"):
            dwell_s = 0.0
            for part in up.split()[1:]:
                if part.startswith("S"):
                    try:
                        dwell_s = float(part[1:])
                    except Exception:
                        pass
                elif part.startswith("P"):
                    try:
                        dwell_s = float(part[1:]) / 1000.0
                    except Exception:
                        pass
            return max(15.0, dwell_s + 15.0)

        return 20.0

    def send(self, cmd: str, verbose: bool = False):
        self._send_lines(cmd, verbose=verbose)

    def _send_lines(self, cmd: str, verbose: bool = False) -> list[str]:
        """Send G-code; return all reply lines up to and including final ok."""
        if not self.is_connected():
            raise RuntimeError("Printer is not connected.")

        clean = self._clean(cmd)
        if not clean:
            return []

        if verbose:
            print(f"TX: {clean}")

        self.ser.write((clean + "\n").encode("utf-8"))
        self.ser.flush()

        timeout = self._timeout_for_cmd(clean)
        end_t = time.time() + timeout
        got_any = False
        lines: list[str] = []

        while time.time() < end_t:
            raw = self.ser.readline()
            if not raw:
                continue

            line = raw.decode(errors="ignore").strip()
            if not line:
                continue

            got_any = True
            lines.append(line)
            if verbose:
                print(f"RX: {line}")

            low = line.lower()

            if low == "ok" or low.startswith("ok "):
                return lines

            if "error" in low:
                raise RuntimeError(f"Printer error: {line}")

            if "busy" in low or low == "wait" or "processing" in low or low.startswith("echo:"):
                continue

        if got_any:
            raise TimeoutError(f"No OK from printer for line: {clean}")
        raise TimeoutError(f"No response from printer for line: {clean}")

    # =========================================================
    # basic setup
    # =========================================================
    def setup_mm_absolute(self):
        self.send("G21")
        self.send("G90")

    def use_relative(self):
        self.send("G91")

    def use_absolute(self):
        self.send("G90")

    def home(self):
        self.setup_mm_absolute()
        self.send("G28")

    def wait_moves(self):
        """
        Block until all planned moves finish (Marlin M400).
        G1's own 'ok' only means the command was queued — use this before dosing.
        """
        self.send("M400")

    def get_xyz(self) -> tuple[float, float, float]:
        """Read current position via M114. Returns (X, Y, Z) in current coordinate system."""
        import re

        lines = self._send_lines("M114")
        blob = " ".join(lines)
        m = re.search(
            r"X:([-+]?\d*\.?\d+)\s+Y:([-+]?\d*\.?\d+)\s+Z:([-+]?\d*\.?\d+)",
            blob,
            flags=re.IGNORECASE,
        )
        if not m:
            raise RuntimeError(f"Cannot parse M114 position from: {blob!r}")
        return float(m.group(1)), float(m.group(2)), float(m.group(3))

    def wait_until(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        *,
        tol: float = 0.8,
        log: bool = True,
    ) -> tuple[float, float, float]:
        """
        Wait for planner (M400), then read M114 and check against targets.
        Raises if still off by more than tol after motion finished.
        """
        self.wait_moves()
        px, py, pz = self.get_xyz()
        if log:
            print(f"[PRINTER] at XYZ({px:.2f}, {py:.2f}, {pz:.2f})")
        bad = []
        if x is not None and abs(px - float(x)) > tol:
            bad.append(f"X {px:.2f}!={float(x):.2f}")
        if y is not None and abs(py - float(y)) > tol:
            bad.append(f"Y {py:.2f}!={float(y):.2f}")
        if z is not None and abs(pz - float(z)) > tol:
            bad.append(f"Z {pz:.2f}!={float(z):.2f}")
        if bad:
            raise RuntimeError(
                "Printer did not reach target after M400: " + ", ".join(bad)
            )
        return px, py, pz

    # =========================================================
    # absolute moves
    # =========================================================
    def move_xy(self, x: float, y: float, xy_feed: float = 3000.0, *, wait: bool = True):
        self.use_absolute()
        self.send(f"G1 X{x:.3f} Y{y:.3f} F{xy_feed:.0f}")
        if wait:
            self.wait_moves()

    def move_z(self, z: float, z_feed: float = 1200.0, *, wait: bool = True):
        self.use_absolute()
        self.send(f"G1 Z{z:.3f} F{z_feed:.0f}")
        if wait:
            self.wait_moves()

    def move_xyz(
        self,
        x: float,
        y: float,
        z: float,
        xy_feed: float = 3000.0,
        z_feed: float = 1200.0,
        *,
        wait: bool = True,
    ):
        self.move_xy(x, y, xy_feed=xy_feed, wait=wait)
        self.move_z(z, z_feed=z_feed, wait=wait)

    def move_safe(self, z: float, z_feed: float = 1200.0):
        """Alias for move_z (legacy name). Prefer move_z / calibrate(z=...)."""
        self.move_z(z, z_feed=z_feed)

    # =========================================================
    # relative jogs for manual calibration
    # =========================================================
    def jog_x(self, dx: float, feed: float = 1500.0):
        self.use_relative()
        self.send(f"G1 X{dx:.3f} F{feed:.0f}")
        self.use_absolute()

    def jog_y(self, dy: float, feed: float = 1500.0):
        self.use_relative()
        self.send(f"G1 Y{dy:.3f} F{feed:.0f}")
        self.use_absolute()

    def jog_z(self, dz: float, feed: float = 600.0):
        self.use_relative()
        self.send(f"G1 Z{dz:.3f} F{feed:.0f}")
        self.use_absolute()

    def jog_xy(self, dx: float, dy: float, feed: float = 1500.0):
        self.use_relative()
        self.send(f"G1 X{dx:.3f} Y{dy:.3f} F{feed:.0f}")
        self.use_absolute()

    # =========================================================
    # local origin / simple calibration
    # =========================================================
    def set_local_origin_here(self, z_value: float = 0.0):
        """
        Set current REAL point as local X0 Y0 Z=z_value.
        Does NOT move the head — only G92.
        """
        self.send(f"G92 X0 Y0 Z{float(z_value):.3f}")
        print(f"[PRINTER] origin here: local X0 Y0 Z{float(z_value):.3f} (no move)")

    def mark_origin(self, z_value: float = 0.0):
        """Alias: current point = local origin. No travel."""
        return self.set_local_origin_here(z_value=z_value)

    def calibrate(
        self,
        z: float | None = None,
        z2: float | None = None,
        *,
        home: bool = True,
        z_feed: float | None = None,
    ):
        """
        Start of calibration: optional home, then lift Z→z, then Z→z2.
        Defaults come from the printer profile (small/big: 35 then 75).
        Pass z2=False to lift only once.
        """
        cz = getattr(self.profile, "calibrate_z", (35.0, 75.0))
        if z is None:
            z = float(cz[0]) if cz else 35.0
        if z2 is None:
            z2 = float(cz[1]) if len(cz) > 1 else 75.0
        if z2 is False:
            z2 = None
        if z_feed is None:
            z_feed = float(getattr(self.profile, "z_feed", 1200.0))

        if home:
            self.home()
        self.move_z(float(z), z_feed=z_feed)
        if z2 is not None:
            self.move_z(float(z2), z_feed=z_feed)
            print(
                f"[PRINTER] calibrate({self.kind}): Z={float(z):.3f} -> Z={float(z2):.3f} "
                f"— jog, then mark_origin()"
            )
        else:
            print(
                f"[PRINTER] calibrate({self.kind}): at Z={float(z):.3f} — jog, then mark_origin()"
            )

    def prepare(
        self,
        safe_z: float | None = None,
        *,
        home: bool = True,
        z_feed: float | None = None,
        z: float | None = None,
        z2: float | None | bool = None,
    ):
        """Deprecated alias for calibrate(...). Prefer printer.calibrate()."""
        z_use = z if z is not None else safe_z
        return self.calibrate(z=z_use, z2=z2, home=home, z_feed=z_feed)

    def goto_local_zero(self, xy_feed: float = 3000.0, z_feed: float = 1200.0):
        """Go to local 0,0,0 (only if you ask — not part of mark_origin)."""
        self.use_absolute()
        self.send(f"G1 X0 Y0 F{xy_feed:.0f}")
        self.send(f"G1 Z0 F{z_feed:.0f}")

    def goto_local_point(
        self,
        x: float,
        y: float,
        z: float,
        xy_feed: float = 3000.0,
        z_feed: float = 1200.0,
    ):
        self.use_absolute()
        self.send(f"G1 X{x:.3f} Y{y:.3f} F{xy_feed:.0f}")
        self.send(f"G1 Z{z:.3f} F{z_feed:.0f}")

    # =========================================================
    # rack geometry
    # =========================================================
    def set_small_rack_geometry(
        self,
        pitch_x: float = 10.0,
        pitch_y: float = 10.0,
        cols: int = 10,
        rows: int = 5,
    ):
        self.small_pitch_x = float(pitch_x)
        self.small_pitch_y = float(pitch_y)
        self.small_cols = int(cols)
        self.small_rows = int(rows)

    def set_big_tube_positions(self, big_tubes: dict):
        self.big_tubes = dict(big_tubes)

    def small_tube_xy(self, tube_index: int):
        """
        Tube numbering:
        1  2  3 ... cols
        next row continues
        """
        idx = int(tube_index) - 1
        if idx < 0:
            raise ValueError("tube_index must start from 1")

        row = idx // self.small_cols
        col = idx % self.small_cols

        if row >= self.small_rows:
            raise ValueError(f"tube_index {tube_index} outside rack size")

        x = col * self.small_pitch_x
        y = row * self.small_pitch_y
        return x, y

    # =========================================================
    # easy movements
    # =========================================================
    def goto_small_tube(
        self,
        tube_index: int,
        safe_z: float = 35.0,
        work_z: float = 35.0,
        xy_feed: float = 3000.0,
        z_feed: float = 1200.0,
    ):
        x, y = self.small_tube_xy(tube_index)
        print(f"[PRINTER] goto small tube {tube_index} -> X={x:.3f}, Y={y:.3f}")
        self.move_safe(safe_z, z_feed=z_feed)
        self.move_xy(x, y, xy_feed=xy_feed)
        self.move_z(work_z, z_feed=z_feed)

    def goto_big_tube(
        self,
        tube_index: int,
        safe_z: float = 35.0,
        work_z: float = 35.0,
        xy_feed: float = 3000.0,
        z_feed: float = 1200.0,
    ):
        if tube_index not in self.big_tubes:
            raise ValueError(f"big tube {tube_index} not found")

        x, y = self.big_tubes[tube_index]
        print(f"[PRINTER] goto big tube {tube_index} -> X={x:.3f}, Y={y:.3f}")
        self.move_safe(safe_z, z_feed=z_feed)
        self.move_xy(x, y, xy_feed=xy_feed)
        self.move_z(work_z, z_feed=z_feed)

    def run_excel_step(
        self,
        x: float,
        y: float,
        safe_z: float = 35.0,
        work_z: float = 35.0,
        xy_feed: float = 3000.0,
        z_feed: float = 1200.0,
        dwell_s: float = 0.0,
    ):
        print(f"[PRINTER STEP] X={x:.3f}, Y={y:.3f}")
        self.move_safe(safe_z, z_feed=z_feed)
        self.move_xy(x, y, xy_feed=xy_feed)
        self.move_z(work_z, z_feed=z_feed)

        if dwell_s > 0:
            self.send(f"G4 S{float(dwell_s):.3f}")

        self.move_safe(safe_z, z_feed=z_feed)

    def park(
        self,
        x: float = 0.0,
        y: float = 0.0,
        safe_z: float = 35.0,
        xy_feed: float = 3000.0,
        z_feed: float = 1200.0,
    ):
        self.move_safe(safe_z, z_feed=z_feed)
        self.move_xy(x, y, xy_feed=xy_feed)
        print(f"[PRINTER] parked at X={x:.3f}, Y={y:.3f}, safe Z={safe_z:.3f}")


class SmallPrinter(Printer3DClient):
    """Small-tube rack printer (grid pitch/cols/rows from SmallProfile)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("profile", Printer3DClient.SmallProfile())
        super().__init__(*args, **kwargs)


class BigPrinter(Printer3DClient):
    """Big-tube printer (named tube XY from BigProfile)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("profile", Printer3DClient.BigProfile())
        super().__init__(*args, **kwargs)


# Register more kinds here later, e.g. PRINTERS["xl"] = XLPrinter
PRINTERS: dict[str, type[Printer3DClient]] = {
    "generic": Printer3DClient,
    "small": SmallPrinter,
    "big": BigPrinter,
}


def create_printer(kind: str = "small", **kwargs) -> Printer3DClient:
    """
    Factory: create_printer("small") / create_printer("big").
    Add new classes to PRINTERS when you get more hardware.
    """
    key = str(kind).strip().lower()
    cls = PRINTERS.get(key)
    if cls is None:
        known = ", ".join(sorted(PRINTERS))
        raise ValueError(f"Unknown printer kind {kind!r}. Known: {known}")
    return cls(**kwargs)


# =============================================================================
# Tube coordinates (copied from tube_coordinates_generator.py)
# =============================================================================

class TubeCoordinatesGenerator:
    """
    Генератор JSON с координатами пробирок для ScheduleRunner.

    Формат значения: [x, y] или [x, y, z]. z=0 (по умолчанию) — в run только XY.
    """

    def __init__(self, filepath: str = "tube_coordinates.json"):
        self.filepath = filepath
        self.coordinates: Dict[int, Tuple[float, ...]] = {}
        self.load()

    def load(self) -> bool:
        """Загрузить существующий файл"""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.coordinates = {}
                for k, v in data.items():
                    x, y = float(v[0]), float(v[1])
                    z = float(v[2]) if len(v) >= 3 else 0.0
                    self.coordinates[int(k)] = (x, y, z)
                print(f"✅ Загружено {len(self.coordinates)} координат из '{self.filepath}'")
                return True
            except Exception as e:
                print(f"⚠️ Ошибка загрузки: {e}")
                return False
        print(f"ℹ️ Файл '{self.filepath}' не найден, создаём новый")
        return False

    def save(self) -> bool:
        """Сохранить в JSON файл ([x, y, z], z=0 явно)"""
        try:
            data = {}
            for k, v in self.coordinates.items():
                x, y = float(v[0]), float(v[1])
                z = float(v[2]) if len(v) >= 3 else 0.0
                data[str(k)] = [x, y, z]

            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(f"✅ Сохранено {len(self.coordinates)} координат в '{self.filepath}'")
            return True
        except Exception as e:
            print(f"❌ Ошибка сохранения: {e}")
            return False

    def add_tube(self, index: int, x: float, y: float, z: float = 0.0) -> bool:
        """Добавить координату пробирки (z=0 — только XY в расписании)"""
        if index <= 0:
            print(f"❌ Индекс должен быть > 0 (получено {index})")
            return False

        self.coordinates[index] = (float(x), float(y), float(z))
        print(f"✅ Добавлено: Tube {index} -> X={x:.2f}, Y={y:.2f}, Z={z:.2f}")
        return True

    def remove_tube(self, index: int) -> bool:
        """Удалить координату пробирки"""
        if index in self.coordinates:
            del self.coordinates[index]
            print(f"✅ Удалено: Tube {index}")
            return True
        print(f"⚠️ Tube {index} не найден")
        return False

    def update_tube(self, index: int, x: float, y: float, z: float = 0.0) -> bool:
        """Обновить координату пробирки"""
        if index in self.coordinates:
            old = self.coordinates[index]
            self.coordinates[index] = (float(x), float(y), float(z))
            oz = float(old[2]) if len(old) >= 3 else 0.0
            print(
                f"✅ Обновлено: Tube {index}: "
                f"({old[0]:.2f}, {old[1]:.2f}, {oz:.2f}) -> ({x:.2f}, {y:.2f}, {z:.2f})"
            )
            return True
        print(f"⚠️ Tube {index} не найден, используйте add_tube()")
        return False

    def get_tube(self, index: int) -> Tuple[float, ...] | None:
        """Получить координаты пробирки (x, y, z)"""
        return self.coordinates.get(index)

    def list_all(self):
        """Вывести все координаты"""
        if not self.coordinates:
            print("📭 Нет сохранённых координат")
            return

        print("\n" + "=" * 60)
        print("📍 КООРДИНАТЫ ПРОБИРОК  (z=0 → в расписании только XY)")
        print("=" * 60)
        print(f"{'Index':<8} | {'X (mm)':<10} | {'Y (mm)':<10} | {'Z (mm)':<10}")
        print("-" * 60)

        for idx in sorted(self.coordinates.keys()):
            c = self.coordinates[idx]
            x, y = c[0], c[1]
            z = c[2] if len(c) >= 3 else 0.0
            print(f"{idx:<8} | {x:<10.2f} | {y:<10.2f} | {z:<10.2f}")

        print("=" * 60)
        print(f"Всего: {len(self.coordinates)} пробирок\n")

    def clear_all(self):
        """Очистить все координаты"""
        self.coordinates.clear()
        print("🗑️ Все координаты удалены")


# ============================================================================
# ИНТЕРАКТИВНАЯ ВЕРСИЯ ДЛЯ JUPYTER (с ipywidgets)
# ============================================================================

def create_interactive_generator(filepath: str = "tube_coordinates.json"):
    """
    Создать интерактивный виджет для добавления координат в Jupyter
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display, clear_output
    except ImportError:
        print("❌ Установите ipywidgets: pip install ipywidgets")
        return None
    
    gen = TubeCoordinatesGenerator(filepath)
    
    # Создаём виджеты
    index_input = widgets.IntText(value=1, description='Tube Index:', min=1)
    x_input = widgets.FloatText(value=20.0, description='X (mm):', step=0.1)
    y_input = widgets.FloatText(value=95.0, description='Y (mm):', step=0.1)
    
    add_btn = widgets.Button(description='➕ Добавить', button_style='success')
    update_btn = widgets.Button(description='🔄 Обновить', button_style='warning')
    remove_btn = widgets.Button(description='🗑️ Удалить', button_style='danger')
    save_btn = widgets.Button(description='💾 Сохранить', button_style='primary')
    list_btn = widgets.Button(description='📋 Список', button_style='info')
    clear_btn = widgets.Button(description='🧹 Очистить всё', button_style='danger')
    
    output = widgets.Output()
    
    def on_add(b):
        with output:
            clear_output()
            gen.add_tube(index_input.value, x_input.value, y_input.value)
            gen.list_all()
    
    def on_update(b):
        with output:
            clear_output()
            gen.update_tube(index_input.value, x_input.value, y_input.value)
            gen.list_all()
    
    def on_remove(b):
        with output:
            clear_output()
            gen.remove_tube(index_input.value)
            gen.list_all()
    
    def on_save(b):
        with output:
            clear_output()
            gen.save()
    
    def on_list(b):
        with output:
            clear_output()
            gen.list_all()
    
    def on_clear(b):
        with output:
            clear_output()
            gen.clear_all()
            gen.list_all()
    
    # Привязываем обработчики
    add_btn.on_click(on_add)
    update_btn.on_click(on_update)
    remove_btn.on_click(on_remove)
    save_btn.on_click(on_save)
    list_btn.on_click(on_list)
    clear_btn.on_click(on_clear)
    
    # Компоновка
    input_box = widgets.VBox([index_input, x_input, y_input])
    button_box = widgets.HBox([add_btn, update_btn, remove_btn, save_btn, list_btn, clear_btn])
    
    ui = widgets.VBox([input_box, button_box, output])
    
    # Показываем текущие данные
    with output:
        gen.list_all()
    
    display(ui)
    
    return gen


def create_interactive_generator_v2(
    filepath: str = "tube_coordinates.json",
    printer=None,
    safe_z: float = 35.0,
    xy_feed: float = 3000.0,
    z_feed: float = 1200.0,
):
    """
    v2: UI + кнопка подъезда к X/Y (до добавления точки).

    По умолчанию только XY (высоту набираете заранее). SAFE_Z — опционально.
    printer — уже подключённый Printer3DClient (после home / G92 origin).
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display, clear_output
    except ImportError:
        print("❌ Установите ipywidgets: pip install ipywidgets")
        return None

    gen = TubeCoordinatesGenerator(filepath)

    index_input = widgets.IntText(value=1, description="Tube Index:", min=1)
    x_input = widgets.FloatText(value=20.0, description="X (mm):", step=0.1)
    y_input = widgets.FloatText(value=95.0, description="Y (mm):", step=0.1)
    z_input = widgets.FloatText(value=0.0, description="Z (mm):", step=0.5)
    lift_before = widgets.Checkbox(
        value=False,
        description=f"сначала поднять Z={float(safe_z):.1f}",
    )
    safe_z_input = widgets.FloatText(value=float(safe_z), description="lift Z:", step=0.5)
    xy_feed_input = widgets.FloatText(value=float(xy_feed), description="XY feed:", step=100.0)

    add_btn = widgets.Button(description="➕ Добавить", button_style="success")
    update_btn = widgets.Button(description="🔄 Обновить", button_style="warning")
    remove_btn = widgets.Button(description="🗑️ Удалить", button_style="danger")
    save_btn = widgets.Button(description="💾 Сохранить", button_style="primary")
    list_btn = widgets.Button(description="📋 Список", button_style="info")
    clear_btn = widgets.Button(description="🧹 Очистить всё", button_style="danger")
    goto_btn = widgets.Button(description="🚗 Ехать к X/Y", button_style="info")

    output = widgets.Output()

    def on_add(b):
        with output:
            clear_output()
            gen.add_tube(index_input.value, x_input.value, y_input.value, z_input.value)
            gen.list_all()

    def on_update(b):
        with output:
            clear_output()
            gen.update_tube(index_input.value, x_input.value, y_input.value, z_input.value)
            gen.list_all()

    def on_remove(b):
        with output:
            clear_output()
            gen.remove_tube(index_input.value)
            gen.list_all()

    def on_save(b):
        with output:
            clear_output()
            gen.save()

    def on_list(b):
        with output:
            clear_output()
            gen.list_all()

    def on_clear(b):
        with output:
            clear_output()
            gen.clear_all()
            gen.list_all()

    def on_goto(b):
        with output:
            clear_output()
            if printer is None:
                print("❌ printer не передан в create_interactive_generator_v2(..., printer=printer)")
                return
            if not getattr(printer, "is_connected", lambda: True)():
                print("❌ Принтер не подключён")
                return
            x = float(x_input.value)
            y = float(y_input.value)
            feed_xy = float(xy_feed_input.value)
            try:
                if lift_before.value:
                    z_safe = float(safe_z_input.value)
                    print(f"🚗 SAFE_Z={z_safe:.2f} → XY=({x:.2f}, {y:.2f})")
                    printer.move_safe(z_safe, z_feed=z_feed)
                else:
                    print(f"🚗 XY=({x:.2f}, {y:.2f}) (Z не трогаем)")
                printer.move_xy(x, y, xy_feed=feed_xy)
                print(f"✅ Над точкой X={x:.2f}, Y={y:.2f}")
            except Exception as e:
                print(f"❌ Ошибка движения: {e}")

    add_btn.on_click(on_add)
    update_btn.on_click(on_update)
    remove_btn.on_click(on_remove)
    save_btn.on_click(on_save)
    list_btn.on_click(on_list)
    clear_btn.on_click(on_clear)
    goto_btn.on_click(on_goto)

    input_box = widgets.VBox(
        [index_input, x_input, y_input, z_input, lift_before, safe_z_input, xy_feed_input]
    )
    button_box = widgets.HBox(
        [goto_btn, add_btn, update_btn, remove_btn, save_btn, list_btn, clear_btn]
    )
    hint = widgets.HTML(
        "<b>v2:</b> X/Y (Z=0) → <b>🚗 Ехать</b> только XY → ➕ Добавить → 💾 Сохранить"
    )

    ui = widgets.VBox([hint, input_box, button_box, output])

    with output:
        if printer is None:
            print("⚠️ printer=None — кнопка «Ехать» не сработает, пока не передадите printer=")
        gen.list_all()

    display(ui)

    return gen


# ============================================================================
# КОНСОЛЬНАЯ ВЕРСИЯ (для запуска из терминала)
# ============================================================================

def console_generator(filepath: str = "tube_coordinates.json"):
    """
    Консольный интерфейс для добавления координат
    """
    gen = TubeCoordinatesGenerator(filepath)
    
    print("\n" + "="*60)
    print("🧪 ГЕНЕРАТОР КООРДИНАТ ПРОБИРОК")
    print("="*60)
    
    while True:
        print("\n1. ➕ Добавить пробирку")
        print("2. 🔄 Обновить пробирку")
        print("3. 🗑️ Удалить пробирку")
        print("4. 📋 Показать все координаты")
        print("5. 💾 Сохранить в файл")
        print("6. 🚀 Выход и сохранение")
        print("7. 🧹 Очистить всё")
        
        choice = input("\nВыберите действие (1-7): ").strip()
        
        if choice == '1':
            try:
                idx = int(input("Индекс пробирки: "))
                x = float(input("Координата X (мм): "))
                y = float(input("Координата Y (мм): "))
                gen.add_tube(idx, x, y)
            except ValueError as e:
                print(f"❌ Ошибка ввода: {e}")
        
        elif choice == '2':
            try:
                idx = int(input("Индекс пробирки: "))
                x = float(input("Новая X (мм): "))
                y = float(input("Новая Y (мм): "))
                gen.update_tube(idx, x, y)
            except ValueError as e:
                print(f"❌ Ошибка ввода: {e}")
        
        elif choice == '3':
            try:
                idx = int(input("Индекс пробирки для удаления: "))
                gen.remove_tube(idx)
            except ValueError as e:
                print(f"❌ Ошибка ввода: {e}")
        
        elif choice == '4':
            gen.list_all()
        
        elif choice == '5':
            gen.save()
        
        elif choice == '6':
            gen.save()
            print("\n✅ До свидания!")
            break
        
        elif choice == '7':
            confirm = input("⚠️ Вы уверены? (y/n): ").strip().lower()
            if confirm == 'y':
                gen.clear_all()
        
        else:
            print("❌ Неверный выбор")


# =============================================================================
# ScheduleRunner v3.1 (copied from бери_меня.ipynb cell 38)
# =============================================================================

class ScheduleRunner:
    """
    Расписание насосов (MF) + 3D-принтер.

    v3: конвертация позиций через MF.device.convertTiksToVolume / convertVolumeToTiks
    (как в smart_pump), с fallback на VolumeTick если метода нет (mock).

    Принтер (по умолчанию только XY):
        - Высоту набираете заранее (prepare / jog / mark_origin).
        - Координаты: [x, y] или [x, y, z]. z=0 (по умолчанию) — Z не трогаем.
        - z ≠ 0 — перед дозой опуститься/подняться на z, после дозы вернуться на 0.
        - Старт расписания больше не делает принудительный подъём.
    """

    def __init__(
        self,
        MF,
        printer=None,
        pumps=(0, 1, 2, 3),
        tick_sleep=0.01,
        coordinates_file="tube_coordinates.json",
    ):
        self.MF = MF
        self.printer = printer
        self.pumps = list(pumps)
        self.tick_sleep = float(tick_sleep)

        self.SAFETY_MARGIN = 500  # ticks; в µL через device.convertTiksToVolume
        # Travel / work Z больше не гоняются константами: см. z в tube_coordinates.
        # Атрибуты оставлены для совместимости старых ноутбуков (не используются в run).
        self.SAFE_Z = 0.0
        self.WORK_Z = 0.0
        self.XY_FEED = 3000.0
        self.Z_FEED = 1200.0
        self.XY_SETTLE_DELAY = 0.3
        self.Z_SETTLE_DELAY = 0.5
        self.PRE_PUMP_DELAY = 0.5

        self.fill_speed = 100.0  # µL/s — скорость заправки (было 750; ломало систему)
        self.fill_done_vol_margin = 50.0
        self.fill_poll_s = 0.25
        # Quiet by default: one line per tube (coords + flows). verbose=True for debug.
        self.verbose = False
        # Optional campaign stock (closed_loop.SyringeBudget); set by MFHeads/Lab.
        self.syringe_budget = None
        self.head_role = "A"

        self.sch = None
        self.sch_len = 0
        self.idx = 0
        self.time_left = 0.0

        self._pause_evt = asyncio.Event()
        self._pause_evt.set()
        self._stop_evt = asyncio.Event()
        self._emergency = False

        self.tube_coordinates = self._load_coordinates(coordinates_file)
        self.volume_tick = self._resolve_volume_ticks()  # fallback only
        self.pumps_to_fill = list(self.pumps)

        if not hasattr(MF, "SetSpeedAndVolumeToMove"):
            raise AttributeError("У MF нет метода SetSpeedAndVolumeToMove().")

        if hasattr(MF, "attach"):
            MF.attach(runner=self, printer=printer)
        else:
            try:
                MF.runner = self
                if printer is not None:
                    MF.printer = printer
            except Exception:
                pass

        try:
            conv = (
                "device.convertTiksToVolume"
                if hasattr(self._device(), "convertTiksToVolume")
                else "VolumeTick fallback"
            )
        except RecursionError:
            conv = "VolumeTick fallback (device hasattr RecursionError)"
        n = len(self.tube_coordinates)
        mode = "printer+XY" if self.printer is not None else "pumps-only"
        print(f"[SCHEDULE] ready | {mode} | tubes={n} | pumps={self.pumps} | {conv}")

    # ------------------------------------------------------------------
    # Device / volume helpers (µL via PumpDevice converters)
    # ------------------------------------------------------------------

    def _device(self):
        dev = getattr(self.MF, "device", None)
        if dev is None:
            client = getattr(self.MF, "client", None)
            dev = getattr(client, "device", None) if client is not None else None
        if dev is None or not hasattr(dev, "syringes"):
            raise AttributeError("Не нашёл device.syringes.")
        return dev

    def _resolve_volume_ticks(self):
        dev = self._device()
        vt = {}
        for p in range(max(self.pumps) + 1):
            syr = dev.syringes[p]
            if syr is not None:
                vt[p] = float(syr.parameters.VolumeTick)
        return vt

    def _pos_to_vol(self, pump, ticks):
        dev = self._device()
        ticks_i = int(round(float(ticks)))
        if hasattr(dev, "convertTiksToVolume"):
            return float(dev.convertTiksToVolume(pump, ticks_i))
        return ticks_i * float(self.volume_tick[pump])

    def _max_volume(self, pump):
        dev = self._device()
        syr = dev.syringes[pump]
        if syr is None:
            return 10000.0
        params = syr.parameters
        if hasattr(params, "maxVolume"):
            return float(params.maxVolume)
        if hasattr(params, "MaxTick"):
            return self._pos_to_vol(pump, int(params.MaxTick))
        return 10000.0

    def _safety_margin_vol(self, pump):
        return self._pos_to_vol(pump, self.SAFETY_MARGIN)

    def _fill_speed_for(self, pump):
        fs = self.fill_speed
        if isinstance(fs, (list, tuple)):
            try:
                idx = self.pumps.index(pump)
                return float(fs[idx]) if idx < len(fs) else float(fs[-1])
            except ValueError:
                return float(fs[-1])
        return float(fs)

    def _read_ticks(self, cur_all, pump):
        if isinstance(cur_all, dict):
            return float(cur_all[pump])
        return float(cur_all[pump])

    async def _get_volumes(self):
        cur_all = await self.MF.GetPositionsMF()
        return {p: self._pos_to_vol(p, self._read_ticks(cur_all, p)) for p in self.pumps}

    def _row_volume_targets(self, speed_map, t_seconds):
        return {
            p: float(speed_map.get(p, 0.0)) * float(t_seconds)
            for p in self.pumps
        }

    # ------------------------------------------------------------------
    # Coordinates / control / load
    # ------------------------------------------------------------------

    def _load_coordinates(self, filepath):
        coordinates = {}
        if not os.path.exists(filepath):
            print(f"[WARNING] Coordinates file '{filepath}' not found.")
            return coordinates
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            for key, value in data.items():
                x = float(value[0])
                y = float(value[1])
                z = float(value[2]) if len(value) >= 3 else 0.0
                coordinates[int(key)] = (x, y, z)
            print(f"[COORDINATES] Loaded {len(coordinates)} tubes from '{filepath}'")
        except Exception as e:
            print(f"[ERROR] Failed to load coordinates: {e}")
        return coordinates

    def reload_coordinates(self, filepath=None):
        self.tube_coordinates = self._load_coordinates(filepath or "tube_coordinates.json")

    @staticmethod
    def _tube_xyz(coord) -> tuple[float, float, float]:
        """Accept (x, y) or (x, y, z); missing z → 0."""
        x = float(coord[0])
        y = float(coord[1])
        z = float(coord[2]) if len(coord) >= 3 else 0.0
        return x, y, z

    def pause(self):
        """Freeze schedule and immediately stop pumps + printer (do not wait for dose end)."""
        self._pause_evt.clear()
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._stop_motors_safe(self.pumps))
        except RuntimeError:
            pass
        if self.printer is not None:
            try:
                self.printer.stop()
            except Exception as e:
                print(f"[SCHEDULE] printer.stop on pause failed: {e}")
        print("[SCHEDULE] pause (motors + printer stopped)")

    def resume(self):
        self._pause_evt.set()
        print("[SCHEDULE] resume")

    def stop(self, emergency: bool = False):
        """
        Stop the schedule loop.
        emergency=True: skip parking the printer in finally (used by MF.stop).
        Also requests motor OFF ASAP (does not wait for the next sleep).
        """
        self._emergency = bool(emergency)
        self._stop_evt.set()
        self._pause_evt.set()
        print("[SCHEDULE] stop" + (" (emergency)" if emergency else ""))
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._stop_motors_safe(self.pumps))
        except RuntimeError:
            pass
        if self.printer is not None:
            try:
                self.printer.stop()
            except Exception:
                pass

    def _vprint(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    async def _sleep_check(self, seconds: float):
        """Sleep in small steps; exit early on stop/pause."""
        end = time.monotonic() + max(0.0, float(seconds))
        while time.monotonic() < end:
            if self._stop_evt.is_set():
                return
            if not self._pause_evt.is_set():
                await self._pause_evt.wait()
                return
            await asyncio.sleep(min(0.05, end - time.monotonic()))

    def load(self, sch):
        """
        Load schedule from CSV path / DataFrame.
        Columns: pump indices (0,1,2,...), time (or t/8), optional index.
        Pumps used in the run are taken from the file headers.
        """
        df = normalize_schedule(sch)
        pumps = schedule_pumps(df)
        self.sch = df
        self.sch_len = len(df)
        self.idx = 0
        self.pumps = pumps
        self.pumps_to_fill = list(pumps)
        self.time_left = float(df["time"].sum())
        has_index = "index" in df.columns
        n_uvvis = int(df["uvvis"].sum()) if "uvvis" in df.columns else 0
        n_bg = int(df["uvvis_bg"].sum()) if "uvvis_bg" in df.columns else 0
        print(
            f"[SCHEDULE] loaded rows={self.sch_len}, pumps={pumps}, "
            f"time={self.time_left:.2f}s, tube_index={'yes' if has_index else 'no'}, "
            f"uvvis_rows={n_uvvis}, uvvis_bg_rows={n_bg}"
        )
        if self.printer is not None and not has_index:
            print("[SCHEDULE] WARNING: printer set but no 'index' column — will not move XY")
        if self.printer is None and has_index:
            print("[SCHEDULE] NOTE: 'index' column present but printer=None — pumps only")
        return df

    # ------------------------------------------------------------------
    # MF I/O
    # ------------------------------------------------------------------

    async def _stop_motors_safe(self, pumps=None):
        try:
            if pumps is None:
                await self.MF.Stop()
            else:
                await self.MF.Stop(list(pumps))
        except Exception as e:
            print("[SCHEDULE] Stop() error:", repr(e))

    async def _start_motors_safe(self, pumps=None):
        try:
            if pumps is None:
                await self.MF.Start(force=True)
            else:
                await self.MF.Start(list(pumps), force=True)
        except Exception as e:
            print("[SCHEDULE] Start() error:", repr(e))


    # ------------------------------------------------------------------
    # Valve control (v3.1)
    # ------------------------------------------------------------------

    async def _set_valves(self, pumps, state: int):
        """state=0 — система (дозирование), state=1 — заправка. One Modbus write."""
        targets = list(pumps)
        if not targets:
            return
        label = "FILL (open=1)" if state == 1 else "WORK (close=0)"
        if hasattr(self.MF, "valves_open") and hasattr(self.MF, "valves_close"):
            if state == 1:
                await self.MF.valves_open(targets)
            else:
                await self.MF.valves_close(targets)
        else:
            for p in targets:
                await self.MF.ValveChangeOne(p, state)
        self._vprint(f"[VALVE] pumps {targets} -> {label}")
        await self._sleep_check(0.5)

    async def _set_valves_work(self, pumps=None):
        targets = list(pumps) if pumps is not None else list(self.pumps)
        if targets:
            await self._set_valves(targets, 0)

    async def _set_valves_fill(self, pumps):
        if pumps:
            await self._set_valves(list(pumps), 1)

    async def _issue_dispense_chunk(self, chunk_plan):
        cur_vols = await self._get_volumes()
        abs_speeds = []
        tgt_vols = []
        for p in self.pumps:
            if p in chunk_plan and chunk_plan[p]["chunk_vol"] > 0:
                cp = chunk_plan[p]
                abs_speeds.append(abs(cp["speed"]))
                tgt_vols.append(float(cp["target_vol"]))
            else:
                abs_speeds.append(0.0)
                tgt_vols.append(float(cur_vols[p]))

        self._vprint(f"[MOTION] chunk pumps={[p for p in chunk_plan if chunk_plan[p]['chunk_vol'] > 0]}")
        self._vprint(f"[MOTION] speeds={abs_speeds}")
        self._vprint(f"[MOTION] target_volumes={tgt_vols}")

        await self._set_valves_work(list(chunk_plan.keys()))
        await self.MF.SetSpeedAndVolumeToMove(self.pumps, abs_speeds, tgt_vols)
        await self._sleep_check(0.05)

    async def _wait_chunk(self, chunk_remaining, chunk_speed):
        dispensed = {p: 0.0 for p in chunk_remaining}
        active = {p: rem for p, rem in chunk_remaining.items() if rem > 0}
        if not active:
            return dispensed

        t_total = max(active[p] / chunk_speed[p] for p in active)
        t_left = t_total
        t_start = time.monotonic()
        paused = False

        while t_left > 0:
            if self._stop_evt.is_set():
                return dispensed

            if not self._pause_evt.is_set():
                if not paused:
                    elapsed = time.monotonic() - t_start
                    for p in list(active.keys()):
                        d = min(active[p], elapsed * chunk_speed[p])
                        dispensed[p] += d
                        active[p] -= d
                    paused = True
                    self._vprint(f"[SCHEDULE] PAUSE | chunk left µL={active}")
                    await self._stop_motors_safe(list(active.keys()))

                await self._pause_evt.wait()
                if self._stop_evt.is_set():
                    return dispensed

                active = {p: rem for p, rem in active.items() if rem > 0}
                if active and paused:
                    self._vprint(f"[SCHEDULE] RESUME | chunk left µL={active}")
                    cur_vols = await self._get_volumes()
                    resume_plan = {
                        p: {
                            "speed": chunk_speed[p],
                            "target_vol": cur_vols[p] - rem,
                            "chunk_vol": rem,
                        }
                        for p, rem in active.items()
                    }
                    await self._issue_dispense_chunk(resume_plan)
                    await self._start_motors_safe(list(active.keys()))
                    t_total = max(active[p] / chunk_speed[p] for p in active)
                    t_left = t_total
                    t_start = time.monotonic()
                    paused = False

            await asyncio.sleep(min(self.tick_sleep, max(t_left, 0.0)))

            if not paused:
                elapsed = time.monotonic() - t_start
                t_left = max(0.0, t_total - elapsed)

        for p in list(active.keys()):
            dispensed[p] += active[p]

        return dispensed

    # ------------------------------------------------------------------
    # Fill
    # ------------------------------------------------------------------

    async def _wait_fill_done(self, pumps_to_fill, timeout_s):
        targets = {
            p: self._fill_target_for_pump(p, self._max_volume(p)) for p in pumps_to_fill
        }
        deadline = time.monotonic() + timeout_s

        while time.monotonic() < deadline:
            if self._stop_evt.is_set():
                return False
            if not self._pause_evt.is_set():
                await self._stop_motors_safe(pumps_to_fill)
                await self._pause_evt.wait()
                if self._stop_evt.is_set():
                    return False
                # resume fill motors after pause
                await self.MF.Start(list(pumps_to_fill), force=True)
            cur_vols = await self._get_volumes()
            if all(
                cur_vols[p] >= targets[p] - self.fill_done_vol_margin
                for p in pumps_to_fill
            ):
                return True
            await self._sleep_check(self.fill_poll_s)
        return False

    def _fill_target_for_pump(self, pump: int, v_max_hw: float) -> float:
        """
        Absolute syringe target µL. Caps by campaign remaining budget when set:
        rem 30 mL + 10 mL syringe → 10000; rem 7 mL → 7000.
        """
        sb = getattr(self, "syringe_budget", None)
        if sb is None:
            return float(v_max_hw)
        role = str(getattr(self, "head_role", "A") or "A")
        try:
            return float(sb.fill_target_ul(role, int(pump), float(v_max_hw)))
        except Exception:
            return float(v_max_hw)

    async def _fill_pumps_to_max(self, pumps_to_fill):
        if not pumps_to_fill:
            return

        pumps_to_fill = list(dict.fromkeys(pumps_to_fill))
        self._vprint(f"[FILL] Starting for pumps: {pumps_to_fill}")

        try:
            await self._set_valves_fill(pumps_to_fill)

            cur_vols = await self._get_volumes()
            fill_speeds = []
            target_volumes = []
            active = []
            max_fill_time = 0.0
            eps = float(getattr(self, "fill_done_vol_margin", 50.0) or 50.0)

            for p in pumps_to_fill:
                spd = self._fill_speed_for(p)
                v_max = self._max_volume(p)
                v_cur = float(cur_vols[p])
                v_tgt = self._fill_target_for_pump(p, v_max)
                if v_tgt <= v_cur + eps:
                    self._vprint(
                        f"  [FILL] Pump {p}: skip (cur={v_cur:.1f} ≥ budget-cap "
                        f"{v_tgt:.1f} / hw_max={v_max:.1f} µL)"
                    )
                    continue
                fill_speeds.append(spd)
                target_volumes.append(v_tgt)
                active.append(p)

                v_rem = max(0.0, v_tgt - v_cur)
                est_time = v_rem / spd if spd > 0 else 60.0
                max_fill_time = max(max_fill_time, est_time + 2.0)

                self._vprint(
                    f"  [FILL] Pump {p}: {v_cur:.1f} -> {v_tgt:.1f} µL "
                    f"(hw_max={v_max:.1f}) | {v_rem:.1f} µL left | "
                    f"fill_speed={spd} µL/s | ~{est_time:.1f}s"
                )

            if not active:
                self._vprint("[FILL] nothing to fill (budget/already full)")
                return

            self._vprint(f"[FILL] SetSpeedAndVolumeToMove speeds={fill_speeds} volumes={target_volumes}")
            await self.MF.Stop(active)
            await self.MF.SetSpeedAndVolumeToMove(active, fill_speeds, target_volumes)
            await self.MF.Start(active, force=True)

            timeout = max(max_fill_time, 1.0)
            self._vprint(f"[FILL] Waiting up to {timeout:.1f}s (position poll)...")
            reached = await self._wait_fill_done(active, timeout)
            if not reached:
                print("[FILL] WARNING: timeout before target")

            await self.MF.Stop(active)

            after = await self._get_volumes()
            for p in active:
                v_max = self._max_volume(p)
                v_tgt = self._fill_target_for_pump(p, v_max)
                pct = (after[p] / v_max * 100) if v_max > 0 else 0
                self._vprint(
                    f"[FILL] Pump {p}: {after[p]:.1f}/{v_tgt:.1f} µL "
                    f"(hw_max {v_max:.1f}, {pct:.1f}%)"
                )

            self._vprint("[FILL] Done")
        finally:
            await self._set_valves_work(pumps_to_fill)


    # ------------------------------------------------------------------
    # Multi-chunk dosing
    # ------------------------------------------------------------------

    async def _dose_row_chunks(self, row_idx, speed_map, t_total):
        """
        Dose one schedule row by volume chunks.

        Prefers refill *before* dispensing when a fillable pump does not yet
        hold enough for the remaining row volume (avoids mid-dose stoichiometry
        breaks). If the syringe is already full but still short of v_rem
        (row larger than maxVolume), falls back to multi-chunk dispense + refill.
        """
        v_req = self._row_volume_targets(speed_map, t_total)
        # Clip dose to remaining campaign budget (same stock that caps fill).
        sb = getattr(self, "syringe_budget", None)
        role = str(getattr(self, "head_role", "A") or "A")
        if sb is not None:
            for p in list(v_req.keys()):
                want = float(v_req[p])
                if want <= 0:
                    continue
                clipped = float(sb.clip_dose_ul(role, int(p), want))
                if clipped + 0.5 < want:
                    self._vprint(
                        f"[DOSE] P{p}: clip {want:.1f}→{clipped:.1f} µL (budget left)"
                    )
                v_req[p] = clipped

        dispense_pumps = [p for p in self.pumps if v_req[p] > 0]
        if not dispense_pumps:
            # Idle / dwell row: all speeds 0, but time > 0 → just wait.
            t_wait = float(t_total)
            if t_wait > 0:
                self._vprint(
                    f"[DOSE] Row {row_idx + 1}: idle (all pumps 0) — wait {t_wait:g}s"
                )
                await self._stop_motors_safe(self.pumps)
                await self._sleep_check(t_wait)
            else:
                self._vprint(
                    f"[DOSE] Row {row_idx + 1}: no positive dispense pumps, skip"
                )
            return

        v_done = {p: 0.0 for p in self.pumps}
        chunk_speed = {p: float(speed_map[p]) for p in dispense_pumps}
        fill_eps = float(getattr(self, "fill_done_vol_margin", 50.0))

        targets_str = ", ".join(f"P{p}={v_req[p]:.1f}" for p in dispense_pumps)
        self._vprint(f"\n[DOSE] Row {row_idx + 1} targets (µL): {targets_str}")

        chunk_num = 0
        while True:
            if self._stop_evt.is_set():
                return

            if all(v_done[p] >= v_req[p] - 0.5 for p in dispense_pumps):
                break

            chunk_num += 1
            cur_vols = await self._get_volumes()
            chunk_plan = {}
            need_fill = []

            for p in dispense_pumps:
                v_rem = v_req[p] - v_done[p]
                if v_rem <= 0.5:
                    continue

                v_cur = float(cur_vols[p])
                v_max = float(self._max_volume(p))
                v_cap = self._fill_target_for_pump(p, v_max)
                margin = self._safety_margin_vol(p)
                v_available = max(0.0, v_cur - margin)
                can_fill = p in self.pumps_to_fill
                # "full" = reached hardware max OR campaign budget fill cap
                not_full = v_cur < (v_cap - fill_eps)

                # Prefill: not enough for the rest of this row, and syringe can take more
                if v_available + 0.5 < v_rem and can_fill and not_full:
                    need_fill.append(p)
                    continue

                if v_available <= 0:
                    if can_fill:
                        # Already at/near max but safety margin left nothing usable,
                        # or fill just failed — try one more fill if not full, else error.
                        if not_full:
                            need_fill.append(p)
                            continue
                        raise RuntimeError(
                            f"PUMP {p}: no usable volume ({v_cur:.1f} µL, "
                            f"margin={margin:.1f} µL, budget_cap={v_cap:.1f}) after fill"
                        )
                    raise RuntimeError(
                        f"PUMP {p}: empty ({v_cur:.1f} µL) and not in fill list"
                    )

                # Enough for rem, or full syringe but rem > capacity → chunk what we can
                v_chunk = min(v_rem, v_available)
                chunk_plan[p] = {
                    "speed": chunk_speed[p],
                    "target_vol": v_cur - v_chunk,
                    "chunk_vol": v_chunk,
                }

            if need_fill:
                pumps_fill = sorted(set(need_fill))
                self._vprint(
                    f"[DOSE] Chunk {chunk_num}: prefill before dose {pumps_fill}"
                )
                await self._stop_motors_safe(self.pumps)
                await self._fill_pumps_to_max(pumps_fill)
                continue

            if not chunk_plan:
                raise RuntimeError(f"Row {row_idx + 1}: cannot plan next chunk")

            parts = ", ".join(
                f"P{p} {chunk_plan[p]['chunk_vol']:.1f}/{v_req[p]-v_done[p]:.1f} µL"
                for p in sorted(chunk_plan)
            )
            self._vprint(f"[DOSE] Chunk {chunk_num}: {parts}")

            chunk_remaining = {p: chunk_plan[p]["chunk_vol"] for p in chunk_plan}
            await self._issue_dispense_chunk(chunk_plan)
            await self._start_motors_safe(list(chunk_plan.keys()))

            segment = await self._wait_chunk(chunk_remaining, chunk_speed)
            for p, d in segment.items():
                v_done[p] += d
                if sb is not None and d > 0:
                    try:
                        sb.add_ul(sb.name_for_head_pump(role, int(p)), float(d))
                    except Exception:
                        pass

            done_str = ", ".join(
                f"P{p} {v_done[p]:.1f}/{v_req[p]:.1f} µL" for p in dispense_pumps
            )
            self._vprint(f"[DOSE] Progress: {done_str}")

        self._vprint(f"[DOSE] Row {row_idx + 1} complete")

    async def dose_speeds(self, speed_map: dict[int, float], t_seconds: float, *, row_idx: int = 0):
        """
        Dose one logical row on THIS head only (fill + chunks).
        Used by MFHeads.run_multihead_schedule for parallel A∥B starts.
        """
        self._stop_evt.clear()
        self._pause_evt.set()
        sm = {int(p): float(speed_map.get(p, 0.0)) for p in self.pumps}
        await self._dose_row_chunks(int(row_idx), sm, float(t_seconds))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_uvvis_file(raw) -> str | None:
        if raw is None:
            return None
        try:
            if isinstance(raw, float) and not np.isfinite(raw):
                return None
        except TypeError:
            pass
        s = str(raw).strip()
        if not s or s.lower() in ("nan", "none"):
            return None
        return s

    def _upcoming_uvvis_file(self, from_idx: int) -> str | None:
        """Next schedule row with uvvis=1 → its uvvis_file (for naming blank)."""
        if self.sch is None or "uvvis" not in self.sch.columns:
            return None
        for j in range(int(from_idx), self.sch_len):
            r = self.sch.iloc[j]
            if not _schedule_truthy(r.get("uvvis")):
                continue
            if "uvvis_file" in self.sch.columns:
                return self._clean_uvvis_file(r.get("uvvis_file"))
            return None
        return None

    async def _notify_rd(self, event: str, **ctx) -> None:
        """Forward lifecycle signals to MF.response_devices (no-op if none)."""
        mf = self.MF
        notify = getattr(mf, "notify_response_devices", None)
        if notify is None:
            return
        await notify(event, **ctx)

    async def run(self, start_idx=0):
        if self.sch is None:
            raise RuntimeError("Schedule not loaded. Call runner.load(...)")

        self._stop_evt.clear()
        self._pause_evt.set()
        self._emergency = False
        self.idx = max(0, int(start_idx))
        self.time_left = float(self.sch.loc[self.idx:, "time"].sum())

        # Keep status LIVE when Ocean uses USB subprocess isolation (monitor pumps).
        # Otherwise pause for the whole schedule (legacy safe path).
        ocean_iso = any(
            bool(getattr(d, "usb_isolation", False))
            for d in (getattr(self.MF, "response_devices", None) or [])
        )
        pause_status = getattr(self.MF, "pause_status_poll", None)
        wait_idle = getattr(self.MF, "_wait_status_poll_idle", None)
        status_paused = False
        if not ocean_iso:
            if callable(pause_status):
                pause_status(True, hard=False)
            if callable(wait_idle):
                await wait_idle(8.0)
            if callable(pause_status):
                pause_status(True, hard=True)
            status_paused = True
            await asyncio.sleep(0.5)
        else:
            print(
                "[SCHEDULE] status window stays LIVE "
                "(Ocean usb_isolation — pumps monitorable)"
            )

        try:
            if self.printer is not None:
                self.printer.setup_mm_absolute()
                await self._sleep_check(0.2)

            await self._set_valves_work(self.pumps)

            await self._notify_rd(
                "schedule_start",
                start_idx=self.idx,
                sch_len=self.sch_len,
            )
            # Explicit dark calibration signal (devices do not infer from rows).
            await self._notify_rd("calibrate_dark", start_idx=self.idx)

            for k in range(self.idx, self.sch_len):
                if self._stop_evt.is_set():
                    print("[SCHEDULE] stopped")
                    break

                await self._pause_evt.wait()
                if self._stop_evt.is_set():
                    break

                row = self.sch.iloc[k]
                t = float(row["time"])
                speed_map = {p: float(row[str(p)]) for p in self.pumps}
                flows = {p: v for p, v in speed_map.items() if abs(v) > 1e-12}

                big_index = None
                if "index" in self.sch.columns and pd.notna(row.get("index")):
                    try:
                        big_index = int(row["index"])
                    except (ValueError, TypeError):
                        big_index = None

                self.idx = k
                self.time_left -= t

                row_ctx = {
                    "row_idx": k,
                    "row": row,
                    "speed_map": speed_map,
                    "t_seconds": t,
                    "tube_index": big_index,
                    "flows": flows,
                }
                await self._notify_rd("row_start", **row_ctx)

                ts = time.strftime("%H:%M:%S")
                work_z = 0.0
                if self.printer is not None and big_index is not None:
                    if big_index in self.tube_coordinates:
                        x, y, work_z = self._tube_xyz(self.tube_coordinates[big_index])
                        z_bit = f" Z={work_z:g}" if abs(work_z) > 1e-9 else ""
                        print(
                            f"[{ts}] tube {big_index}  XY({x:g}, {y:g}){z_bit}  "
                            f"flows={flows}  t={t:g}s"
                        )

                        self.printer.move_xy(x, y, xy_feed=self.XY_FEED, wait=True)
                        if self._stop_evt.is_set() or not self._pause_evt.is_set():
                            await self._pause_evt.wait()
                            if self._stop_evt.is_set():
                                break
                            self.printer.move_xy(x, y, xy_feed=self.XY_FEED, wait=True)

                        if abs(work_z) > 1e-9:
                            self.printer.move_z(work_z, z_feed=self.Z_FEED, wait=True)

                        # dose only after head actually arrived (M400 + M114 check)
                        try:
                            if abs(work_z) > 1e-9:
                                self.printer.wait_until(x=x, y=y, z=work_z, log=True)
                            else:
                                self.printer.wait_until(x=x, y=y, log=True)
                        except Exception as e:
                            print(f"[{ts}] PRINTER arrive check failed: {e}")
                            raise

                        if self.PRE_PUMP_DELAY > 0:
                            await self._sleep_check(self.PRE_PUMP_DELAY)
                    else:
                        print(f"[{ts}] WARNING: tube {big_index} not in coordinates | flows={flows}")
                else:
                    print(f"[{ts}] row {k + 1}/{self.sch_len}  flows={flows}  t={t:g}s")

                uvvis_on = False
                if "uvvis" in self.sch.columns:
                    uvvis_on = _schedule_truthy(row.get("uvvis"))
                uvvis_bg_on = False
                if "uvvis_bg" in self.sch.columns:
                    uvvis_bg_on = _schedule_truthy(row.get("uvvis_bg"))
                saxs_on = False
                if "saxs" in self.sch.columns:
                    saxs_on = _schedule_truthy(row.get("saxs"))
                saxs_bg_on = False
                if "saxs_bg" in self.sch.columns:
                    saxs_bg_on = _schedule_truthy(row.get("saxs_bg"))

                async def _dose():
                    if float(t) > 0:
                        await self._dose_row_chunks(k, speed_map, t)

                async def _blank():
                    upcoming = self._upcoming_uvvis_file(k)
                    # Prefer explicit file on this bg row if present
                    own = None
                    if "uvvis_file" in self.sch.columns:
                        own = self._clean_uvvis_file(row.get("uvvis_file"))
                    sample_file = own or upcoming
                    print(
                        f"[{ts}] uvvis_bg=1 on row {k + 1}: solvent blank "
                        f"(after fluidics of this row)"
                        + (f" → next sample {sample_file}" if sample_file else "")
                    )
                    await self._notify_rd(
                        "calibrate_background",
                        prompt=False,
                        **row_ctx,
                        upcoming_uvvis_file=sample_file,
                        uvvis_file=sample_file,
                        sample_file=sample_file,
                        device_kinds=("ocean",),
                    )

                async def _saxs_blank():
                    file_override = None
                    if "saxs_file" in self.sch.columns:
                        file_override = row.get("saxs_file")
                    print(
                        f"[{ts}] saxs_bg=1 on row {k + 1}: Pilatus background"
                        + (f" → {file_override}" if file_override else "")
                    )
                    await self._notify_rd(
                        "calibrate_background",
                        **row_ctx,
                        filename=file_override,
                        saxs_file=file_override,
                        sample_file=file_override,
                        device_kinds=("pilatus",),
                    )

                async def _saxs_acq():
                    file_override = None
                    if "saxs_file" in self.sch.columns:
                        file_override = row.get("saxs_file")
                    print(
                        f"[{ts}] saxs=1 on row {k + 1}: Pilatus acquire"
                        + (f" → {file_override}" if file_override else "")
                    )
                    await self._notify_rd(
                        "acquire",
                        **row_ctx,
                        filename=file_override,
                        saxs_file=file_override,
                        sample_file=file_override,
                        device_kinds=("pilatus",),
                        should_stop=lambda: self._stop_evt.is_set(),
                    )

                if uvvis_on and uvvis_bg_on:
                    # Unusual: wash/dose → blank → acquire (sequential).
                    await _dose()
                    await _blank()
                    if saxs_bg_on:
                        await _saxs_blank()
                    file_override = None
                    if "uvvis_file" in self.sch.columns:
                        file_override = row.get("uvvis_file")
                    acq_ctx = {
                        **row_ctx,
                        "filename": file_override,
                        "uvvis_file": file_override,
                        "refresh_background": False,
                        "should_stop": lambda: self._stop_evt.is_set(),
                        "device_kinds": ("ocean",),
                    }
                    print(
                        f"[{ts}] uvvis=1 on row {k + 1}: acquire after blank "
                        f"(refresh_background=False)"
                    )
                    await self._notify_rd("acquire", **acq_ctx)
                    if saxs_on:
                        await _saxs_acq()
                elif uvvis_on:
                    file_override = None
                    if "uvvis_file" in self.sch.columns:
                        file_override = row.get("uvvis_file")
                    acq_ctx = {
                        **row_ctx,
                        "filename": file_override,
                        "uvvis_file": file_override,
                        "refresh_background": False,
                        "should_stop": lambda: self._stop_evt.is_set(),
                        "device_kinds": ("ocean",),
                    }
                    print(
                        f"[{ts}] uvvis=1 on row {k + 1}: acquire || MF time={t:g}s "
                        f"(blank from earlier uvvis_bg; refresh_background=False)"
                    )
                    await asyncio.gather(
                        _dose(),
                        self._notify_rd("acquire", **acq_ctx),
                    )
                    if saxs_bg_on:
                        await _saxs_blank()
                    if saxs_on:
                        await _saxs_acq()
                else:
                    await _dose()
                    if uvvis_bg_on:
                        await _blank()
                    if saxs_bg_on:
                        await _saxs_blank()
                    if saxs_on:
                        await _saxs_acq()

                if self.printer is not None and abs(work_z) > 1e-9:
                    self.printer.move_z(0.0, z_feed=self.Z_FEED, wait=True)

                await self._notify_rd("row_end", **row_ctx)

                if self._stop_evt.is_set():
                    break

        finally:
            try:
                alive = bool(getattr(self.MF, "connected", False))
                if alive:
                    try:
                        await self._set_valves_work(self.pumps)
                    except Exception as e:
                        print(f"[SCHEDULE] valves_work in finally skipped: {e!r}")
                    await self._stop_motors_safe(self.pumps)
                    if self.printer is not None and not self._emergency:
                        try:
                            self.printer.move_xy(0.0, 0.0, xy_feed=self.XY_FEED)
                        except Exception:
                            pass
                else:
                    print("[SCHEDULE] finally: MF not connected — skip valves/motors cleanup")
                try:
                    await self._notify_rd(
                        "schedule_end",
                        stopped=self._stop_evt.is_set(),
                        emergency=self._emergency,
                        idx=self.idx,
                    )
                except Exception as e:
                    print(f"[SCHEDULE] response_device schedule_end failed: {e}")
                print("[SCHEDULE] done")
            finally:
                # Do not revive status Modbus polls if the link already died —
                # that races reconnect and can keep COM locked on Windows.
                if status_paused and callable(pause_status):
                    if getattr(self.MF, "connected", False):
                        pause_status(False)
                    else:
                        print(
                            "[SCHEDULE] status poll left PAUSED (MF not connected) "
                            "— reconnect, then mf.pause_status_poll(False) or reopen window"
                        )


# =============================================================================
# RecipeGen — IHS (first) / Bayes (with results), CSV only
# =============================================================================

_ALLOWED_CONSTRAINT_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.+-*/()<>!= ")


def _safe_constraint_ast(expr: str, names: set[str]):
    """Parse constraint like 'A + B == 20' or 'A/(B*C) < 0.5' into a checker."""
    raw = str(expr).strip()
    if not raw:
        raise RecipeGenError("empty constraint")
    if any(ch not in _ALLOWED_CONSTRAINT_CHARS for ch in raw):
        raise RecipeGenError(f"constraint has forbidden characters: {raw!r}")
    # normalize equality
    py = raw.replace("==", "=")
    for op in (">=", "<=", "!=", ">", "<", "="):
        if op in py:
            left, right = py.split(op, 1)
            py_op = {"=": "==", ">=": ">=", "<=": "<=", "!=": "!=", ">": ">", "<": "<"}[op]
            break
    else:
        raise RecipeGenError(f"constraint needs a comparison: {raw!r}")

    def _rewrite(side: str) -> str:
        side = side.strip()
        # longest names first so PEG40 before PEG
        out = side
        for name in sorted(names, key=len, reverse=True):
            out = re.sub(rf"\b{re.escape(name)}\b", f"vals[{name!r}]", out)
        return out

    code = f"({_rewrite(left)}) {py_op} ({_rewrite(right)})"
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError as e:
        raise RecipeGenError(f"cannot parse constraint {raw!r}: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id != "vals":
            raise RecipeGenError(f"unknown name in constraint {raw!r}: {node.id}")
        if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)):
            if isinstance(node, ast.Subscript):
                continue
            if isinstance(node, ast.Call):
                raise RecipeGenError(f"functions not allowed in constraint: {raw!r}")
            if isinstance(node, ast.Attribute):
                raise RecipeGenError(f"attributes not allowed in constraint: {raw!r}")
    compiled = compile(tree, "<constraint>", "eval")

    def check(vals: dict) -> bool:
        return bool(eval(compiled, {"__builtins__": {}}, {"vals": vals}))

    sum_target = None
    if py_op == "==":
        try:
            right_val = float(right.strip())
            parts = [p.strip() for p in left.split("+")]
            if parts and all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) for p in parts):
                if all(p in names for p in parts):
                    sum_target = (parts, right_val)
        except ValueError:
            sum_target = None

    return raw, check, sum_target


class RecipeGen:
    """
    Generate schedule CSV rows (IHS if no results yet, Bayes if all_results.csv has data).

        gen = RecipeGen(
            reagents={"A": 0, "B": 1, "C": 2},
            bounds={"A": (0, 20), "B": (0, 20), "C": (0, 5)},
            constraints=["A + B + C == 20", "B > 3", "A / (B * C) < 0.5"],
            time=35,
            data_dir="bayes_runs",
        )
        sch = gen.next(n=10)                 # DataFrame ready for MF.run / runner.load
        gen.add_results("to_fill_000.csv")   # after you wrote result column — appends to all_results.csv
    """

    RESULTS_NAME = "all_results.csv"

    def __init__(
        self,
        reagents: dict[str, int],
        bounds: dict[str, tuple[float, float]],
        constraints: list[str] | None = None,
        time: float = 35.0,
        data_dir: str = "bayes_runs",
        default_n: int = 10,
        random_state: int = 0,
        minimize: bool = True,
    ):
        if not reagents:
            raise RecipeGenError("reagents is empty")
        self.reagents = dict(reagents)
        self.var_names = list(self.reagents.keys())
        for name in self.var_names:
            if name not in bounds:
                raise RecipeGenError(f"bounds missing for {name}")
        self.bounds = {k: (float(bounds[k][0]), float(bounds[k][1])) for k in self.var_names}
        self.time = float(time)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.default_n = int(default_n)
        self.random_state = int(random_state)
        self.minimize = bool(minimize)
        self._rng = np.random.default_rng(self.random_state)

        self._checks = []
        self._sum_eq = None  # (names, target) if one sum-equals over all vars
        for expr in constraints or []:
            raw, check, sum_target = _safe_constraint_ast(expr, set(self.var_names))
            self._checks.append((raw, check))
            if sum_target is not None:
                parts, target = sum_target
                if set(parts) == set(self.var_names) and self._sum_eq is None:
                    self._sum_eq = (parts, float(target))

        # pump columns present in schedule
        self.pump_indices = sorted(set(self.reagents.values()))
        if any(p < 0 for p in self.pump_indices):
            raise RecipeGenError("syringe indices must be >= 0")

    # ------------------------------------------------------------------
    # results store (one CSV)
    # ------------------------------------------------------------------

    @property
    def results_path(self) -> Path:
        return self.data_dir / self.RESULTS_NAME

    def _read_results(self) -> pd.DataFrame:
        if not self.results_path.exists():
            return pd.DataFrame(columns=self.var_names + ["time", "index", "result", "iter"])
        df = pd.read_csv(self.results_path)
        return df

    def add_results(self, path_or_df) -> pd.DataFrame:
        """
        Append measured results into all_results.csv.
        Input CSV/DataFrame must have reagent columns + 'result'
        (time/index/iter optional — filled if missing).
        """
        if isinstance(path_or_df, pd.DataFrame):
            df = path_or_df.copy()
        else:
            path = Path(path_or_df)
            if path.suffix.lower() != ".csv":
                raise RecipeGenError("results must be CSV")
            df = pd.read_csv(path)

        df.columns = [str(c).strip() for c in df.columns]
        for name in self.var_names:
            if name not in df.columns:
                raise RecipeGenError(f"results missing column {name!r}")
        if "result" not in df.columns:
            raise RecipeGenError("results missing column 'result'")

        old = self._read_results()
        next_iter = 0 if old.empty or "iter" not in old.columns else int(old["iter"].max()) + 1
        start_index = 0
        if not old.empty and "index" in old.columns and old["index"].notna().any():
            start_index = int(pd.to_numeric(old["index"], errors="coerce").max()) + 1

        rows = []
        for i, row in df.iterrows():
            item = {name: float(row[name]) for name in self.var_names}
            item["time"] = float(row["time"]) if "time" in df.columns and pd.notna(row.get("time")) else self.time
            if "index" in df.columns and pd.notna(row.get("index")):
                item["index"] = int(row["index"])
            else:
                item["index"] = start_index + len(rows)
            item["result"] = float(row["result"])
            item["iter"] = int(row["iter"]) if "iter" in df.columns and pd.notna(row.get("iter")) else next_iter
            if not math.isfinite(item["result"]):
                raise RecipeGenError(f"row {i}: result is not a number")
            rows.append(item)

        add = pd.DataFrame(rows)
        out = pd.concat([old, add], ignore_index=True) if not old.empty else add
        out.to_csv(self.results_path, index=False)
        print(f"[RecipeGen] appended {len(add)} rows -> {self.results_path} (total {len(out)})")
        return out

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------

    def _bounds_array(self):
        low = np.array([self.bounds[n][0] for n in self.var_names], float)
        high = np.array([self.bounds[n][1] for n in self.var_names], float)
        return low, high

    def _vals_dict(self, x) -> dict:
        return {name: float(v) for name, v in zip(self.var_names, x)}

    def _ok(self, x) -> bool:
        low, high = self._bounds_array()
        x = np.asarray(x, float)
        if np.any(x < low - 1e-9) or np.any(x > high + 1e-9):
            return False
        vals = self._vals_dict(x)
        for raw, check in self._checks:
            try:
                if not check(vals):
                    return False
            except Exception:
                return False
        return True

    def _project_sum(self, x):
        x = np.asarray(x, float).copy()
        low, high = self._bounds_array()
        x = np.clip(x, low, high)
        if self._sum_eq is None:
            return x
        target = self._sum_eq[1]
        for _ in range(24):
            s = float(x.sum())
            if s <= 0:
                x = (low + high) / 2.0
                s = float(x.sum())
            x *= target / s
            x = np.clip(x, low, high)
            if abs(float(x.sum()) - target) < 1e-6:
                break
        return x

    def _make_feasible(self, x, max_tries=80):
        x = self._project_sum(x)
        if self._ok(x):
            return x
        low, high = self._bounds_array()
        for _ in range(max_tries):
            cand = self._project_sum(self._rng.uniform(low, high))
            if self._ok(cand):
                return cand
        raise RecipeGenError(
            "cannot sample a point that satisfies bounds+constraints; "
            "check constraints"
        )

    def _ihs(
        self,
        n: int,
        *,
        exclude: set[tuple[float, ...]] | None = None,
    ) -> np.ndarray:
        """
        Build ``n`` unique chemistry-feasible Latin-hypercube samples.

        ``exclude`` — already-measured recipes (rounded 6 dp). Critical on resume:
        a fresh LHS with the same seed would otherwise replay the design prefix.
        Seed is scrambled by ``len(exclude)`` so top-up batches are not the same
        prefix as the initial warm-start.
        """
        need = int(n)
        if need <= 0:
            return np.zeros((0, len(self.var_names)), float)

        low, high = self._bounds_array()
        d = len(self.var_names)
        seen: set[tuple[float, ...]] = set(exclude or ())
        n_excl = len(seen)
        # New batch ≠ replay of seed=random_state prefix when topping up after resume.
        seed = int(self.random_state) + 100003 * n_excl + 17 * need
        rng = np.random.default_rng(seed)
        out: list[np.ndarray] = []
        tries = 0
        max_tries = max(80, need * 8)
        while len(out) < need and tries < max_tries:
            tries += 1
            batch = max(need * 8, 64)
            u = _latin_hypercube(batch, d, rng)
            raw = low + u * (high - low)
            for row in raw:
                x = self._make_feasible(row)
                key = tuple(np.round(x, 6))
                if key in seen:
                    continue
                seen.add(key)
                out.append(np.asarray(x, float))
                if len(out) >= need:
                    break
        if len(out) < need:
            raise RecipeGenError(
                f"IHS: only got {len(out)}/{need} unique feasible points "
                f"(excluded={n_excl}). Chemistry space may be exhausted — "
                f"lower n_init or relax ChemistrySpec."
            )
        return np.asarray(out[:need], float)

    @staticmethod
    def _dedupe_xy_keep_first(X: np.ndarray, y: np.ndarray, *, ndigits: int = 6):
        """Drop recipe replays for GP training: keep the first y for each unique x."""
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if len(X) == 0:
            return X, y
        keys = np.round(X, ndigits)
        _, idx = np.unique(keys, axis=0, return_index=True)
        idx = np.sort(idx)  # preserve chronological order
        return X[idx], y[idx]

    def _bayes(self, n: int, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """EI on a pure-numpy RBF GP (no scipy/sklearn — those hard-crash here)."""
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if X.ndim != 2 or len(X) < 2:
            raise RecipeGenError("Bayes needs ≥2 observations")

        n_raw = len(X)
        X, y = self._dedupe_xy_keep_first(X, y)
        if len(X) < n_raw:
            print(
                f"[RecipeGen] Bayes train: dropped {n_raw - len(X)} replay(s), "
                f"using {len(X)} unique recipes (first measure each)"
            )
        if len(X) < 2:
            raise RecipeGenError("Bayes needs ≥2 unique observations after replay drop")

        low, high = self._bounds_array()
        seen = {tuple(np.round(x, 6)) for x in X}
        y_best = float(np.min(y) if self.minimize else np.max(y))

        # column-scale to ~[0,1] for a stable length-scale
        span = np.maximum(high - low, 1e-6)
        ls = 0.35
        jitter = 1e-2
        var = 1.0

        def _scale(A: np.ndarray) -> np.ndarray:
            return (A - low) / span

        def _rbf(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1) / (ls * ls)
            return var * np.exp(-0.5 * d2)

        def _fit_predict(X_train: np.ndarray, y_train: np.ndarray, C: np.ndarray):
            ym = float(y_train.mean())
            ys = float(y_train.std())
            if ys < 1e-12:
                ys = 1.0
            yt = (y_train - ym) / ys
            Xn = _scale(X_train)
            Cn = _scale(C)
            K = _rbf(Xn, Xn) + jitter * np.eye(len(Xn))
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yt))
            Ks = _rbf(Cn, Xn)
            mu = Ks @ alpha
            v = np.maximum(1.0 - np.sum(np.linalg.solve(L, Ks.T).T ** 2, axis=1), 1e-12)
            std = np.sqrt(v)
            # back to raw y scale for EI vs y_best
            return mu * ys + ym, std * ys

        def _novel_random(seen_keys: set) -> np.ndarray:
            for _ in range(5000):
                cand = self._make_feasible(self._rng.uniform(low, high))
                key = tuple(np.round(cand, 6))
                if key not in seen_keys:
                    return cand
            # space exhausted — return a feasible point anyway
            return self._make_feasible(self._rng.uniform(low, high))

        X_train, y_train = X.copy(), y.copy()
        out: list[np.ndarray] = []
        for _ in range(int(n)):
            cands_raw = self._rng.uniform(low, high, size=(4000, len(self.var_names)))
            cands = np.vstack([self._make_feasible(c) for c in cands_raw])
            mu, std = _fit_predict(X_train, y_train, cands)
            std = np.maximum(std, 1e-9)
            if self.minimize:
                z = (y_best - mu) / std
                ei = (y_best - mu) * _norm_cdf(z) + std * _norm_pdf(z)
            else:
                z = (mu - y_best) / std
                ei = (mu - y_best) * _norm_cdf(z) + std * _norm_pdf(z)
            picked = None
            for i in np.argsort(ei)[::-1]:
                key = tuple(np.round(cands[i], 6))
                if key not in seen:
                    picked = cands[i]
                    seen.add(key)
                    break
            if picked is None:
                picked = _novel_random(seen)
                seen.add(tuple(np.round(picked, 6)))
            out.append(np.asarray(picked, float))
            X_train = np.vstack([X_train, picked])
            y_train = np.append(y_train, y_best)
        return np.asarray(out, float)

    def results_compatible(self, df: pd.DataFrame | None = None) -> bool:
        """True if all_results.csv columns match current reagent names."""
        if df is None:
            df = self._read_results()
        if df is None or df.empty:
            return True
        if "result" not in df.columns:
            return False
        return all(name in df.columns for name in self.var_names)

    def _xy_from_results(self, df: pd.DataFrame, *, drop_replays: bool = True):
        if df.empty or "result" not in df.columns:
            return None, None
        missing = [n for n in self.var_names if n not in df.columns]
        if missing:
            print(
                f"[RecipeGen] results CSV columns {list(df.columns)} "
                f"do not match reagents {self.var_names} (missing {missing}) — ignore file"
            )
            return None, None
        X = df[self.var_names].astype(float).to_numpy()
        y = df["result"].astype(float).to_numpy()
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X, y = X[mask], y[mask]
        if len(y) == 0:
            return None, None
        if drop_replays:
            X, y = self._dedupe_xy_keep_first(X, y)
        return X, y

    def _to_schedule(self, X: np.ndarray, start_index: int) -> pd.DataFrame:
        rows = []
        idx = int(start_index)
        for x in X:
            speeds = {str(p): 0.0 for p in self.pump_indices}
            for name, val in zip(self.var_names, x):
                speeds[str(self.reagents[name])] = float(val)
            row = {**speeds, "time": self.time, "index": idx}
            # also keep reagent names for to_fill convenience
            for name, val in zip(self.var_names, x):
                row[name] = float(val)
            rows.append(row)
            idx += 1
        return pd.DataFrame(rows)

    def _add_drains(self, df: pd.DataFrame, first_drain=20.0, short_drain=15.0, drain_index=1) -> pd.DataFrame:
        """Insert drain rows (zeros on pumps) before recipes — optional convenience."""
        pump_cols = [str(p) for p in self.pump_indices]
        out_rows = []
        records = df.to_dict(orient="records")
        if not records:
            return df
        first = records[0]
        drain0 = {c: 0.0 for c in pump_cols}
        for name in self.var_names:
            drain0[name] = 0.0
        drain0["time"] = float(first_drain)
        drain0["index"] = int(drain_index)
        out_rows.append(drain0)
        out_rows.append(first)
        for row in records[1:]:
            short = {c: 0.0 for c in pump_cols}
            for name in self.var_names:
                short[name] = 0.0
            short["time"] = float(short_drain)
            short["index"] = int(drain_index)
            out_rows.append(short)
            out_rows.append(row)
        return pd.DataFrame(out_rows)

    def next(
        self,
        n: int | None = None,
        *,
        drains: bool = False,
        first_drain_time: float = 20.0,
        short_drain_time: float = 15.0,
        drain_index: int = 1,
        start_index: int | None = None,
    ) -> pd.DataFrame:
        """
        Propose next recipes as a schedule DataFrame (and write CSV into data_dir).
        No results yet -> IHS; with all_results.csv -> Bayes.
        Also writes to_fill_XXX.csv (same rows + empty result) for hand measurements.
        """
        n = int(n or self.default_n)
        results = self._read_results()
        X, y = self._xy_from_results(results)
        if X is None:
            mode = "IHS"
            samples = self._ihs(n)
            iter_id = 0
        else:
            mode = "Bayes"
            samples = self._bayes(n, X, y)
            iter_id = 0 if results.empty or "iter" not in results.columns else int(results["iter"].max()) + 1

        if start_index is None:
            if not results.empty and "index" in results.columns and results["index"].notna().any():
                start_index = int(pd.to_numeric(results["index"], errors="coerce").max()) + 1
            else:
                start_index = 0

        full = self._to_schedule(samples, start_index=start_index)
        if drains:
            full = self._add_drains(
                full,
                first_drain=first_drain_time,
                short_drain=short_drain_time,
                drain_index=drain_index,
            )

        # schedule-only columns for MF.run
        sch_cols = [str(p) for p in self.pump_indices] + ["time", "index"]
        sch = full[sch_cols].copy()

        recipes_path = self.data_dir / f"recipes_{iter_id:03d}.csv"
        fill_path = self.data_dir / f"to_fill_{iter_id:03d}.csv"
        sch.to_csv(recipes_path, index=False)
        fill = full.copy()
        fill["result"] = np.nan
        fill["iter"] = iter_id
        fill.to_csv(fill_path, index=False)
        print(
            f"[RecipeGen] {mode}: {len(sch)} rows -> {recipes_path.name}; "
            f"fill template -> {fill_path.name}"
        )
        return sch


# ============================================================================
# UV–Vis campaign (IHS warm-start + Bayesian active learning)
# Implementation lives in uvvis_campaign.py / tmpBO_process.py; re-exported here
# so notebooks can `from helper import UvVisCampaign` like RecipeGen.
# ============================================================================

try:
    from uvvis_campaign import (  # noqa: E402
        UvVisCampaign,
        UvVisConfig,
        free_to_flows,
        free_to_relative,
        generate_ihs_relative,
        load_chemixtry_designs,
        parse_chemixtry_designs,
    )
except ImportError as _uvvis_exc:  # optional until files are synced next to helper
    UvVisCampaign = None  # type: ignore
    UvVisConfig = None  # type: ignore
    free_to_flows = None  # type: ignore
    free_to_relative = None  # type: ignore
    generate_ihs_relative = None  # type: ignore
    load_chemixtry_designs = None  # type: ignore
    parse_chemixtry_designs = None  # type: ignore

    def _uvvis_missing(*_a, **_k):  # type: ignore
        raise ImportError(
            f"UvVisCampaign unavailable ({_uvvis_exc}). "
            "Place uvvis_campaign.py and tmpBO_process.py next to helper.py."
        ) from _uvvis_exc

    class UvVisCampaign:  # type: ignore
        def __init__(self, *a, **k):
            _uvvis_missing()
