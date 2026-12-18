# -*- coding: utf-8 -*-
"""Lab layer: flexible point protocol → schedule → MF.run → spectrum paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .ports import (
    HeadPorts,
    is_multihead_mapping,
    speeds_to_row,
)


def _as_flows(
    flows: Mapping[Any, float] | None = None,
    *,
    pump: Any | None = None,
    speed: float | None = None,
) -> dict[Any, float]:
    """
    Build flow map from either ``flows={...}`` or ``pump=…, speed=…``.

    Keys may be int channel, ``\"W1\"`` name, ``\"A5\"``, or ``(\"B\", 4)``.
    """
    if flows is not None:
        return {k: float(spd) for k, spd in flows.items()}
    if pump is None or speed is None:
        raise ValueError("укажи либо flows={насос/имя: скорость, ...}, либо pump=… и speed=…")
    return {pump: float(speed)}


@dataclass(frozen=True)
class LabStage:
    """
    Один шаг протокола точки.

    Внутри: flows / dwell / blank / synth / acquire.
    Снаружи удобнее фабрики: wash / wait / blank / synthesis / measure.
    """

    kind: str
    time_s: float = 0.0
    flows: Mapping[Any, float] = field(default_factory=dict)  # насос/имя → скорость

    # --- понятные имена ---

    @staticmethod
    def wash(
        seconds: float,
        *,
        pump: Any | None = None,
        speed: float | None = None,
        flows: Mapping[Any, float] | None = None,
    ) -> "LabStage":
        """
        Промывка ``seconds`` секунд.

        Один насос::
            wash(20, pump=7, speed=8)

        Несколько насосов (в т.ч. с двух голов по именам)::
            wash(20, flows={7: 8, 3: 4})
            wash(30, flows={\"W1\": 20, \"W2\": 20, \"W3\": 40})
        """
        return LabStage(
            kind="flows",
            time_s=float(seconds),
            flows=_as_flows(flows, pump=pump, speed=speed),
        )

    @staticmethod
    def wait(seconds: float) -> "LabStage":
        """Пауза: все насосы 0."""
        return LabStage(kind="dwell", time_s=float(seconds))

    @staticmethod
    def blank() -> "LabStage":
        """Снять solvent blank (после предыдущей стадии)."""
        return LabStage(kind="blank", time_s=0.0)

    @staticmethod
    def synthesis(seconds: float = 60.0) -> "LabStage":
        """Точка синтеза: скорости реагентов подставит optimizer."""
        return LabStage(kind="synth", time_s=float(seconds))

    @staticmethod
    def measure() -> "LabStage":
        """Съёмка UV–Vis спектра образца."""
        return LabStage(kind="acquire", time_s=0.0)

    # --- старые алиасы (не ломаем тесты/код) ---

    @staticmethod
    def flows_step(flows: Mapping[int, float], time_s: float) -> "LabStage":
        return LabStage.wash(time_s, flows=flows)

    @staticmethod
    def dwell(time_s: float) -> "LabStage":
        return LabStage.wait(time_s)

    @staticmethod
    def synth(time_s: float = 60.0) -> "LabStage":
        return LabStage.synthesis(time_s)

    @staticmethod
    def acquire() -> "LabStage":
        return LabStage.measure()


# Короткие имена для ноутбука: from closed_loop import wash, wait, blank, ...
def wash(
    seconds: float,
    *,
    pump: Any | None = None,
    speed: float | None = None,
    flows: Mapping[Any, float] | None = None,
) -> LabStage:
    return LabStage.wash(seconds, pump=pump, speed=speed, flows=flows)


def wait(seconds: float) -> LabStage:
    return LabStage.wait(seconds)


def blank() -> LabStage:
    return LabStage.blank()


def synthesis(seconds: float = 60.0) -> LabStage:
    return LabStage.synthesis(seconds)


def measure() -> LabStage:
    return LabStage.measure()


def default_stages(
    *,
    wash_before: Mapping[int, float] | None = None,
    wash_before_s: float = 20.0,
    wash_after: Mapping[int, float] | None = None,
    wash_after_s: float = 40.0,
    synth_time_s: float = 60.0,
    water_flush_s: float = 5.0,
    settle_s: float = 30.0,
) -> list[LabStage]:
    """Классический протокол, если stages не заданы вручную."""
    wb = dict(wash_before) if wash_before is not None else {7: 8.0}
    wa = dict(wash_after) if wash_after is not None else {7: 10.0}
    # blank = solvent background после промывки (не dark!)
    stages = [
        wash(wash_before_s, flows=wb),
        blank(),
        synthesis(synth_time_s),
    ]
    if water_flush_s > 0:
        stages.append(wait(water_flush_s))
    if settle_s > 0:
        stages.append(wait(settle_s))
    stages.append(measure())
    if wash_after_s > 0:
        stages.append(wash(wash_after_s, flows=wa))
    return stages


@dataclass
class LabConfig:
    """
    Fluidics around one synthesis + UV–Vis point.

    Multi-head (рекомендуется)::

        ports = {\"Ag\": (\"A\", 0), \"KOH\": (\"B\", 0), \"W1\": (\"B\", 0), ...}
        # reagents / head_roles / n_channels — из ports, если не заданы
        wash(30, flows={\"W1\": 20, \"W3\": 40})

    Буквы голов ``A``/``B`` — **только** в ``ports``.
    Legacy single-head: ``reagents={\"Ag\": 0, \"ASC\": 1}`` без ``ports``.
    """

    reagents: Any = None  # None → list(ports); or Sequence[str] / legacy dict
    stages: Sequence[LabStage] | None = None
    # Physical wiring name → (head, channel). Only place for A/B letters.
    ports: Mapping[str, Any] | None = None
    default_head: str = "A"
    head_roles: tuple[str, ...] | None = None  # None → from ports
    n_channels: int | None = None  # None → max channel in ports + 1
    # --- legacy single-wash knobs (used only when stages is None) ---
    wash_pump: int = 7
    wash_speed: float = 8.0
    wash_before_s: float = 20.0
    wash_after_s: float = 40.0
    synth_time_s: float = 60.0
    water_flush_s: float = 5.0
    settle_s: float = 30.0
    scans_dir: str = "scans"
    file_pattern: str = "exp_{n:03d}.txt"
    # Measure routing: ocean (default UV) | pilatus (SAXS) | both
    measure_mode: str = "ocean"
    saxs_dir: str | None = None  # None → scans_dir
    saxs_file_pattern: str = "exp_{n:03d}.tif"
    dual_order: tuple[str, ...] = ("ocean", "pilatus")
    dual_settle_s: float = 0.5
    # Which path becomes PointResult.sample_path when measure_mode=both
    primary_measure: str = "ocean"
    extra_pumps: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    # ScheduleRunner refill speed (µL/s). 100 is safe; 750 overloaded MF.
    fill_speed: float = 100.0

    def __post_init__(self) -> None:
        from .ports import normalize_port

        if self.reagents is None:
            if not self.ports:
                raise ValueError(
                    "LabConfig: задай ports={имя: (голова, канал)} "
                    "или reagents=..."
                )
            self.reagents = list(self.ports.keys())

        if self.ports:
            heads: list[str] = []
            max_ch = -1
            for v in self.ports.values():
                try:
                    h, ch = normalize_port(v, default_head=self.default_head)
                except (TypeError, ValueError):
                    continue
                if h not in heads:
                    heads.append(h)
                max_ch = max(max_ch, int(ch))
            if self.head_roles is None:
                self.head_roles = tuple(heads) if heads else (self.default_head,)
            if self.n_channels is None:
                self.n_channels = max(max_ch + 1, 1) if max_ch >= 0 else 8
        else:
            if self.head_roles is None:
                self.head_roles = (self.default_head,)
            if self.n_channels is None:
                self.n_channels = 8

        self.head_roles = tuple(self.head_roles)
        self.n_channels = int(self.n_channels)

    def resolved_stages(self) -> list[LabStage]:
        if self.stages is not None:
            return list(self.stages)
        return default_stages(
            wash_before={int(self.wash_pump): float(self.wash_speed)},
            wash_before_s=self.wash_before_s,
            wash_after={int(self.wash_pump): float(self.wash_speed)},
            wash_after_s=self.wash_after_s,
            synth_time_s=self.synth_time_s,
            water_flush_s=self.water_flush_s,
            settle_s=self.settle_s,
        )

    def reagent_names(self) -> list[str]:
        if isinstance(self.reagents, Mapping):
            return [str(k) for k in self.reagents.keys()]
        return [str(x) for x in self.reagents]

    def head_ports(self) -> HeadPorts:
        """
        Wiring table. Prefer ``ports=``.

        Fallback: legacy ``reagents={name: pump_int}`` → all on ``default_head``.
        """
        if self.ports:
            return HeadPorts.from_mapping(self.ports, default_head=self.default_head)
        if isinstance(self.reagents, Mapping) and not is_multihead_mapping(self.reagents):
            # legacy single-head name→int
            return HeadPorts.from_mapping(self.reagents, default_head=self.default_head)
        if isinstance(self.reagents, Mapping) and is_multihead_mapping(self.reagents):
            # transitional: reagents still carried (head, ch) — accept but discourage
            return HeadPorts.from_mapping(self.reagents, default_head=self.default_head)
        raise ValueError(
            "LabConfig: задай ports={имя: (голова, канал), ...} "
            "или legacy reagents={имя: насос_int}"
        )

    def multihead(self) -> bool:
        return bool(self.ports) and is_multihead_mapping(self.ports)

    def pump_columns(self) -> list[int]:
        """Legacy single-head pump index columns."""
        if self.multihead():
            return list(range(int(self.n_channels)))
        cols: set[int] = set(int(p) for p in self.extra_pumps)
        hp = self.head_ports()
        for _name, (_h, ch) in hp.mapping.items():
            cols.add(int(ch))
        for st in self.resolved_stages():
            for p in st.flows.keys():
                if isinstance(p, (int, float)) and not isinstance(p, bool):
                    cols.add(int(p))
        return sorted(cols)


@dataclass
class PointResult:
    n: int
    x: dict[str, float]
    sample_path: str
    background_path: str
    schedule: pd.DataFrame
    tube_index: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class LabExecutor:
    """
    Builds one-point schedule from ``LabConfig.stages`` and runs it.

    Single-head: pass ``mf=...`` (legacy).
    Multi-head: pass ``heads=MFHeads(...)``; reagents/ports use (head, ch).
    Nonzero flows on both heads ⇒ parallel Start (one printer / one Ocean).
    """

    def __init__(
        self,
        mf=None,
        *,
        config: LabConfig,
        heads=None,
        printer=None,
        dry_run: bool = False,
        spectrum_factory: Callable[[Path], None] | None = None,
        primary_head: str | None = None,
    ):
        self.mf = mf
        self.heads = heads
        self.config = config
        self.printer = printer
        self.dry_run = bool(dry_run)
        self.spectrum_factory = spectrum_factory
        self.primary_head = str(
            primary_head or config.default_head or "A"
        ).upper()
        self._n = 0
        self._point_busy = False  # True while run_one holds hardware
        self._active_campaign = None  # ClosedLoopCampaign that last called start()
        from .syringe_budget import SyringeBudget

        self.syringe_budget = SyringeBudget()
        self.syringe_budget.set_ports(
            getattr(config, "ports", None), default_head=str(config.default_head or "A")
        )
        # Multi-head: expose primary as lab.mf so campaign preflight / Ocean attach work.
        if self.mf is None and self.heads is not None:
            role = self.primary_head
            if role in self.heads:
                self.mf = self.heads[role]
            else:
                roles = list(getattr(self.heads, "roles", []) or [])
                if roles:
                    self.mf = self.heads[roles[0]]
        if self.mf is None and self.heads is None and not self.dry_run:
            raise ValueError("LabExecutor needs mf=... or heads=...")

    def reset_counter(self, n: int = 0) -> None:
        self._n = int(n)

    def sample_paths_for(
        self, n: int, *, meta: Mapping[str, Any] | None = None
    ) -> tuple[str, str]:
        """
        Spectrum paths under ``scans_dir``.

        If ``meta["_bayes_round"]`` is set (Aligned-PCA), name matches handoff:
        ``Bayes{N}_Absorbance__0__{N:06d}.txt`` so the file lands on ``C:\\share``
        and re-enters the training glob.
        """
        cfg = self.config
        bid = None
        if meta is not None and "_bayes_round" in meta:
            try:
                bid = int(float(meta["_bayes_round"]))
            except (TypeError, ValueError):
                bid = None
        if bid is not None and bid > 0:
            name = f"Bayes{bid}_Absorbance__0__{bid:06d}.txt"
        else:
            name = cfg.file_pattern.format(n=n)
        sample = str(Path(cfg.scans_dir) / name)
        root, ext = Path(sample).stem, Path(sample).suffix or ".txt"
        background = str(Path(cfg.scans_dir) / f"{root}_background{ext}")
        return sample, background

    def saxs_path_for(self, n: int) -> str:
        cfg = self.config
        root = Path(cfg.saxs_dir) if cfg.saxs_dir else Path(cfg.scans_dir)
        return str(root / cfg.saxs_file_pattern.format(n=n))

    def saxs_background_path_for(self, n: int) -> str:
        """Per-point SAXS background TIFF next to the sample image."""
        sample = Path(self.saxs_path_for(n))
        return str(sample.with_name(f"{sample.stem}_background{sample.suffix or '.tif'}"))

    @staticmethod
    def _norm_measure_mode(mode: str | None) -> str:
        m = str(mode or "ocean").strip().lower()
        aliases = {
            "uv": "ocean",
            "uvvis": "ocean",
            "uv-vis": "ocean",
            "saxs": "pilatus",
            "xray": "pilatus",
            "dual": "both",
        }
        m = aliases.get(m, m)
        if m not in ("ocean", "pilatus", "both"):
            raise ValueError(
                f"measure_mode must be ocean|pilatus|both, got {mode!r}"
            )
        return m

    def _use_multihead(self) -> bool:
        return self.heads is not None and (
            self.config.multihead() or len(getattr(self.heads, "roles", []) or []) > 1
        )

    def build_schedule(
        self,
        flows: Mapping[str, float],
        *,
        n: int,
        tube_index: int | None = None,
        synth_time_s: float | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        cfg = self.config
        mode = self._norm_measure_mode(cfg.measure_mode)
        sample, _bg = self.sample_paths_for(n, meta=meta)
        saxs = self.saxs_path_for(n)
        stages = cfg.resolved_stages()
        hp = cfg.head_ports()
        multi = self._use_multihead() or cfg.multihead()
        heads = list(cfg.head_roles) if multi else [cfg.default_head]

        def _empty_row() -> dict[str, Any]:
            if multi:
                base = speeds_to_row({}, heads=heads, n_channels=cfg.n_channels)
            else:
                base = {str(p): 0.0 for p in cfg.pump_columns()}
            return base | {
                "time": 0.0,
                "index": np.nan,
                "uvvis": 0,
                "uvvis_file": "",
                "uvvis_bg": 0,
                "saxs": 0,
                "saxs_file": "",
                "saxs_bg": 0,
            }

        def _append_acquire_rows(target: list[dict[str, Any]]) -> None:
            if mode == "both":
                fixed: list[str] = []
                for item in cfg.dual_order:
                    try:
                        k = self._norm_measure_mode(item)
                    except ValueError:
                        continue
                    if k in ("ocean", "pilatus") and k not in fixed:
                        fixed.append(k)
                if not fixed:
                    fixed = ["ocean", "pilatus"]
            else:
                fixed = [mode]
            for i, kind in enumerate(fixed):
                if i > 0 and float(cfg.dual_settle_s) > 0:
                    dwell = _empty_row()
                    dwell["time"] = float(cfg.dual_settle_s)
                    target.append(dwell)
                r = _empty_row()
                r["time"] = 0.0
                if kind == "ocean":
                    r["uvvis"] = 1
                    r["uvvis_file"] = sample
                else:
                    r["saxs"] = 1
                    r["saxs_file"] = saxs
                target.append(r)

        rows: list[dict[str, Any]] = []
        for st in stages:
            kind = str(st.kind).lower().strip()
            r = _empty_row()
            if kind == "flows":
                if multi:
                    by_head = hp.expand_flows(st.flows)
                    r.update(
                        speeds_to_row(
                            by_head, heads=heads, n_channels=cfg.n_channels
                        )
                    )
                else:
                    # legacy: int keys only (or names resolving to default head)
                    by_head = hp.expand_flows(st.flows)
                    for _h, chmap in by_head.items():
                        for ch, spd in chmap.items():
                            r[str(int(ch))] = float(spd)
                r["time"] = float(st.time_s)
                rows.append(r)
            elif kind == "dwell":
                r["time"] = float(st.time_s)
                rows.append(r)
            elif kind == "blank":
                # Per-point backgrounds: Ocean solvent blank and/or SAXS empty-beam.
                r["time"] = 0.0
                if mode in ("ocean", "both"):
                    r["uvvis_bg"] = 1
                    r["uvvis_file"] = sample
                if mode in ("pilatus", "both"):
                    r["saxs_bg"] = 1
                    r["saxs_file"] = self.saxs_background_path_for(n)
                if int(r.get("uvvis_bg") or 0) or int(r.get("saxs_bg") or 0):
                    rows.append(r)
            elif kind == "synth":
                names = [
                    n for n in cfg.reagent_names() if not str(n).startswith("_")
                ]
                synth_flows = {name: float(flows.get(name, 0.0)) for name in names}
                if multi:
                    by_head = hp.expand_flows(synth_flows)
                    r.update(
                        speeds_to_row(
                            by_head, heads=heads, n_channels=cfg.n_channels
                        )
                    )
                else:
                    for name in names:
                        _h, ch = hp.get(name)
                        r[str(int(ch))] = float(flows.get(name, 0.0))
                r["time"] = float(
                    synth_time_s if synth_time_s is not None else st.time_s
                )
                if tube_index is not None:
                    r["index"] = int(tube_index)
                rows.append(r)
            elif kind == "acquire":
                _append_acquire_rows(rows)
            else:
                raise ValueError(
                    f"unknown LabStage.kind={st.kind!r}; "
                    "use flows/dwell/blank/synth/acquire"
                )

        if not any(s.kind == "synth" for s in stages):
            raise ValueError("protocol must contain a synth stage")
        if not any(s.kind == "acquire" for s in stages):
            raise ValueError("protocol must contain an acquire stage")
        return pd.DataFrame(rows)

    def _primary_mf(self):
        if self.heads is not None:
            role = self.primary_head
            if role in self.heads:
                return self.heads[role]
            roles = list(self.heads.roles)
            if not roles:
                raise RuntimeError("MFHeads has no enrolled heads")
            return self.heads[roles[0]]
        return self.mf

    def _pilatus_last_path(self) -> str | None:
        """Path of the last Pilatus TIFF (archive / NFS / Tango-pulled)."""
        cands: list[Any] = []
        if self.heads is not None:
            det = getattr(self.heads, "_pilatus", None)
            if det is not None:
                cands.append(det)
            for role in list(getattr(self.heads, "roles", []) or []):
                try:
                    mf = self.heads[role]
                except Exception:
                    continue
                for d in list(getattr(mf, "response_devices", None) or []):
                    cands.append(d)
        for d in cands:
            kind = str(getattr(d, "device_kind", "") or "").lower()
            name = type(d).__name__.lower()
            if kind != "pilatus" and "pilatus" not in name:
                continue
            for attr in ("last_path", "last_archive_path", "last_nfs_path"):
                p = getattr(d, attr, None)
                if p and Path(str(p)).is_file():
                    return str(Path(str(p)).resolve())
        return None

    async def run_one(
        self,
        x: Mapping[str, float],
        *,
        tube_index: int | None = None,
    ) -> PointResult:
        if self._point_busy:
            raise RuntimeError(
                "lab.run_one: уже идёт точка (два camp.start / перезапуск B2?). "
                "Сначала camp.stop() на живом объекте, потом один start."
            )
        self._point_busy = True
        try:
            return await self._run_one_impl(x, tube_index=tube_index)
        finally:
            self._point_busy = False

    async def _run_one_impl(
        self,
        x: Mapping[str, float],
        *,
        tube_index: int | None = None,
    ) -> PointResult:
        self._n += 1
        n = self._n
        cfg = self.config

        flows = {k: float(v) for k, v in x.items() if not str(k).startswith("_")}
        if tube_index is None and "_tube_index" in x:
            tube_index = int(x["_tube_index"])
        synth_time = float(x["_synth_time"]) if "_synth_time" in x else None

        mode = self._norm_measure_mode(cfg.measure_mode)
        sample, background = self.sample_paths_for(n, meta=x)
        saxs = self.saxs_path_for(n)
        saxs_bg = self.saxs_background_path_for(n)
        sch = self.build_schedule(
            flows, n=n, tube_index=tube_index, synth_time_s=synth_time, meta=x
        )
        Path(cfg.scans_dir).mkdir(parents=True, exist_ok=True)
        if mode in ("pilatus", "both"):
            Path(saxs).parent.mkdir(parents=True, exist_ok=True)

        multi = self._use_multihead() or (
            self.heads is not None and any(
                str(c)[:1].isalpha() and str(c)[1:].isdigit()
                for c in sch.columns
            )
        )

        if self.dry_run:
            if mode in ("ocean", "both"):
                self._write_dry_spectrum(Path(sample), x)
                self._write_dry_spectrum(Path(background), x, kind="BACKGROUND")
            if mode in ("pilatus", "both"):
                self._write_dry_saxs(Path(saxs_bg), x)
                self._write_dry_saxs(Path(saxs), x)
        else:
            primary = self._primary_mf()
            if primary is None:
                raise RuntimeError("LabExecutor: no mf/heads to run")
            if mode in ("ocean", "both"):
                for dev in list(getattr(primary, "response_devices", None) or []):
                    if type(dev).__name__ == "OceanSpectrometer" and getattr(dev, "dark", None) is None:
                        raise RuntimeError(
                            "Ocean dark missing before run — "
                            "await signal_calibrate('dark') first"
                        )
            if multi:
                if self.heads is None:
                    raise RuntimeError(
                        "multi-head LabConfig needs LabExecutor(heads=MFHeads(...))"
                    )
                # Attach stock budget so fill/dose respect remaining mL.
                try:
                    self.heads.syringe_budget = self.syringe_budget
                    self.heads._syringe_budget = self.syringe_budget
                except Exception:
                    pass
                await self.heads.run_multihead_schedule(
                    sch,
                    printer=self.printer,
                    fill_speed=float(cfg.fill_speed),
                    primary=self.primary_head,
                    n_channels=int(cfg.n_channels),
                    syringe_budget=self.syringe_budget,
                )
            else:
                # Single-head: stash budget on MF for ScheduleRunner created inside run()
                try:
                    primary._syringe_budget = self.syringe_budget
                    primary.syringe_budget = self.syringe_budget
                except Exception:
                    pass
                await primary.run(
                    sch,
                    printer=self.printer,
                    background=False,
                    fill_speed=float(cfg.fill_speed),
                )

        primary_src = self._norm_measure_mode(
            getattr(cfg, "primary_measure", None) or "ocean"
        )
        if mode == "pilatus":
            primary_path = saxs
            bg_path = saxs_bg
        elif mode == "both" and primary_src == "pilatus":
            primary_path = saxs
            bg_path = saxs_bg
        else:
            primary_path = sample
            bg_path = background if mode in ("ocean", "both") else ""

        # Prefer the real path Pilatus just wrote/archived (NFS or Tango fallback).
        # Lab schedule paths under scans/saxs_prescribed are targets; detector
        # itself saves under /lima_data on the beamline host.
        pilatus_last = self._pilatus_last_path()
        if mode in ("pilatus", "both") and pilatus_last and Path(pilatus_last).is_file():
            if mode == "pilatus" or primary_src == "pilatus":
                primary_path = pilatus_last
            saxs = pilatus_last
        if mode in ("pilatus", "both") and Path(saxs_bg).is_file():
            bg_path = saxs_bg

        return PointResult(
            n=n,
            x=dict(flows),
            sample_path=primary_path,
            background_path=bg_path,
            schedule=sch,
            tube_index=tube_index,
            meta={
                "dry_run": self.dry_run,
                "n_stages": len(cfg.resolved_stages()),
                "multihead": bool(multi),
                "measure_mode": mode,
                "uvvis_path": sample if mode in ("ocean", "both") else "",
                "saxs_path": saxs if mode in ("pilatus", "both") else "",
                "saxs_background_path": saxs_bg if mode in ("pilatus", "both") else "",
                "pilatus_last_path": pilatus_last or "",
                "volume_used_ml": {
                    k: round(self.syringe_budget.used_ml(k), 4)
                    for k in sorted(self.syringe_budget.used_ul)
                },
                "syringe_budget": self.syringe_budget.as_dict(),
            },
        )

    def _write_dry_saxs(self, path: Path, x: Mapping[str, float]) -> None:
        if self.spectrum_factory is not None:
            # Reuse factory when tests inject TIFF writers.
            try:
                self.spectrum_factory(path)
                return
            except Exception:
                pass
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import Image
        except ImportError as e:
            raise RuntimeError("PIL required for dry-run SAXS TIFF") from e
        nums = []
        for k, v in x.items():
            try:
                nums.append((str(k), float(v)))
            except (TypeError, ValueError):
                continue
        seed = abs(hash(tuple(sorted(nums)))) % 10_000 if nums else 0
        rng = np.random.RandomState(seed)
        img = (rng.randint(80, 400, (64, 64))).astype(np.int32)
        Image.fromarray(img).save(str(path))

    def _write_dry_spectrum(self, path: Path, x: Mapping[str, float], *, kind: str = "SAMPLE"):
        if self.spectrum_factory is not None and kind == "SAMPLE":
            self.spectrum_factory(path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        wl = np.linspace(400.0, 800.0, 401)
        center = 450.0 + 50.0 * (abs(float(next(iter(x.values()), 0.0))) % 17) / 17.0
        height = 0.2 + 0.05 * abs(float(next(iter(x.values()), 0.0)))
        if kind == "BACKGROUND":
            y = np.full_like(wl, 1000.0)
        else:
            y = height * np.exp(-0.5 * ((wl - center) / 25.0) ** 2)
        with open(path, "w", encoding="utf-8") as f:
            label = (
                "BACKGROUND / solvent blank — raw counts"
                if kind == "BACKGROUND"
                else "absorbance dry-run"
            )
            f.write(f"Ocean Optics spectrum file ({label})\n")
            if kind == "BACKGROUND":
                f.write("Kind: BACKGROUND\n")
            f.write("Integration Time (sec): 5,000000E-03\n")
            f.write("\t" + "\t".join(f"{w:.3f}".replace(".", ",") for w in wl) + "\n")
            for _ in range(2):
                f.write(
                    "2026-01-01 00:00:00.000\t0,0\t"
                    + "\t".join(f"{v:.2f}".replace(".", ",") for v in y)
                    + "\n"
                )
