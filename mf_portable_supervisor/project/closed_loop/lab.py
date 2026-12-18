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

        ports = {\"Ag\": (\"A\", 0), \"KOH\": (\"B\", 0), \"W1\": (\"A\", 5), ...}
        reagents = [\"Ag\", \"ASC\", \"KOH\", \"CTAB\"]   # только имена
        wash(30, flows={\"W1\": 20, \"W3\": 40})       # тоже имена

    Буквы голов ``A``/``B`` — **только** в ``ports``.
    Legacy single-head: ``reagents={\"Ag\": 0, \"ASC\": 1}`` без ``ports``.
    """

    reagents: Any  # Sequence[str] | dict[str, int] (legacy)
    stages: Sequence[LabStage] | None = None
    # Physical wiring name → (head, channel). Only place for A/B letters.
    ports: Mapping[str, Any] | None = None
    default_head: str = "A"
    head_roles: tuple[str, ...] = ("A", "B")
    n_channels: int = 8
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
    extra_pumps: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    # ScheduleRunner refill speed (µL/s). 100 is safe; 750 overloaded MF.
    fill_speed: float = 100.0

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

    def sample_paths_for(self, n: int) -> tuple[str, str]:
        cfg = self.config
        name = cfg.file_pattern.format(n=n)
        sample = str(Path(cfg.scans_dir) / name)
        root, ext = Path(sample).stem, Path(sample).suffix or ".txt"
        background = str(Path(cfg.scans_dir) / f"{root}_background{ext}")
        return sample, background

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
    ) -> pd.DataFrame:
        cfg = self.config
        sample, _bg = self.sample_paths_for(n)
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
            }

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
            elif kind == "dwell":
                r["time"] = float(st.time_s)
            elif kind == "blank":
                r["time"] = 0.0
                r["uvvis_bg"] = 1
                r["uvvis_file"] = sample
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
            elif kind == "acquire":
                r["time"] = 0.0
                r["uvvis"] = 1
                r["uvvis_file"] = sample
            else:
                raise ValueError(
                    f"unknown LabStage.kind={st.kind!r}; "
                    "use flows/dwell/blank/synth/acquire"
                )
            rows.append(r)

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

    async def run_one(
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

        sample, background = self.sample_paths_for(n)
        sch = self.build_schedule(
            flows, n=n, tube_index=tube_index, synth_time_s=synth_time
        )
        Path(cfg.scans_dir).mkdir(parents=True, exist_ok=True)

        multi = self._use_multihead() or (
            self.heads is not None and any(
                str(c)[:1].isalpha() and str(c)[1:].isdigit()
                for c in sch.columns
            )
        )

        if self.dry_run:
            self._write_dry_spectrum(Path(sample), x)
            self._write_dry_spectrum(Path(background), x, kind="BACKGROUND")
        else:
            primary = self._primary_mf()
            if primary is None:
                raise RuntimeError("LabExecutor: no mf/heads to run")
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
                await self.heads.run_multihead_schedule(
                    sch,
                    printer=self.printer,
                    fill_speed=float(cfg.fill_speed),
                    primary=self.primary_head,
                    n_channels=int(cfg.n_channels),
                )
            else:
                await primary.run(
                    sch,
                    printer=self.printer,
                    background=False,
                    fill_speed=float(cfg.fill_speed),
                )

        return PointResult(
            n=n,
            x=dict(flows),
            sample_path=sample,
            background_path=background,
            schedule=sch,
            tube_index=tube_index,
            meta={
                "dry_run": self.dry_run,
                "n_stages": len(cfg.resolved_stages()),
                "multihead": bool(multi),
            },
        )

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
