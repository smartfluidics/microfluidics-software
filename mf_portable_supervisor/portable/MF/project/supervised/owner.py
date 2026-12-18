# -*- coding: utf-8 -*-
"""
Единый владелец железа (Device Owner).

Правило: notebook / Hub / status window получают приборы ТОЛЬКО отсюда.
Нельзя «мимо» открыть второй connect на те же COM из другого места,
если Owner уже держит сессию.

Привычные имена сохранены::

    from supervised.owner import MFHeads   # это и есть Owner

    heads = MFHeads(Path(\"sample_config.yml\"))
    await heads.connect_saved(REGISTRY)
    mf_a, mf_b = heads[\"A\"], heads[\"B\"]
    heads.open_status_window(force=True)
    await mf_a.valves_close()
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from helper import MFHeads as _RawMFHeads
from helper import MF, RecipeGen, create_printer, normalize_schedule
from device_supervisor import DeviceSupervisor, RetryPolicy

from .wire import (
    install_mf_supervision,
    install_ocean_supervision,
    uninstall_all,
)

# Глобально: один живой Owner на процесс (защита от двух connect).
_PROCESS_OWNER_LOCK = threading.Lock()
_PROCESS_OWNER: "DeviceOwner | None" = None


def get_active_owner() -> "DeviceOwner | None":
    return _PROCESS_OWNER


class DeviceOwner(_RawMFHeads):
    """
    Единственная точка владения головами (+ Ocean).

    Снаружи = тот же MFHeads API.
    Внутри после connect все Modbus/Ocean I/O идут через DeviceSupervisor.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._supervisor = DeviceSupervisor(
            default_policy=RetryPolicy(max_attempts=3, settle_s=0.35)
        )
        self._policy = self._supervisor.default_policy
        self._ocean = None
        self._pilatus = None
        self._measure_mode = "ocean"
        self._wired_roles: set[str] = set()
        self._owns_session = False

    # --- identity ---
    @property
    def supervisor(self) -> DeviceSupervisor:
        return self._supervisor

    def supervisor_stats(self) -> dict:
        return self._supervisor.stats()

    # --- wiring ---
    def _claim_process_owner(self) -> None:
        global _PROCESS_OWNER
        with _PROCESS_OWNER_LOCK:
            if _PROCESS_OWNER is not None and _PROCESS_OWNER is not self and _PROCESS_OWNER._owns_session:
                raise RuntimeError(
                    "DeviceOwner: в этом процессе уже есть активная сессия "
                    f"(roles={list(_PROCESS_OWNER._wired_roles)}). "
                    "Сначала await heads.disconnect_all() или не поднимай "
                    "второй Owner/Hub на те же COM."
                )
            _PROCESS_OWNER = self

    def _release_process_owner(self) -> None:
        global _PROCESS_OWNER
        with _PROCESS_OWNER_LOCK:
            if _PROCESS_OWNER is self:
                _PROCESS_OWNER = None
        self._owns_session = False

    def _wire_all(self) -> None:
        newly = []
        for role, mf in list(self._heads.items()):
            if mf is None or not getattr(mf, "connected", False):
                continue
            rid = str(role)
            if rid in self._wired_roles and getattr(mf, "_supervised_install", None):
                continue
            install_mf_supervision(mf, rid, self._supervisor, policy=self._policy)
            self._wired_roles.add(rid)
            newly.append(rid)
        if self._ocean is not None and "ocean" not in self._wired_roles:
            install_ocean_supervision(
                self._ocean, self._supervisor, policy=self._policy
            )
            self._wired_roles.add("ocean")
            newly.append("ocean")
        if newly:
            self._owns_session = True
            self._claim_process_owner()
            print(
                f"[DeviceOwner] wired {newly} | channels={self._supervisor.channel_ids} "
                f"| API same: mf_a/mf_b/heads.*"
            )

    # --- familiar connect path ---
    async def connect_saved(self, *args, **kwargs):
        out = await super().connect_saved(*args, **kwargs)
        self._wire_all()
        return out

    async def enroll(self, *args, **kwargs):
        out = await super().enroll(*args, **kwargs)
        self._wire_all()
        return out

    def attach_ocean(self, ocean: Any) -> Any:
        """Единственный способ добавить Ocean в эту сессию."""
        if ocean is None:
            return None
        self._ocean = ocean
        primary = self.get("A") or next(iter(self._heads.values()), None)
        if primary is not None and hasattr(primary, "attach"):
            try:
                primary.attach(response_devices=[ocean])
            except Exception as e:
                print(f"[DeviceOwner] attach ocean warning: {e}")
        if self._owns_session or any(
            getattr(mf, "connected", False) for mf in self._heads.values()
        ):
            self._wire_all()
        hub = getattr(self, "_vitrine_hub", None)
        if hub is not None:
            set_ocean = getattr(hub, "set_ocean", None)
            if callable(set_ocean):
                set_ocean(ocean)
                print("[DeviceOwner] ocean pushed to running vitrine")
        return ocean

    def attach_pilatus(self, detector: Any) -> Any:
        """Attach Pilatus SAXS detector to primary MF (optional; UV notebooks skip)."""
        if detector is None:
            return None
        self._pilatus = detector
        primary = self.get("A") or next(iter(self._heads.values()), None)
        if primary is not None and hasattr(primary, "attach"):
            try:
                primary.attach(response_devices=[detector])
            except Exception as e:
                print(f"[DeviceOwner] attach pilatus warning: {e}")
        hub = getattr(self, "_vitrine_hub", None)
        if hub is not None:
            set_pilatus = getattr(hub, "set_pilatus", None)
            if callable(set_pilatus):
                set_pilatus(detector)
                print("[DeviceOwner] pilatus pushed to running vitrine")
        print(
            f"[DeviceOwner] pilatus attached device={getattr(detector, 'device_name', type(detector).__name__)}"
        )
        return detector

    def set_measure_mode(self, mode: str) -> str:
        """Remember desired measure mode on Owner (notebooks also set lab.config)."""
        m = str(mode or "ocean").strip().lower()
        aliases = {
            "uv": "ocean",
            "uvvis": "ocean",
            "saxs": "pilatus",
            "xray": "pilatus",
            "dual": "both",
        }
        m = aliases.get(m, m)
        if m not in ("ocean", "pilatus", "both"):
            raise ValueError(f"measure_mode must be ocean|pilatus|both, got {mode!r}")
        self._measure_mode = m
        print(f"[DeviceOwner] measure_mode={m}")
        return m

    def open_status_window(self, *args, ocean=None, **kwargs):
        if ocean is not None:
            self.attach_ocean(ocean)
        return super().open_status_window(*args, ocean=ocean, **kwargs)

    def start_vitrine(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        spectrum_interval_s: float = 2.0,
        status_interval_s: float = 0.75,
        open_browser: bool = True,
    ):
        """
        Включить Hub-витрину на ЭТОМ Owner во время кампании.

        Не делает второй connect — только HTTP http://127.0.0.1:8765/
        Можно вместе с кампанией; Tk status window лучше закрыть, чтобы не дублировать poll.
        """
        import webbrowser

        from hub.core import Hub

        hub = getattr(self, "_vitrine_hub", None)
        if hub is not None:
            hub.status_interval_s = float(status_interval_s)
            hub.spectrum_interval_s = float(spectrum_interval_s)
            # Late Ocean: owner._ocean OR mf.response_devices
            oc = self._ocean
            if oc is None:
                for mf in self._heads.values():
                    for d in list(getattr(mf, "response_devices", None) or []):
                        if d is not None and callable(getattr(d, "preview_spectrum", None)):
                            oc = d
                            self._ocean = d
                            break
                    if oc is not None:
                        break
            if oc is not None:
                hub.set_ocean(oc)
            pil = getattr(self, "_pilatus", None)
            if pil is not None and callable(getattr(hub, "set_pilatus", None)):
                hub.set_pilatus(pil)
            print(
                "[DeviceOwner] vitrine already on → http://%s:%s/ "
                "(ocean=%s pilatus=%s status=%.2fs spectrum=%.2fs)"
                % (
                    host,
                    port,
                    oc is not None,
                    pil is not None,
                    status_interval_s,
                    spectrum_interval_s,
                )
            )
            if open_browser:
                webbrowser.open(f"http://{host}:{port}/")
            return hub

        hub = Hub(
            owner=self,
            with_ocean=self._ocean is not None,
            host=host,
            port=port,
            status_interval_s=status_interval_s,
            spectrum_interval_s=spectrum_interval_s,
        )
        hub.attach_owner(self)
        if getattr(self, "_pilatus", None) is not None:
            hub.set_pilatus(self._pilatus)
        hub.start_vitrine_background()
        self._vitrine_hub = hub
        if open_browser:
            webbrowser.open(f"http://{host}:{port}/")
        return hub
    async def stop_vitrine(self) -> None:
        hub = getattr(self, "_vitrine_hub", None)
        if hub is None:
            return
        await hub.stop()
        self._vitrine_hub = None
        print("[DeviceOwner] vitrine stopped")

    async def disconnect_all(self) -> None:
        await self.stop_vitrine()
        for role in list(self._wired_roles):
            if role == "ocean":
                if self._ocean is not None:
                    try:
                        uninstall_all(self._ocean)
                    except Exception:
                        pass
            else:
                mf = self._heads.get(role)
                if mf is not None:
                    try:
                        uninstall_all(mf)
                    except Exception:
                        pass
        self._wired_roles.clear()
        self._ocean = None
        # fresh supervisor for a possible later reconnect
        self._supervisor = DeviceSupervisor(default_policy=self._policy)
        self._release_process_owner()
        await super().disconnect_all()


# Привычное имя — то, что раньше импортировали из helper
MFHeads = DeviceOwner

__all__ = [
    "DeviceOwner",
    "MFHeads",
    "MF",
    "RecipeGen",
    "create_printer",
    "normalize_schedule",
    "get_active_owner",
]
