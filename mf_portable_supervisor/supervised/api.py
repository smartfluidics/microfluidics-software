# -*- coding: utf-8 -*-
"""
Простой API — те же команды, что в обычном notebook, плюс одна строка supervisor.

    heads = MFHeads(\"sample_config.yml\")
    await heads.connect_saved(\"mf_heads.json\")
    mf_a, mf_b = heads[\"A\"], heads[\"B\"]

    from supervised.api import enable_supervisor
    hub = enable_supervisor(mf_a=mf_a, mf_b=mf_b)   # ← единственное отличие

Дальше как раньше: await mf_a.valves_close(), await mf_b.status(), ...
"""

from __future__ import annotations

from typing import Any

from device_supervisor import DeviceSupervisor, RetryPolicy

from .wire import install_mf_supervision, install_ocean_supervision, uninstall_all


class SupervisorHub:
    """Тонкая обёртка: stats / close. Головы остаются обычными mf_a / mf_b."""

    def __init__(self, supervisor: DeviceSupervisor, *devices: Any):
        self.supervisor = supervisor
        self._devices = [d for d in devices if d is not None]

    def stats(self) -> dict:
        return self.supervisor.stats()

    def uninstall(self) -> None:
        uninstall_all(*self._devices)


def enable_supervisor(
    *,
    mf_a: Any = None,
    mf_b: Any = None,
    ocean: Any = None,
    retries: int = 3,
    settle_s: float = 0.35,
) -> SupervisorHub:
    """
    Повесить reconnect/retry на уже подключённые головы.
    Вызывать ПОСЛЕ ``await heads.connect_saved(...)``.
    """
    policy = RetryPolicy(max_attempts=retries, settle_s=settle_s)
    sup = DeviceSupervisor(default_policy=policy)
    installed: list[Any] = []

    if mf_a is not None and getattr(mf_a, "connected", False):
        install_mf_supervision(mf_a, "A", sup, policy=policy)
        installed.append(mf_a)
    if mf_b is not None and getattr(mf_b, "connected", False):
        install_mf_supervision(mf_b, "B", sup, policy=policy)
        installed.append(mf_b)
    if ocean is not None:
        install_ocean_supervision(ocean, sup, policy=policy)
        installed.append(ocean)

    if not installed:
        raise RuntimeError(
            "enable_supervisor: нечего оборачивать — сначала connect_saved, "
            "проверь mf_a.connected / mf_b.connected"
        )

    print("[supervisor] ON | channels=", sup.channel_ids, "| stats start ok")
    return SupervisorHub(sup, *installed)


def diagnose_ports(registry=None) -> None:
    """Понятная диагностика: какие COM видны и не заняты ли сохранённые."""
    import json
    from pathlib import Path

    import serial.tools.list_ports

    from .owner import get_active_owner

    print("=== USB serial ports ===")
    live = list(serial.tools.list_ports.comports())
    for p in live:
        print(f"  {p.device:6}  SN={p.serial_number!r}  {p.description}")
    if not live:
        print("  (нет портов)")

    path = Path(registry) if registry else Path("mf_heads.json")
    path = path.resolve()
    if not path.is_file():
        print(f"{path} — нет файла")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== {path} ===")
    owner = get_active_owner()
    if owner is not None and getattr(owner, "_owns_session", False):
        print(
            f"  active Owner in THIS kernel: roles={list(getattr(owner, '_wired_roles', []) or [])}"
        )
    by_dev = {p.device: p for p in live}
    by_sn = {str(p.serial_number): p for p in live if p.serial_number}
    for role, h in (data.get("heads") or {}).items():
        com = h.get("com")
        sn = str(h.get("serial_number") or "")
        ok_com = com in by_dev
        ok_sn = sn in by_sn
        print(f"  {role}: saved {com} SN={sn!r} | COM visible={ok_com} SN visible={ok_sn}")
        if ok_com:
            # try exclusive open
            try:
                import serial

                s = serial.Serial(com, baudrate=115200, timeout=0.2)
                s.close()
                print(f"       open {com}: FREE")
            except Exception as e:
                print(f"       open {com}: BUSY/ERROR → {e}")
                print(
                    "       → COM уже кем-то открыт: supervised_check / START_HUB / "
                    "другой kernel. Там: await heads.disconnect_all() или Kernel → Shutdown"
                )
