# -*- coding: utf-8 -*-
"""
Совместимость: всё ведёт на единый DeviceOwner.

    from supervised.compat import MFHeads
    # == from supervised.owner import MFHeads
"""

from __future__ import annotations

from .api import diagnose_ports
from .owner import (
    DeviceOwner,
    MF,
    MFHeads,
    RecipeGen,
    create_printer,
    get_active_owner,
    normalize_schedule,
)

# Старый enable_supervisor оставлен только как no-op helper для старых ячеек.
def enable_supervisor(*, mf_a=None, mf_b=None, ocean=None, **kwargs):
    """
    Устарело: wiring уже сделал DeviceOwner.connect_saved / attach_ocean.

    Если ячейка ещё вызывает enable_supervisor — просто вернём stats активного Owner.
    """
    owner = get_active_owner()
    if owner is None:
        print(
            "[DeviceOwner] enable_supervisor() не нужен: "
            "используй from supervised.owner import MFHeads и connect_saved"
        )
        return None
    if ocean is not None:
        owner.attach_ocean(ocean)
    print("[DeviceOwner] already wired |", owner.supervisor_stats())
    return owner


__all__ = [
    "DeviceOwner",
    "MF",
    "MFHeads",
    "RecipeGen",
    "create_printer",
    "diagnose_ports",
    "enable_supervisor",
    "get_active_owner",
    "normalize_schedule",
]
