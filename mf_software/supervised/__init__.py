# -*- coding: utf-8 -*-
"""
Единый вход::

    from supervised.owner import MFHeads
    # или
    from supervised.compat import MFHeads
"""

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

__all__ = [
    "DeviceOwner",
    "MF",
    "MFHeads",
    "RecipeGen",
    "create_printer",
    "diagnose_ports",
    "get_active_owner",
    "normalize_schedule",
]
