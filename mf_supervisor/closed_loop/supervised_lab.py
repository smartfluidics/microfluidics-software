# -*- coding: utf-8 -*-
"""Connect lab hardware with DeviceSupervisor already installed on MF._link."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


async def connect_supervised_lab(
    *,
    config: str = "sample_config.yml",
    heads_json: str = "mf_heads.json",
    with_ocean: bool = True,
):
    """
    Returns SupervisedSession (mf_a / mf_b / ocean / stats / close).

        session = await connect_supervised_lab()
        await session.mf_a.valves_close()
        print(session.stats())
        await session.close()
    """
    from supervised.session import build_supervised_session

    return await build_supervised_session(
        config=config,
        heads_json=heads_json,
        with_ocean=with_ocean,
    )
