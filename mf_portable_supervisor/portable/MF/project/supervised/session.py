# -*- coding: utf-8 -*-
"""Build a hardware session: connect heads (+ optional Ocean), install supervisor."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from device_supervisor import DeviceSupervisor, RetryPolicy

from .wire import install_mf_supervision, install_ocean_supervision, uninstall_all


def _repo_root() -> Path:
    """This file is supervised/session.py → repo root is parents[1]."""
    root = Path(__file__).resolve().parents[1]
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root


@dataclass
class SupervisedSession:
    supervisor: DeviceSupervisor
    heads: Any = None
    mf_a: Any = None
    mf_b: Any = None
    ocean: Any = None
    printer: Any = None
    policy: RetryPolicy = field(default_factory=RetryPolicy)
    _installed: list[Any] = field(default_factory=list)

    def stats(self) -> dict:
        return self.supervisor.stats()

    async def close(self) -> None:
        uninstall_all(*self._installed)
        self._installed.clear()
        if self.heads is not None:
            try:
                await self.heads.disconnect_all()
            except Exception as e:
                print(f"[supervised] disconnect_all warning: {e}")
        if self.ocean is not None:
            try:
                close = getattr(self.ocean, "close", None)
                if close:
                    res = close()
                    if hasattr(res, "__await__"):
                        await res
            except Exception as e:
                print(f"[supervised] ocean.close warning: {e}")


async def build_supervised_session(
    *,
    config: str | Path = "sample_config.yml",
    heads_json: str | Path = "mf_heads.json",
    with_ocean: bool = True,
    with_printer: bool = False,
    policy: RetryPolicy | None = None,
) -> SupervisedSession:
    """
    Connect dual-head MF from saved mapping, optionally Ocean, install supervisor.
    All paths resolve inside this standalone repo (mf_supervised_lab).
    """
    root = _repo_root()
    pol = policy or RetryPolicy(max_attempts=3, settle_s=0.35)

    from helper import MFHeads

    def _resolve(p: str | Path) -> Path:
        path = Path(p)
        if path.is_file():
            return path
        cand = root / p
        if cand.is_file():
            return cand
        cwd = Path.cwd() / p
        if cwd.is_file():
            return cwd
        return root / p

    cfg = _resolve(config)
    hj = _resolve(heads_json)
    if not cfg.is_file():
        raise FileNotFoundError(f"config not found: {cfg}")
    if not hj.is_file():
        raise FileNotFoundError(
            f"mf_heads.json not found: {hj}\n"
            f"Copy it from mf_closed_loop or run enroll first."
        )

    printer = None
    if with_printer:
        try:
            from helper import Printer3DClient

            printer = Printer3DClient()
        except Exception as e:
            print(f"[supervised] printer skipped: {e}")

    heads = MFHeads(str(cfg))
    await heads.connect_saved(str(hj), printer=printer, set_valves_work=True)

    mf_a = heads.get("A")
    mf_b = heads.get("B")

    supervisor = DeviceSupervisor(default_policy=pol)
    session = SupervisedSession(
        supervisor=supervisor,
        heads=heads,
        mf_a=mf_a,
        mf_b=mf_b,
        printer=printer,
        policy=pol,
    )

    if mf_a is not None and mf_a.connected:
        install_mf_supervision(mf_a, "A", supervisor, policy=pol)
        session._installed.append(mf_a)
    if mf_b is not None and mf_b.connected:
        install_mf_supervision(mf_b, "B", supervisor, policy=pol)
        session._installed.append(mf_b)

    if with_ocean:
        try:
            from ocean import OceanSpectrometer

            ocean = OceanSpectrometer()
            install_ocean_supervision(ocean, supervisor, policy=pol)
            session.ocean = ocean
            session._installed.append(ocean)
            primary = mf_a or mf_b
            if primary is not None and hasattr(primary, "attach"):
                primary.attach(response_devices=[ocean])
        except Exception as e:
            print(f"[supervised] Ocean not attached: {e}")

    await supervisor.open_all()
    print(
        "[supervised] ready | channels=",
        supervisor.channel_ids,
        "| COMs=",
        {"A": getattr(mf_a, "com", None), "B": getattr(mf_b, "com", None)},
    )
    return session
