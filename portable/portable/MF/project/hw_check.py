# -*- coding: utf-8 -*-
"""CLI hardware check (optional). Prefer supervised_check.ipynb in Jupyter."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


async def run(args: argparse.Namespace) -> int:
    from device_supervisor import RetryPolicy
    from supervised.session import build_supervised_session

    policy = RetryPolicy(max_attempts=int(args.retries), settle_s=float(args.settle))
    session = await build_supervised_session(
        with_ocean=not args.no_ocean,
        policy=policy,
    )
    rc = 0
    try:
        for cid in session.supervisor.channel_ids:
            try:
                await session.supervisor.ping(cid)
                print(f"ping {cid}: OK")
            except Exception as e:
                print(f"ping {cid}: FAIL {e}")
                rc = 1
        if args.ping_only:
            print(session.stats())
            return rc
        for role, mf in (("A", session.mf_a), ("B", session.mf_b)):
            if mf is None or not mf.connected:
                continue
            try:
                await mf.valves_close()
                print(f"{role} valves_close: OK")
            except Exception as e:
                print(f"{role} valves_close: FAIL {e}")
                rc = 1
        print("stats:", session.stats())
    finally:
        await session.close()
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ocean", action="store_true")
    ap.add_argument("--ping-only", action="store_true")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--settle", type=float, default=0.35)
    args = ap.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
