# -*- coding: utf-8 -*-
"""python -m hub  → Device Hub + vitrine on http://127.0.0.1:8765/"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description="MF Device Hub + web vitrine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-ocean", action="store_true")
    ap.add_argument(
        "--viewer",
        action="store_true",
        help="Do not connect MF/Ocean — HTTP vitrine + SAXS folder only",
    )
    ap.add_argument(
        "--require-devices",
        action="store_true",
        help="Exit if MF connect fails (default: keep vitrine up anyway)",
    )
    ap.add_argument("--status-interval", type=float, default=1.5)
    ap.add_argument("--spectrum-interval", type=float, default=5.0)
    ap.add_argument("--config", default="sample_config.yml")
    ap.add_argument("--heads", default="mf_heads.json")
    args = ap.parse_args()

    from hub.core import Hub

    hub = Hub(
        config=args.config,
        heads_json=args.heads,
        with_ocean=not args.no_ocean and not args.viewer,
        status_interval_s=args.status_interval,
        spectrum_interval_s=args.spectrum_interval,
        host=args.host,
        port=args.port,
    )

    async def runner():
        try:
            await hub.run_forever(
                require_devices=args.require_devices,
                viewer=args.viewer,
            )
        except KeyboardInterrupt:
            pass
        finally:
            await hub.stop()

    try:
        asyncio.run(runner())
    except KeyboardInterrupt:
        print("\n[hub] bye")


if __name__ == "__main__":
    main()
