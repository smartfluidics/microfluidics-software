# -*- coding: utf-8 -*-
"""Quick mock demo (no hardware)."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device_supervisor import Devices, RetryPolicy
from device_supervisor.backends import MockModbusBackend


async def main() -> None:
    async with Devices.mock_lab(policy=RetryPolicy(max_attempts=3, settle_s=0.02)) as dev:
        t0 = time.perf_counter()
        await dev.map_parallel(
            [("A", "hold", {"seconds": 0.1}), ("B", "hold", {"seconds": 0.1})]
        )
        print(f"A||B wall={time.perf_counter()-t0:.3f}s")
        b = dev.backends["B"]
        assert isinstance(b, MockModbusBackend)
        b.fail_transient_n = 1
        print("B retry:", await dev.call("B", "write_registers", address=0, values=[9]))
        print("stats", dev.stats())


if __name__ == "__main__":
    asyncio.run(main())
