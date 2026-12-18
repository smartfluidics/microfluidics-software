# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class DeviceOwnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_mfheads_is_owner(self):
        from supervised.owner import DeviceOwner, MFHeads

        self.assertIs(MFHeads, DeviceOwner)

    async def test_second_owner_blocked(self):
        from supervised import owner as owner_mod
        from supervised.owner import DeviceOwner

        # reset singleton
        owner_mod._PROCESS_OWNER = None

        a = DeviceOwner("sample_config.yml")
        a._owns_session = True
        a._wired_roles = {"A"}
        owner_mod._PROCESS_OWNER = a

        b = DeviceOwner("sample_config.yml")
        with self.assertRaises(RuntimeError):
            b._claim_process_owner()

        owner_mod._PROCESS_OWNER = None

    async def test_compat_reexports_owner(self):
        from supervised.compat import MFHeads as C
        from supervised.owner import MFHeads as O

        self.assertIs(C, O)


if __name__ == "__main__":
    unittest.main()
