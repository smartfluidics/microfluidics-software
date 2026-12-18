# -*- coding: utf-8 -*-
"""Put repo root on sys.path so `import helper` / `import closed_loop` work from tests/."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
