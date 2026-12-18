# -*- coding: utf-8 -*-
"""Subprocess worker: run RecipeGen._bayes safely (isolate native crashes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: _bayes_worker.py in.json out.json", file=sys.stderr)
        return 2
    # Keep native BLAS single-threaded — multi-thread OpenBLAS has hard-crashed here.
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    inp = Path(argv[1])
    outp = Path(argv[2])
    payload = json.loads(inp.read_text(encoding="utf-8"))

    # ensure project root on path
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from helper import RecipeGen

    constraints = [
        c
        for c in (payload.get("constraints") or [])
        if isinstance(c, str) and not c.startswith("[ChemistrySpec]")
    ]

    gen = RecipeGen(
        reagents=payload["reagents"],
        bounds={k: tuple(v) for k, v in payload["bounds"].items()},
        constraints=constraints or None,
        time=float(payload.get("time", 35.0)),
        data_dir=payload.get("data_dir") or str(outp.parent),
        random_state=int(payload.get("random_state", 0)),
        minimize=bool(payload.get("minimize", True)),
    )

    chem_payload = payload.get("chemistry")
    if chem_payload:
        from closed_loop.chemistry import ChemistrySpec

        chem = ChemistrySpec(
            reagents=dict(chem_payload["reagents"]),
            total_flow=float(chem_payload["total_flow"]),
            always_on=tuple(chem_payload.get("always_on") or ()),
            ratios=dict(chem_payload.get("ratios") or {}),
            min_fraction_if_on=float(chem_payload.get("min_fraction_if_on") or 0.0),
            bounds={
                k: (float(v[0]), float(v[1]))
                for k, v in (chem_payload.get("bounds") or {}).items()
            }
            or None,
            snap_up_near_min=bool(chem_payload.get("snap_up_near_min", False)),
        )
        chem.install(gen)

    X = np.asarray(payload["X"], float)
    y = np.asarray(payload["y"], float)
    n = int(payload["n"])
    samples = gen._bayes(n, X, y)
    outp.write_text(json.dumps({"samples": samples.tolist()}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
