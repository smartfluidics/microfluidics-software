# -*- coding: utf-8 -*-
"""
Subprocess: run one aligned-PCA next_point suggest (isolate sklearn / matplotlib).

Input JSON: {acq, artifacts_dir?, share_dir?, no_rebuild?}
Output JSON: {ok, selected_velocities, round, score, error?}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: _aligned_pca_worker.py in.json out.json", file=sys.stderr)
        return 2

    os.environ.setdefault("MPLBACKEND", "Agg")
    # MKL default OpenMP layer → fatal 0xC06D007F on this PC; SEQUENTIAL is safe.
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    inp = Path(argv[1])
    outp = Path(argv[2])
    payload = json.loads(inp.read_text(encoding="utf-8"))

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    try:
        # Import after env pins
        import matplotlib

        matplotlib.use("Agg", force=True)

        from closed_loop.spectral_al.next_point_aligned_pca import suggest_once

        result = suggest_once(
            acq=str(payload.get("acq") or "global_evr"),
            no_rebuild=bool(payload.get("no_rebuild", False)),
            fast=bool(payload.get("fast", False))
            or __import__("os").environ.get("SPECTRAL_AL_FAST", "").strip()
            in ("1", "true", "yes"),
            candidate_sobol=payload.get("candidate_sobol"),
            evr_probe_n=payload.get("evr_probe_n"),
            artifacts_dir=payload.get("artifacts_dir"),
            share_dir=payload.get("share_dir"),
        )
        outp.write_text(json.dumps(result), encoding="utf-8")
        return 0 if result.get("ok") else 1
    except Exception as e:
        outp.write_text(
            json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}),
            encoding="utf-8",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
