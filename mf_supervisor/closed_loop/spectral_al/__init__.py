# -*- coding: utf-8 -*-
"""Vendored Aligned-PCA spectral AL (from BAR2 handoff 2026-11-25)."""

# Windows conda+MKL: default OpenMP layer hard-crashes scipy.linalg / sklearn
# (0xC06D007F). Must pin before first BLAS call in this process.
import os as _os

_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .paste import FREE, PUMP_ORDER, free_to_relative
from .config import SpectralALConfig

__all__ = ["FREE", "PUMP_ORDER", "SpectralALConfig", "free_to_relative"]
