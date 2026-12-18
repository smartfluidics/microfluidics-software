# -*- coding: utf-8 -*-
"""Stub — torch LMC not required for aligned-PCA loop on this PC."""
from __future__ import annotations


def fit_lmc_spline(*_a, **_k):
    raise RuntimeError("torch LMC not available in mf_closed_loop build")


def predict_lmc_spline(*_a, **_k):
    raise RuntimeError("torch LMC not available in mf_closed_loop build")
