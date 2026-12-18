# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np


def weighted_l2(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if w is None:
        w = np.ones_like(d)
    m = np.isfinite(d) & np.isfinite(w)
    return float(np.sqrt(np.sum(w[m] * d[m] ** 2) / (np.sum(w[m]) + 1e-12)))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    na = np.linalg.norm(a[m])
    nb = np.linalg.norm(b[m])
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    cos = float(np.dot(a[m], b[m]) / (na * nb))
    return float(1.0 - np.clip(cos, -1, 1))


def spectral_angle(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    na = np.linalg.norm(a[m])
    nb = np.linalg.norm(b[m])
    if na < 1e-12 or nb < 1e-12:
        return float(np.pi / 2)
    cos = float(np.clip(np.dot(a[m], b[m]) / (na * nb), -1, 1))
    return float(np.arccos(cos))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    m = np.isfinite(d)
    return float(np.mean(d[m])) if np.any(m) else float("nan")


def rmse(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    return weighted_l2(a, b, w)


def make_weights(wl: np.ndarray, mode: str = "uniform", lspr=(380.0, 520.0), tail=(550.0, 700.0)) -> np.ndarray:
    w = np.ones_like(wl, float)
    if mode == "lspr":
        w[(wl >= lspr[0]) & (wl <= lspr[1])] = 3.0
    elif mode == "tail":
        w[(wl >= tail[0]) & (wl <= tail[1])] = 3.0
    elif mode == "lspr_tail":
        w[(wl >= lspr[0]) & (wl <= lspr[1])] = 3.0
        w[(wl >= tail[0]) & (wl <= tail[1])] = 2.0
    return w


def coverage_rate(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, z: float = 1.96) -> float:
    lo = mean - z * std
    hi = mean + z * std
    m = np.isfinite(y_true) & np.isfinite(mean) & np.isfinite(std)
    if not np.any(m):
        return float("nan")
    return float(np.mean((y_true[m] >= lo[m]) & (y_true[m] <= hi[m])))


def nlpd(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Average negative log predictive density under diagonal Gaussian."""
    y = np.asarray(y_true, float)
    mu = np.asarray(mean, float)
    s = np.maximum(np.asarray(std, float), 1e-6)
    m = np.isfinite(y) & np.isfinite(mu) & np.isfinite(s)
    if not np.any(m):
        return float("nan")
    return float(0.5 * np.mean(np.log(2 * np.pi * s[m] ** 2) + ((y[m] - mu[m]) / s[m]) ** 2))


def min_dist_to_set(y: np.ndarray, Y: np.ndarray, metric: str = "cosine") -> float:
    dists = []
    for j in range(len(Y)):
        if metric == "cosine":
            dists.append(cosine_distance(y, Y[j]))
        else:
            dists.append(weighted_l2(y, Y[j]))
    return float(np.min(dists)) if dists else float("nan")
