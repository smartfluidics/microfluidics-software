# -*- coding: utf-8 -*-
"""
Pure-numpy RBF GP (+ column scaler) — LEGACY FALLBACK ONLY.

Primary Aligned-PCA path uses sklearn Matérn 5/2 ARD (models.fit_gp) + sklearn PCA.
On this Windows conda+MKL box set MKL_THREADING_LAYER=SEQUENTIAL (see spectral_al
__init__ / START.bat); then sklearn works. Keep NumpyGP for offline/tests only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NumpyScaler:
    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "NumpyScaler":
        X = np.asarray(X, float)
        mean = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(mean_=mean, scale_=scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        obj = self.fit(X) if not hasattr(self, "mean_") or self.mean_ is None else self
        # allow StandardScaler-like: NumpyScaler.fit(...).transform
        return obj.transform(X)


@dataclass
class NumpyGP:
    """Isotropic RBF GP with fixed length-scale (stable, no optimizer)."""

    X: np.ndarray
    y_mean: float
    y_std: float
    L: np.ndarray
    alpha: np.ndarray
    ls: float
    var: float
    jitter: float
    sx: NumpyScaler

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        ls: float = 0.8,
        var: float = 1.0,
        jitter: float = 1e-2,
        seed: int = 0,
    ) -> "NumpyGP":
        del seed  # API compat with sklearn _fit_gp
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X = X[ok]
        y = y[ok]
        if len(X) < 2:
            raise ValueError("NumpyGP needs ≥2 finite points")
        sx = NumpyScaler.fit(X)
        Xn = sx.transform(X)
        ym = float(np.mean(y))
        ys = float(np.std(y))
        if ys < 1e-12:
            ys = 1.0
        yt = (y - ym) / ys
        K = _rbf(Xn, Xn, ls=ls, var=var) + jitter * np.eye(len(Xn))
        # jitter bump if needed
        for _ in range(5):
            try:
                L = np.linalg.cholesky(K)
                break
            except np.linalg.LinAlgError:
                K = K + (10 * jitter) * np.eye(len(Xn))
                jitter *= 10
        else:
            L = np.linalg.cholesky(K + 1e-3 * np.eye(len(Xn)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yt))
        return cls(
            X=Xn,
            y_mean=ym,
            y_std=ys,
            L=L,
            alpha=alpha,
            ls=float(ls),
            var=float(var),
            jitter=float(jitter),
            sx=sx,
        )

    def predict(
        self,
        X: np.ndarray,
        return_std: bool = False,
        return_cov: bool = False,
        *,
        _already_scaled: bool = False,
    ):
        X = np.asarray(X, float)
        Xn = X if _already_scaled else self.sx.transform(X)
        Ks = _rbf(Xn, self.X, ls=self.ls, var=self.var)
        mu = Ks @ self.alpha
        mu_raw = mu * self.y_std + self.y_mean
        if return_cov:
            Kss = _rbf(Xn, Xn, ls=self.ls, var=self.var)
            v = np.linalg.solve(self.L, Ks.T)
            cov_n = Kss - v.T @ v
            # numerical floor on diagonal
            d = np.diag(cov_n).copy()
            d = np.maximum(d, 1e-12)
            np.fill_diagonal(cov_n, d)
            cov_raw = cov_n * (self.y_std ** 2)
            return mu_raw, cov_raw
        if not return_std:
            return mu_raw
        v = np.maximum(
            self.var - np.sum(np.linalg.solve(self.L, Ks.T).T ** 2, axis=1),
            1e-12,
        )
        std_raw = np.sqrt(v) * self.y_std
        return mu_raw, std_raw


def _rbf(A: np.ndarray, B: np.ndarray, *, ls: float, var: float) -> np.ndarray:
    d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1) / (ls * ls)
    return var * np.exp(-0.5 * d2)


@dataclass
class NumpyPCA:
    n_components_: int
    components_: np.ndarray  # (k, n_features)
    mean_: np.ndarray
    explained_variance_ratio_: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, n_components: int = 5, random_state: int = 0) -> "NumpyPCA":
        del random_state
        X = np.asarray(X, float)
        mean = X.mean(axis=0)
        Xc = X - mean
        # economy SVD
        _u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        k = int(min(n_components, vt.shape[0], max(1, X.shape[0] - 1)))
        components = vt[:k]
        var = (s ** 2) / max(X.shape[0] - 1, 1)
        total = float(var.sum()) if float(var.sum()) > 0 else 1.0
        evr = var[:k] / total
        return cls(
            n_components_=k,
            components_=components,
            mean_=mean,
            explained_variance_ratio_=evr,
        )

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        # instance already fitted via classmethod — keep sklearn-like name for callers
        return self.transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, float) - self.mean_
        return Xc @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, float) @ self.components_ + self.mean_


def fit_gp_numpy(X, y, seed: int = 0, alpha: float = 1e-4):
    """Drop-in replacement for pca_helpers._fit_gp → (gp, sx)."""
    del alpha
    gp = NumpyGP.fit(X, y, seed=seed)
    return gp, gp.sx


def predict_gp_numpy(gp, sx, X):
    """Drop-in for models.predict_gp."""
    del sx  # NumpyGP owns its scaler
    if hasattr(gp, "predict"):
        out = gp.predict(X, return_std=True)
        if isinstance(out, tuple):
            return np.asarray(out[0], float), np.asarray(out[1], float)
    raise TypeError(f"unsupported gp type: {type(gp)}")
