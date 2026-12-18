# -*- coding: utf-8 -*-
"""Sklearn GP baselines and B-spline + ICM (PCA-on-coeffs) multi-output model."""
from __future__ import annotations

import os as _os

# Belt-and-suspenders: pin MKL before sklearn/scipy BLAS use on this PC.
_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from scipy import interpolate
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


def _kernel(n_dim: int, seed: int = 0):
    # Matérn 5/2 ARD + white nugget
    length = np.full(n_dim, 1.0)
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=length,
        length_scale_bounds=(1e-2, 1e2),
        nu=2.5,
    )
    k = k + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))
    return k


def fit_gp(X: np.ndarray, y: np.ndarray, alpha: float = 1e-4, seed: int = 0) -> tuple[GaussianProcessRegressor, StandardScaler]:
    sx = StandardScaler()
    Xs = sx.fit_transform(X)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    gp = GaussianProcessRegressor(
        kernel=_kernel(X.shape[1], seed),
        alpha=alpha,
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=seed,
    )
    gp.fit(Xs[ok], y[ok])
    return gp, sx


def predict_gp(gp, sx, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Optional legacy NumpyGP path (kept for old artifacts / tests only).
    try:
        from closed_loop.spectral_al.numpy_gp import NumpyGP, predict_gp_numpy

        if isinstance(gp, NumpyGP):
            return predict_gp_numpy(gp, sx, X)
    except Exception:
        pass
    Xs = sx.transform(X)
    mu, std = gp.predict(Xs, return_std=True)
    return np.asarray(mu, float), np.asarray(std, float)


class DescriptorGP:
    """Baseline A: independent GPs on spectral descriptors."""

    def __init__(self, names: list[str], alpha: float = 1e-4, seed: int = 0):
        self.names = names
        self.alpha = alpha
        self.seed = seed
        self.models: dict[str, tuple] = {}

    def fit(self, X: np.ndarray, desc: dict[str, np.ndarray]):
        self.models.clear()
        for name in self.names:
            y = np.asarray(desc[name], float)
            if np.sum(np.isfinite(y)) < 3:
                continue
            self.models[name] = fit_gp(X, y, self.alpha, self.seed)

    def predict(self, X: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for name, (gp, sx) in self.models.items():
            out[name] = predict_gp(gp, sx, X)
        return out


class PCAGP:
    """Baseline B: PCA on train spectra → GP on scores → reconstruct."""

    def __init__(self, n_components: int = 10, alpha: float = 1e-4, seed: int = 0):
        self.n_components = n_components
        self.alpha = alpha
        self.seed = seed
        self.pca: PCA | None = None
        self.gps: list[tuple] = []
        self.resid_std: float = 0.0
        self.mean_spectrum: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        Y = np.asarray(Y, float)
        self.mean_spectrum = np.nanmean(Y, axis=0)
        Yc = np.where(np.isfinite(Y), Y, self.mean_spectrum) - self.mean_spectrum
        ncomp = min(self.n_components, Yc.shape[0] - 1, Yc.shape[1])
        self.pca = PCA(n_components=ncomp, random_state=self.seed)
        Z = self.pca.fit_transform(Yc)
        recon = self.pca.inverse_transform(Z)
        self.resid_std = float(np.std(Yc - recon))
        self.gps = []
        for j in range(Z.shape[1]):
            self.gps.append(fit_gp(X, Z[:, j], self.alpha, self.seed + j))

    def predict(self, X: np.ndarray, return_std: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.pca is not None and self.mean_spectrum is not None
        n = len(X)
        ncomp = len(self.gps)
        Zmu = np.zeros((n, ncomp))
        Zvar = np.zeros((n, ncomp))
        for j, (gp, sx) in enumerate(self.gps):
            mu, std = predict_gp(gp, sx, X)
            Zmu[:, j] = mu
            Zvar[:, j] = std ** 2
        mean = Zmu @ self.pca.components_ + self.mean_spectrum
        if not return_std:
            return mean, None
        # Var ≈ Σ_j var(z_j) * loading_j^2 + resid
        # components_ shape (ncomp, n_wl)
        load2 = self.pca.components_ ** 2  # (ncomp, n_wl)
        var = Zvar @ load2 + self.resid_std ** 2
        std = np.sqrt(np.maximum(var, 0.0))
        return mean, std


def rbf_design(
    wl: np.ndarray,
    n_centers: int = 24,
    width_factor: float = 1.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Fixed univariate RBF basis on wavelength (baseline, no learned centers).

    φ_j(λ) = exp(-0.5 * ((λ - μ_j) / σ)^2),  μ_j uniform on [wl_min, wl_max],
    σ = width_factor * (μ spacing). Optional column L2-normalization.
    Returns Phi (n_wl, n_centers).
    """
    wl = np.asarray(wl, float)
    lo, hi = float(wl.min()), float(wl.max())
    n_centers = max(int(n_centers), 2)
    centers = np.linspace(lo, hi, n_centers)
    spacing = float(centers[1] - centers[0]) if n_centers > 1 else max(hi - lo, 1.0)
    sigma = max(width_factor * spacing, 1e-6)
    d2 = ((wl[:, None] - centers[None, :]) / sigma) ** 2
    Phi = np.exp(-0.5 * d2)
    if normalize:
        nrm = np.linalg.norm(Phi, axis=0, keepdims=True)
        Phi = Phi / np.maximum(nrm, 1e-12)
    return Phi


def bspline_design(wl: np.ndarray, n_knots: int = 20, degree: int = 3) -> np.ndarray:
    """Design matrix B (n_wl, n_basis) for cubic B-splines with open uniform knots."""
    wl = np.asarray(wl, float)
    lo, hi = float(wl.min()), float(wl.max())
    # interior knots
    n_interior = max(n_knots - 2, 1)
    interior = np.linspace(lo, hi, n_interior + 2)[1:-1]
    t = np.concatenate([
        np.repeat(lo, degree + 1),
        interior,
        np.repeat(hi, degree + 1),
    ])
    n_basis = len(t) - degree - 1
    B = np.zeros((len(wl), n_basis))
    for i, x in enumerate(wl):
        # basis evaluation via fitpack
        for j in range(n_basis):
            c = np.zeros(n_basis)
            c[j] = 1.0
            spl = interpolate.BSpline(t, c, degree, extrapolate=False)
            v = spl(x)
            B[i, j] = 0.0 if v is None or not np.isfinite(v) else float(v)
    # drop near-zero columns
    keep = B.max(axis=0) > 1e-8
    return B[:, keep]


def spectra_to_coeffs(Y: np.ndarray, B: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    """Least-squares projection Y ≈ C @ B.T  → C (n, n_basis)."""
    BtB = B.T @ B + ridge * np.eye(B.shape[1])
    BtY = B.T @ np.where(np.isfinite(Y), Y, 0.0).T
    C = np.linalg.solve(BtB, BtY).T
    return C


def coeffs_to_spectra(C: np.ndarray, B: np.ndarray) -> np.ndarray:
    return C @ B.T


class BasisIndepGP:
    """
    Fixed basis expansion (RBF / spline) + independent GPs on each coefficient.
    No PCA — baseline multi-output via shared input kernel, diagonal task cov.
    """

    def __init__(self, B: np.ndarray, alpha: float = 1e-4, seed: int = 0):
        self.B = np.asarray(B, float)
        self.alpha = alpha
        self.seed = seed
        self.gps: list[tuple] = []
        self.c_mean: np.ndarray | None = None
        self.c_std: np.ndarray | None = None
        self.resid_std: float = 0.0

    def fit(self, X: np.ndarray, Y: np.ndarray):
        C = spectra_to_coeffs(Y, self.B)
        recon = coeffs_to_spectra(C, self.B)
        Yf = np.where(np.isfinite(Y), Y, 0.0)
        self.resid_std = float(np.std(Yf - recon))
        self.c_mean = C.mean(0)
        self.c_std = C.std(0) + 1e-8
        Cs = (C - self.c_mean) / self.c_std
        self.gps = []
        for j in range(Cs.shape[1]):
            self.gps.append(fit_gp(X, Cs[:, j], self.alpha, self.seed + j))

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.c_mean is not None and self.c_std is not None
        n = len(X)
        n_b = len(self.gps)
        Cmu = np.zeros((n, n_b))
        Cvar = np.zeros((n, n_b))
        for j, (gp, sx) in enumerate(self.gps):
            mu, std = predict_gp(gp, sx, X)
            Cmu[:, j] = mu * self.c_std[j] + self.c_mean[j]
            Cvar[:, j] = (std * self.c_std[j]) ** 2
        mean = coeffs_to_spectra(Cmu, self.B)
        std = np.sqrt(np.maximum((self.B ** 2) @ Cvar.T, 0.0) + self.resid_std ** 2).T
        return mean, std


class SplineICMGP:
    """
    P-spline-like B-spline projection + ICM via PCA on coefficients + independent GPs.
    This is a practical sklearn stand-in for LMC with rank = n_latent.
    """

    def __init__(self, n_knots: int = 20, rank: int = 5, alpha: float = 1e-4, seed: int = 0, use_shape: bool = False):
        self.n_knots = n_knots
        self.rank = rank
        self.alpha = alpha
        self.seed = seed
        self.use_shape = use_shape
        self.B: np.ndarray | None = None
        self.pca: PCA | None = None
        self.gps: list[tuple] = []
        self.coeff_resid_std: float = 0.0
        self.mean_C: np.ndarray | None = None
        self.wl: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, wl: np.ndarray):
        self.wl = np.asarray(wl, float)
        Y = np.asarray(Y, float)
        self.B = bspline_design(self.wl, n_knots=self.n_knots)
        C = spectra_to_coeffs(Y, self.B)
        self.mean_C = C.mean(axis=0)
        Cc = C - self.mean_C
        ncomp = min(self.rank, Cc.shape[0] - 1, Cc.shape[1])
        self.pca = PCA(n_components=ncomp, random_state=self.seed)
        Z = self.pca.fit_transform(Cc)
        recon = self.pca.inverse_transform(Z)
        self.coeff_resid_std = float(np.std(Cc - recon))
        self.gps = []
        for j in range(Z.shape[1]):
            self.gps.append(fit_gp(X, Z[:, j], self.alpha, self.seed + j))

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.pca is not None and self.B is not None and self.mean_C is not None
        n = len(X)
        ncomp = len(self.gps)
        Zmu = np.zeros((n, ncomp))
        Zvar = np.zeros((n, ncomp))
        for j, (gp, sx) in enumerate(self.gps):
            mu, std = predict_gp(gp, sx, X)
            Zmu[:, j] = mu
            Zvar[:, j] = std ** 2
        Cmu = Zmu @ self.pca.components_ + self.mean_C
        mean = coeffs_to_spectra(Cmu, self.B)
        load2 = self.pca.components_ ** 2
        Cvar = Zvar @ load2 + self.coeff_resid_std ** 2
        # propagate to wavelength: Var(Bc) ≈ diag(B @ diag(Cvar_row) @ B.T) approx elementwise
        # For each sample: var_λ = (B**2) @ cvar
        std = np.sqrt(np.maximum((self.B ** 2) @ Cvar.T, 0.0)).T
        return mean, std

    def sample(self, X: np.ndarray, n_samples: int = 20, rng: np.random.Generator | None = None) -> np.ndarray:
        """Posterior samples of latent spectra (no observation noise)."""
        rng = rng or np.random.default_rng(self.seed)
        assert self.pca is not None and self.B is not None and self.mean_C is not None
        n = len(X)
        ncomp = len(self.gps)
        Zmu = np.zeros((n, ncomp))
        Zstd = np.zeros((n, ncomp))
        for j, (gp, sx) in enumerate(self.gps):
            mu, std = predict_gp(gp, sx, X)
            Zmu[:, j] = mu
            Zstd[:, j] = std
        out = np.zeros((n_samples, n, self.B.shape[0]))
        for s in range(n_samples):
            Z = Zmu + Zstd * rng.normal(size=(n, ncomp))
            C = Z @ self.pca.components_ + self.mean_C
            # residual coeff noise
            C = C + rng.normal(scale=self.coeff_resid_std, size=C.shape)
            out[s] = coeffs_to_spectra(C, self.B)
        return out
