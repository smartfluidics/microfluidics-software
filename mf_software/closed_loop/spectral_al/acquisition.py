# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .metrics import cosine_distance, min_dist_to_set, weighted_l2
from .models import SplineICMGP
from .hierarchical import HierarchicalSpectralModel
from .shape_intensity import ShapeIntensityModel, alive_mask_peak_baseline


def sobol_candidates(n: int, dim: int, seed: int = 0, min_sum: float = 0.0) -> np.ndarray:
    """Sobol in unit cube → free-norm simplex-ish via normalization to sum=1, Ag>=0."""
    eng = qmc.Sobol(d=dim, scramble=True, seed=seed)
    U = eng.random(n)
    # map to positive shares and normalize (Dirichlet-like via normalization)
    U = np.maximum(U, 1e-6)
    X = U / U.sum(axis=1, keepdims=True)
    return X


def sobol_candidates_alive_prior(
    n: int,
    X_alive: np.ndarray,
    *,
    seed: int = 0,
    on_eps: float = 0.02,
    ag_always: bool = True,
) -> np.ndarray:
    """
    Candidates that mimic *empirical* on/off pattern of alive recipes.

    For each optional channel, P(on) = fraction of alive rows with x_i > on_eps.
    Active channels get a Sobol simplex share; off channels stay 0.
    No hand-set k / λ·k — sparsity comes from the data.
    """
    X_alive = np.asarray(X_alive, float)
    dim = X_alive.shape[1]
    if len(X_alive) == 0:
        return sobol_candidates(n, dim, seed=seed)
    p_on = (X_alive > on_eps).mean(axis=0)
    p_on = np.clip(p_on, 0.05, 0.95)
    if ag_always:
        p_on[0] = 1.0
    rng = np.random.default_rng(seed)
    eng = qmc.Sobol(d=dim, scramble=True, seed=seed + 7)
    U = np.maximum(eng.random(n), 1e-6)
    out = np.zeros((n, dim), float)
    for i in range(n):
        on = rng.random(dim) < p_on
        if ag_always:
            on[0] = True
        if not np.any(on):
            on[0] = True
        u = U[i].copy()
        u[~on] = 0.0
        s = u.sum()
        if s <= 0:
            u = np.zeros(dim)
            u[0] = 1.0
        else:
            u = u / s
        out[i] = u
    return out


def make_probe(
    X_ref: np.ndarray,
    *,
    n: int = 800,
    seed: int = 0,
    min_dist: float = 0.05,
    ag_min: float | None = None,
) -> np.ndarray:
    """Fixed Sobol probe for global unc / EVR (same spirit as uncertainty_trajectory)."""
    probe = sobol_candidates(n, X_ref.shape[1], seed=seed)
    d0 = np.linalg.norm(probe[:, None, :] - X_ref[None, :, :], axis=2).min(axis=1)
    probe = probe[d0 >= min_dist]
    if ag_min is None:
        ag_min = max(float(np.quantile(X_ref[:, 0], 0.05)), 0.05)
    probe = probe[probe[:, 0] >= ag_min]
    return probe


def _gp_posterior_cross_blocks(gp, sx, X_a: np.ndarray, X_b: np.ndarray):
    """
    Posterior cov blocks for stacked [Xa; Xb] under a fitted GP.
    Returns Ka_diag (na,), Kab (na, nb), Kb_diag (nb,).

    NumpyGP owns its scaler → pass raw X. sklearn-style GP expects already-scaled X.
    """
    X_all = np.vstack([X_a, X_b])
    if hasattr(gp, "sx"):
        # closed_loop.spectral_al.numpy_gp.NumpyGP
        _, cov = gp.predict(X_all, return_cov=True)
    else:
        Xs = sx.transform(X_all)
        _, cov = gp.predict(Xs, return_cov=True)
    na = len(X_a)
    Ka = cov[:na, :na]
    Kb = cov[na:, na:]
    Kab = cov[:na, na:]
    return np.maximum(np.diag(Ka), 1e-12), Kab, np.maximum(np.diag(Kb), 1e-12)


def score_global_evr(
    model: HierarchicalSpectralModel,
    cand: np.ndarray,
    probe: np.ndarray,
    w_shape: np.ndarray | None = None,
    *,
    alpha_gate: float = 0.25,
    alpha_I: float = 0.20,
    alpha_shape: float = 1.0,
    gamma_dead: float = 0.15,
    max_cand_cov: int = 120,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Global expected variance reduction on a fixed probe (not local unc at x).

    Approximates one-step look-ahead without refitting LMC:
      - spatial correlations from gate / intensity GPs (posterior cov);
      - shape IG only strongly if fantasy-alive (p_alive); dead gets gamma_dead;
      - gate/I IG from correlation-weighted drop of current probe unc.

    Returns score (higher = more expected drop of global unc) and debug parts.
    """
    cand = np.asarray(cand, float)
    probe = np.asarray(probe, float)
    if len(cand) == 0 or len(probe) == 0:
        empty = np.zeros(len(cand))
        return empty, {"evr_shape": empty, "evr_gate": empty, "evr_I": empty, "p_alive": empty}

    u_s0 = model.uncertainty_shape(probe, w_shape)
    u_g0 = model.uncertainty_gate(probe)
    u_I0 = model.uncertainty_intensity(probe)

    # Cap cov size for sklearn O(n^2); keep diverse subset if needed
    if len(cand) > max_cand_cov:
        # keep high local unc_al seeds + random fill for coverage
        local = model.uncertainty_al(cand, w_shape, alpha_gate=0.4, alpha_I=0.3, alpha_shape=1.0)
        top = np.argsort(-local)[: max_cand_cov // 2]
        rest = np.setdiff1d(np.arange(len(cand)), top)
        rng = np.random.default_rng(0)
        fill = rng.choice(rest, size=min(len(rest), max_cand_cov - len(top)), replace=False)
        idx = np.unique(np.concatenate([top, fill]))
        # score only subset then map back — caller usually has <<120 after filters
        cand_use = cand[idx]
        use_idx = idx
    else:
        cand_use = cand
        use_idx = np.arange(len(cand))

    p_alive = np.clip(model.alive_weight(cand_use), 0.0, 1.0)

    # Correlations from gate GP (chemistry classifier geometry)
    Ka, Kab, Kb = _gp_posterior_cross_blocks(
        model.gate_gp, model.gate_sx, cand_use, probe
    )
    corr_g = Kab / np.sqrt(Ka[:, None] * Kb[None, :])
    corr_g = np.clip(corr_g, -1.0, 1.0)
    c2_g = corr_g ** 2

    # Intensity GP (all-data) for I-channel geometry
    Ka_I, Kab_I, Kb_I = _gp_posterior_cross_blocks(
        model.intensity_gp_all, model.intensity_sx_all, cand_use, probe
    )
    corr_I = Kab_I / np.sqrt(Ka_I[:, None] * Kb_I[None, :])
    corr_I = np.clip(corr_I, -1.0, 1.0)
    c2_I = corr_I ** 2

    # Expected drop of mean probe unc_shape:
    # alive fantasy ≈ full corr² reduction of current gated shape unc;
    # dead fantasy ≈ small gate-mediated reduction only.
    w_al = p_alive[:, None]
    red_shape = (w_al + (1.0 - w_al) * gamma_dead) * c2_g * u_s0[None, :]
    evr_shape = red_shape.mean(axis=1)

    red_gate = c2_g * u_g0[None, :]
    evr_gate = red_gate.mean(axis=1)

    red_I = c2_I * u_I0[None, :]
    evr_I = red_I.mean(axis=1)

    score_use = alpha_shape * evr_shape + alpha_gate * evr_gate + alpha_I * evr_I

    score = np.zeros(len(cand), float)
    parts_s = np.zeros(len(cand), float)
    parts_g = np.zeros(len(cand), float)
    parts_I = np.zeros(len(cand), float)
    parts_p = np.zeros(len(cand), float)
    score[use_idx] = score_use
    parts_s[use_idx] = evr_shape
    parts_g[use_idx] = evr_gate
    parts_I[use_idx] = evr_I
    parts_p[use_idx] = p_alive
    # candidates not in cov subset: fallback local unc scaled small so they can still win if subset miss
    if len(use_idx) < len(cand):
        miss = np.ones(len(cand), dtype=bool)
        miss[use_idx] = False
        local = model.uncertainty_al(
            cand[miss], w_shape, alpha_gate=alpha_gate, alpha_I=alpha_I, alpha_shape=alpha_shape
        )
        score[miss] = 0.25 * local / max(float(local.max()), 1e-12) * max(float(score_use.max()), 1e-12)

    return score, {
        "evr_shape": parts_s,
        "evr_gate": parts_g,
        "evr_I": parts_I,
        "p_alive": parts_p,
        "probe_unc_shape_mean": np.full(len(cand), float(u_s0.mean())),
        "probe_unc_gate_mean": np.full(len(cand), float(u_g0.mean())),
        "probe_unc_I_mean": np.full(len(cand), float(u_I0.mean())),
    }


def filter_candidates(Xcand: np.ndarray, Xobs: np.ndarray, min_dist: float) -> np.ndarray:
    keep = []
    for i, x in enumerate(Xcand):
        d = np.linalg.norm(Xobs - x[None, :], axis=1).min()
        if d >= min_dist:
            keep.append(i)
    return Xcand[np.array(keep, int)] if keep else Xcand[:0]


def score_uncertainty(model: SplineICMGP, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Legacy: integrated predictive variance of a single spectral GP."""
    _, std = model.predict(X)
    if w is None:
        w = np.ones(std.shape[1])
    return np.sum((std ** 2) * w[None, :], axis=1)


def score_uncertainty_shape(
    model: ShapeIntensityModel | HierarchicalSpectralModel,
    X: np.ndarray,
    w: np.ndarray | None = None,
) -> np.ndarray:
    """Primary AL score: uncertainty of spectral *shape* (gated in hierarchical)."""
    return model.uncertainty_shape(X, w=w)


def score_uncertainty_hierarchical(
    model: HierarchicalSpectralModel,
    X: np.ndarray,
    w: np.ndarray | None = None,
    *,
    alpha_gate: float = 0.5,
    alpha_I: float = 0.3,
    alpha_shape: float = 1.0,
) -> np.ndarray:
    """AL: gated shape unc + gate entropy + intensity unc."""
    return model.uncertainty_al(
        X, w, alpha_gate=alpha_gate, alpha_I=alpha_I, alpha_shape=alpha_shape
    )


def score_novelty(
    model: SplineICMGP,
    X: np.ndarray,
    Yobs: np.ndarray,
    n_samples: int = 20,
    metric: str = "cosine",
    seed: int = 0,
    aggregate: str = "mean",
) -> np.ndarray:
    samples = model.sample(X, n_samples=n_samples, rng=np.random.default_rng(seed))
    # samples: (S, N, L)
    S, N, _ = samples.shape
    scores = np.zeros((S, N))
    for s in range(S):
        for i in range(N):
            scores[s, i] = min_dist_to_set(samples[s, i], Yobs, metric=metric)
    if aggregate == "q90":
        return np.quantile(scores, 0.9, axis=0)
    return scores.mean(axis=0)


def score_novelty_signal(
    model: ShapeIntensityModel,
    X: np.ndarray,
    n_samples: int = 12,
    seed: int = 0,
    aggregate: str = "mean",
) -> np.ndarray:
    """
    Novelty in (shape, log-intensity) space.
    Same shape + different brightness = distinct signal.
    """
    return model.novelty_signal(X, n_samples=n_samples, seed=seed, aggregate=aggregate)


def _fantasy_alive_spectrum(
    model: HierarchicalSpectralModel,
    x: np.ndarray,
    wl: np.ndarray,
    *,
    height_thr: float = 0.08,
    rel_thr: float = 0.35,
) -> np.ndarray:
    """Synthetic alive Y(λ) for look-ahead: pred spectrum, else mean alive shape."""
    S_mu, _, I_mu, _, _ = model.predict_spectrum(np.asarray(x, float)[None, :])
    I = max(float(I_mu[0]), float(model.I_thr) * 1.25)
    y = np.asarray(S_mu[0], float) * I
    if alive_mask_peak_baseline(
        y[None, :], wl, height_thr=height_thr, rel_thr=rel_thr
    )[0]:
        return y
    if len(model.S_alive) > 0:
        return np.asarray(model.S_alive.mean(axis=0), float) * max(I, 0.5)
    # last resort: small LSPR bump so peak-gate passes
    y = np.full(len(wl), 0.05, float)
    m = (wl >= 400.0) & (wl <= 450.0)
    y[m] += 0.25
    return y


def _fantasy_dead_spectrum(wl: np.ndarray) -> np.ndarray:
    """Flat continuum — dead under peak-baseline gate."""
    return np.full(len(wl), 0.06, float)


def _probe_unc_means(
    model: HierarchicalSpectralModel,
    probe: np.ndarray,
    w_shape: np.ndarray | None,
    *,
    alpha_gate: float,
    alpha_I: float,
    alpha_shape: float,
) -> tuple[float, float, float, float]:
    u_s = model.uncertainty_shape(probe, w_shape)
    u_g = model.uncertainty_gate(probe)
    u_I = model.uncertainty_intensity(probe)
    u_al = alpha_shape * u_s + alpha_gate * u_g + alpha_I * u_I
    return float(u_s.mean()), float(u_g.mean()), float(u_I.mean()), float(u_al.mean())


def score_lmc_fantasy_rerank(
    model: HierarchicalSpectralModel,
    X: np.ndarray,
    Y: np.ndarray,
    wl: np.ndarray,
    cand: np.ndarray,
    approx_score: np.ndarray,
    probe: np.ndarray,
    w_shape: np.ndarray | None = None,
    *,
    topk: int = 8,
    steps: int = 80,
    seed: int = 0,
    alpha_gate: float = 0.25,
    alpha_I: float = 0.20,
    alpha_shape: float = 1.0,
    height_thr: float = 0.08,
    rel_thr: float = 0.35,
    I_thr: float = 0.15,
) -> tuple[np.ndarray, dict]:
    """
    Stage-2 look-ahead: short hierarchical retrain with fantasy alive/dead spectra.

    Only reranks approx top-k. Returns full-length score array ( -inf outside top-k )
    and a debug table for those k.
    """
    cand = np.asarray(cand, float)
    approx_score = np.asarray(approx_score, float)
    n = len(cand)
    out = np.full(n, -np.inf, float)
    if n == 0 or topk <= 0:
        return out, {"rows": []}

    k = min(int(topk), n)
    top = np.argsort(-approx_score)[:k]

    u_s0, u_g0, u_I0, u_al0 = _probe_unc_means(
        model, probe, w_shape, alpha_gate=alpha_gate, alpha_I=alpha_I, alpha_shape=alpha_shape
    )
    print(
        f"LMC fantasy baseline probe: shape={u_s0:.3f} gate={u_g0:.4f} "
        f"I={u_I0:.4f} al={u_al0:.3f}  topk={k} steps={steps}"
    )

    p_alive_all = np.clip(model.alive_weight(cand), 0.0, 1.0)
    rows = []
    fit_kw = dict(
        I_thr=I_thr,
        height_thr=height_thr,
        rel_thr=rel_thr,
        steps=steps,
        seed=seed,
        rbf_centers=24,
        rank=3,
    )

    for rank, j in enumerate(top):
        x = cand[j]
        p_al = float(p_alive_all[j])
        y_alive = _fantasy_alive_spectrum(
            model, x, wl, height_thr=height_thr, rel_thr=rel_thr
        )
        y_dead = _fantasy_dead_spectrum(wl)

        def _fit_delta(y_fant: np.ndarray) -> tuple[float, float, float, float]:
            X2 = np.vstack([X, x[None, :]])
            Y2 = np.vstack([Y, y_fant[None, :]])
            m2 = HierarchicalSpectralModel.fit(X2, Y2, wl, **fit_kw)
            s1, g1, i1, a1 = _probe_unc_means(
                m2, probe, w_shape, alpha_gate=alpha_gate, alpha_I=alpha_I, alpha_shape=alpha_shape
            )
            return u_s0 - s1, u_g0 - g1, u_I0 - i1, u_al0 - a1

        print(f"  fantasy [{rank+1}/{k}] cand={j} p_alive={p_al:.2f} …", flush=True)
        ds_a, dg_a, di_a, da_a = _fit_delta(y_alive)
        ds_d, dg_d, di_d, da_d = _fit_delta(y_dead)

        evr_s = p_al * ds_a + (1.0 - p_al) * ds_d
        evr_g = p_al * dg_a + (1.0 - p_al) * dg_d
        evr_I = p_al * di_a + (1.0 - p_al) * di_d
        evr = alpha_shape * evr_s + alpha_gate * evr_g + alpha_I * evr_I
        out[j] = evr
        row = {
            "rank_approx": int(rank),
            "cand_idx": int(j),
            "p_alive": p_al,
            "evr_lmc": float(evr),
            "evr_shape": float(evr_s),
            "evr_gate": float(evr_g),
            "evr_I": float(evr_I),
            "d_shape_alive": float(ds_a),
            "d_shape_dead": float(ds_d),
            "approx_score": float(approx_score[j]),
            "n_on": int((x > 1e-6).sum()),
        }
        rows.append(row)
        print(
            f"    EVR_lmc={evr:.4f}  shape={evr_s:.4f} "
            f"(alive_ds={ds_a:.4f} dead_ds={ds_d:.4f})",
            flush=True,
        )

    return out, {
        "rows": rows,
        "baseline": {"u_shape": u_s0, "u_gate": u_g0, "u_I": u_I0, "u_al": u_al0},
        "top_idx": [int(i) for i in top],
    }


def score_hybrid(
    novel: np.ndarray,
    unc: np.ndarray,
    div: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.3,
    gamma: float = 0.2,
) -> np.ndarray:
    def _z(v):
        v = np.asarray(v, float)
        s = v.std()
        return (v - v.mean()) / s if s > 1e-12 else v * 0.0
    return alpha * _z(novel) + beta * _z(unc) + gamma * _z(div)


def input_diversity(Xcand: np.ndarray, Xobs: np.ndarray) -> np.ndarray:
    return np.array([np.linalg.norm(Xobs - x[None, :], axis=1).min() for x in Xcand], float)


def greedy_batch(scores: np.ndarray, Xcand: np.ndarray, batch: int, penalty: float = 0.5) -> list[int]:
    """Sequential greedy with local diversity penalty in input space."""
    chosen: list[int] = []
    live = scores.copy()
    for _ in range(min(batch, len(Xcand))):
        i = int(np.argmax(live))
        chosen.append(i)
        # penalize neighbors
        d = np.linalg.norm(Xcand - Xcand[i][None, :], axis=1)
        live = live - penalty * np.exp(-((d / 0.1) ** 2)) * np.std(scores)
        live[i] = -np.inf
    return chosen
