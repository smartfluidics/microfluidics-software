# -*- coding: utf-8 -*-
"""Assumptions for Ag UV–Vis spectral active learning on chemixtry + IHS."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # mf_closed_loop repo root


@dataclass
class SpectralALConfig:
    # Paths — defaults for this PC (override in code or SPECTRAL_* env if needed)
    share_dir: Path = Path(r"C:\share")
    chemixtry_path: Path = ROOT / "spectral_share" / "chemixtry.txt"
    # 49 screening recipes: 40 kind=ihs + 9 kind=doe_sparse (IHS_0..48 on share)
    # Optional: if missing, build_dataset skips IHS (Bayes+chemixtry still train).
    ihs_recipes_csv: Path = ROOT / "spectral_share" / "ihs_40_relative_flows.csv"
    out_dir: Path = ROOT / "campaign_runs" / "spectral_al_artifacts"
    # Extra recipe roots (handoff rounds etc.), searched after out_dir/al_rounds
    extra_al_rounds: tuple[Path, ...] = ()

    # Fixed design base for AL trajectories / teachers (NOT Bayes).
    # Include doe_sparse so all 49 IHS-campaign spectra are in the base, not only 40.
    base_kinds: tuple[str, ...] = ("ihs", "doe_sparse", "chemixtry")

    # Wavelength grid for modeling (nm). Native files go ~154–884.
    # Working range for Ag UV–Vis / LSPR + NIR tail.
    wl_min: float = 325.0
    wl_max: float = 850.0
    wl_step: float = 1.0

    # LSPR / analysis windows
    lspr_lo: float = 380.0
    lspr_hi: float = 520.0
    tail_lo: float = 550.0
    tail_hi: float = 850.0

    # Alive gate: peak over linear baseline (anchors UV + NIR tail)
    # Tightened 2026-10: old (0.08, 0.35) let weak continuum through as "alive".
    alive_height_thr: float = 0.20
    alive_rel_thr: float = 0.50
    alive_amax_thr: float = 0.35  # also require raw max absorbance

    # Fixed univariate RBF basis along λ (baseline expansion)
    rbf_n_centers: int = 24
    rbf_width_factor: float = 1.0  # σ = width_factor * center spacing

    # Inputs: free-norm fractions of Ag,Cit,PVP,PEG,KOH,CTAB (ASC ignored / locked).
    # Spec asked for 5 params; real design is 6 free channels with ASC=Ag.
    free_names: tuple[str, ...] = ("Ag", "Cit", "PVP", "PEG", "KOH", "CTAB")

    # Models
    pca_components: tuple[int, ...] = (5, 10, 15, 20)
    n_spline_knots: tuple[int, ...] = (12, 20, 30)
    icm_ranks: tuple[int, ...] = (3, 5, 8)
    gp_alpha: float = 1e-4  # nugget (homoscedastic); noise & process inseparable (no replicates)
    random_seed: int = 0

    # Acquisition
    novelty_samples: int = 12
    candidate_sobol: int = 800
    min_input_dist: float = 0.05  # free-norm L2
    batch_size: int = 5
    # Global EVR (expected drop of probe unc) — primary next_point mode since v1.3
    acq_mode: str = "global_evr"  # "global_evr" | "local_unc"
    evr_probe_n: int = 800
    evr_alpha_shape: float = 1.0
    evr_alpha_gate: float = 0.25
    evr_alpha_I: float = 0.20
    evr_gamma_dead: float = 0.15  # fraction of shape-IG if fantasy-dead
    # Candidate mix: fraction drawn from alive on/off prior (rest plain Sobol)
    cand_alive_prior_frac: float = 0.5
    # Hybrid on top of EVR score
    hybrid_alpha_novelty: float = 0.25
    hybrid_beta_evr: float = 1.0
    hybrid_gamma_div: float = 0.20
    # Stage-2: short LMC/hierarchical fantasy retrain on approx top-k
    evr_lmc_topk: int = 8
    evr_lmc_steps: int = 80
    evr_lmc_enabled: bool = False

    # Replay
    replay_starts: tuple[int, ...] = (10, 16)
    replay_steps: int = 10

    notes: dict = field(default_factory=lambda: {
        "inputs": "6D free-norm (Ag,Cit,PVP,PEG,KOH,CTAB); ASC ratio treated as irrelevant / locked 1:1 at export",
        "noise": "No synthesis/measurement replicates → measurement and process noise not separable; use nugget + sensitivity",
        "chem_spectra": "Prefer *_48-49C_Absorbance* when multiple files; skip names without spectra (K3,R*,S5,X2)",
        "ihs_map": "IHS_N file ↔ batch_order N in ihs_40_relative_flows.csv (49 rows: 40 ihs + 9 doe_sparse); base_kinds includes doe_sparse",
        "factorization": "Y=I*s with I=Amax, s=Y/I; intensity is its own signal channel",
        "al_primary": "global EVR: expected drop of probe unc_shape (+gate/I), not local unc(x)",
        "al_local_legacy": "local unc_al = shape + 0.4 gate + 0.3 I (acq_mode=local_unc)",
        "novelty": "joint (shape cosine + scaled |Δlog I|) so bright≠dim",
        "cand_prior": "half Sobol simplex + half empirical on/off from alive train",
        "evr_lmc": "approx EVR shortlist → top-k hierarchical fantasy (alive/dead) probe Δunc",
        "rbf_al": "Preferred loop for NEW shapes: next_batch_rbf.py (SHAPE+SHAPE) + shape_diagnosis.py; see WORKFLOW_RBF_AL.md",
        "descriptors": "20 spectral axes + flow maps: analyze_descriptor_map.py / run_descriptor_map.bat → artifacts/descriptor_map/",
    })
