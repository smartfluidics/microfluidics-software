# -*- coding: utf-8 -*-
"""
Тонкие хелперы сборки. Вся логика «что менять» — в notebook-блоках.

TEOS: не входит в ChemistrySpec (не подаём в Bayes). В paste/flows всегда 0.
"""
from __future__ import annotations

from pathlib import Path

from .aligned_pca_optimizer import AlignedPCAOptimizer
from .campaign import CampaignConfig, ClosedLoopCampaign
from .chemistry import ChemistrySpec
from .lab import LabConfig, LabExecutor, LabStage, blank, measure, synthesis, wait, wash
from .objective import ObjectiveConfig, SpectrumObjective
from .optimizer import StopCriteria
from .prescribed import PrescribedPointsOptimizer
from .spectral_al.paste import PUMP_ORDER

# Насосы на железе (порядок paste). TEOS — только порт, не переменная Bayes.
LAB_PUMPS = list(PUMP_ORDER)  # TEOS, Ag, ASC, Cit, PVP, PEG, KOH, CTAB
# Переменные химии / Bayes (без TEOS)
CHEM_REAGENTS = ["Ag", "ASC", "Cit", "PVP", "PEG", "KOH", "CTAB"]

__all__ = [
    "PUMP_ORDER",
    "LAB_PUMPS",
    "CHEM_REAGENTS",
    "default_ports",
    "default_chemistry",
    "make_stages",
    "make_lab",
    "make_objective",
    "make_prescribed_optimizer",
    "make_aligned_pca_optimizer",
    "make_campaign",
]


def default_ports() -> dict[str, tuple[str, int]]:
    """Порты: A0..A7 = LAB_PUMPS; B0..B2 = W1..W3."""
    ports = {name: ("A", i) for i, name in enumerate(LAB_PUMPS)}
    ports["W1"] = ("B", 0)
    ports["W2"] = ("B", 1)
    ports["W3"] = ("B", 2)
    return ports


def default_chemistry(*, total_flow: float = 40.0) -> ChemistrySpec:
    """
    Химия для Bayes / canonicalize (без TEOS).

    Меняй в notebook: always_on, ratios, min_fraction_if_on, total_flow.
    """
    return ChemistrySpec(
        reagents=list(CHEM_REAGENTS),
        total_flow=float(total_flow),
        always_on=("Ag", "ASC"),
        ratios={"Ag": 1.0, "ASC": 1.0},
        min_fraction_if_on=0.10,
        # без bounds — нет max на насос; только 0 или ≥10% и сумма = total
    )


def make_stages(
    *,
    synth_s: float,
    wash_s: float = 15.0,
    wash_flow: float = 25.0,
    wait_s: float = 10.0,
) -> list[LabStage]:
    return [
        wash(float(wash_s), flows={"W1": float(wash_flow)}),
        blank(),
        synthesis(float(synth_s)),
        wait(float(wait_s)),
        measure(),
    ]


def make_lab(
    heads,
    *,
    ports: dict,
    stages: list[LabStage],
    scans_dir: str,
    dry_run: bool = False,
) -> LabExecutor:
    """Lab: железо + протокол. reagents/head_roles/n_channels — из ports."""
    return LabExecutor(
        heads=heads,
        primary_head="A",
        dry_run=bool(dry_run),
        config=LabConfig(
            ports=ports,
            fill_speed=100.0,
            stages=list(stages),
            scans_dir=scans_dir,
        ),
    )


def make_objective() -> SpectrumObjective:
    """Лог спектра (λ, I). Не цель оптимизации."""
    return SpectrumObjective(
        ObjectiveConfig(
            mode="maximize",
            metrics=("lambda_max", "intensity_max"),
            primary="intensity_max",
            maximize=True,
            window_nm=(325.0, 850.0),
            require_finite_fwhm=False,
        )
    )


def make_prescribed_optimizer(
    *,
    csv: str | Path,
    chemistry: ChemistrySpec | None = None,
    total_flow: float | None = None,
) -> PrescribedPointsOptimizer:
    """Очередь точек из CSV. total_flow берётся из chemistry (один источник)."""
    return PrescribedPointsOptimizer(
        csv_path=csv,
        chemistry=chemistry,
        total_flow=total_flow,
        history_path="campaign_runs/replay/history.csv",
    )


def make_aligned_pca_optimizer(
    *,
    chem: ChemistrySpec,
    max_points: int = 40,
    acq_mode: str = "global_evr",
) -> AlignedPCAOptimizer:
    """
    Bayes Aligned-PCA (handoff). total_flow из chem; время синтеза — в Lab.

    acq_mode:
      - \"global_evr\" — режем probe unc (handoff)
      - \"local_unc\"  — локальная unc
    """
    gen = chem.make_recipe_gen(
        data_dir="campaign_runs/recipe_gen",
        random_state=42,
    )
    return AlignedPCAOptimizer(
        recipe_gen=gen,
        chemistry=chem,
        n_init=0,
        acq_mode=str(acq_mode),
        stop=StopCriteria(max_points=int(max_points)),
        history_path="campaign_runs/aligned_pca/history.csv",
        artifacts_dir="campaign_runs/spectral_al_artifacts/al_rounds/aligned_pca",
    )


def make_campaign(
    *,
    lab: LabExecutor,
    objective: SpectrumObjective,
    optimizer,
    campaign_dir: str,
) -> ClosedLoopCampaign:
    """Склеить Lab + Objective + Optimizer → ClosedLoopCampaign."""
    return ClosedLoopCampaign(
        lab=lab,
        objective=objective,
        optimizer=optimizer,
        config=CampaignConfig(
            campaign_dir=campaign_dir,
            close_status_while_running=False,
        ),
    )
