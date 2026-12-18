# -*- coding: utf-8 -*-
"""Closed-loop UV–Vis campaign: Lab / Objective / Optimizer."""

from .campaign import ClosedLoopCampaign, CampaignConfig
from .lab import (
    LabConfig,
    LabExecutor,
    LabStage,
    PointResult,
    default_stages,
    wash,
    wait,
    blank,
    synthesis,
    measure,
)
from .objective import (
    ObjectiveConfig,
    SpectrumObjective,
    SpectrumFeatures,
    TargetSpec,
    compute_match_score,
)
from .optimizer import (
    Optimizer,
    StopCriteria,
    RandomSearchOptimizer,
    RecipeGenOptimizer,
)
from .flow_rules import FlowRules
from .chemistry import ChemistrySpec
from .ports import HeadPorts, normalize_port
from .spectrum import (
    load_spectrum_mean,
    peak_features,
    parse_spectrum_file,
    intensity_at_wavelength,
)

__all__ = [
    "ClosedLoopCampaign",
    "CampaignConfig",
    "LabConfig",
    "LabExecutor",
    "LabStage",
    "PointResult",
    "default_stages",
    "wash",
    "wait",
    "blank",
    "synthesis",
    "measure",
    "ObjectiveConfig",
    "SpectrumObjective",
    "SpectrumFeatures",
    "TargetSpec",
    "compute_match_score",
    "Optimizer",
    "StopCriteria",
    "RandomSearchOptimizer",
    "RecipeGenOptimizer",
    "FlowRules",
    "ChemistrySpec",
    "HeadPorts",
    "normalize_port",
    "load_spectrum_mean",
    "peak_features",
    "parse_spectrum_file",
    "intensity_at_wavelength",
]
