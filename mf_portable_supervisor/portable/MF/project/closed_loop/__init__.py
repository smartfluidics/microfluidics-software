# -*- coding: utf-8 -*-
"""Closed-loop UV–Vis campaign: Lab / Objective / Optimizer."""

# Windows conda+MKL: must pin BEFORE any scipy.linalg / sklearn import, else
# OpenMP layer hard-crash 0xC06D007F on PCA/GPR (handoff Matérn path).
import os as _os

_os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .campaign import ClosedLoopCampaign, CampaignConfig
from .syringe_budget import SyringeBudget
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
from .prescribed import PrescribedPointsOptimizer
from .aligned_pca_optimizer import AlignedPCAOptimizer
from .pilatus_objective import (
    XrayImageObjective,
    XrayObjectiveConfig,
    DualMeasureObjective,
    DualMeasureFeatures,
)
from .velocities import (
    PUMP_ORDER,
    load_prescribed_points,
    parse_selected_velocities_line,
    velocities_to_flows,
)
from .processor import process_spectrum
from .flow_rules import FlowRules
from .chemistry import ChemistrySpec
from .ports import HeadPorts, normalize_port
from . import handoff_setup  # сборка §11: ports/chem/lab/opt/camp
from .spectrum import (
    load_spectrum_mean,
    peak_features,
    parse_spectrum_file,
    intensity_at_wavelength,
)

# re-export pump order from paste for notebook convenience
from .spectral_al.paste import PUMP_ORDER as HAND_OFF_PUMP_ORDER  # noqa: F401

__all__ = [
    "ClosedLoopCampaign",
    "CampaignConfig",
    "SyringeBudget",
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
    "PrescribedPointsOptimizer",
    "AlignedPCAOptimizer",
    "XrayImageObjective",
    "XrayObjectiveConfig",
    "DualMeasureObjective",
    "DualMeasureFeatures",
    "PUMP_ORDER",
    "HAND_OFF_PUMP_ORDER",
    "load_prescribed_points",
    "parse_selected_velocities_line",
    "velocities_to_flows",
    "process_spectrum",
    "FlowRules",
    "ChemistrySpec",
    "HeadPorts",
    "normalize_port",
    "handoff_setup",
    "load_spectrum_mean",
    "peak_features",
    "parse_spectrum_file",
    "intensity_at_wavelength",
]
