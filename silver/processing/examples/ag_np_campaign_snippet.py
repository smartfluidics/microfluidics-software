# -*- coding: utf-8 -*-
"""
Snippet: Ag NP closed-loop with TargetSpec (position + width).

Paste into a notebook AFTER mf / ocean / ChemistrySpec / RecipeGen are ready.
Does not connect hardware by itself.
"""

from closed_loop import (
    ClosedLoopCampaign,
    CampaignConfig,
    ObjectiveConfig,
    SpectrumObjective,
    TargetSpec,
    RecipeGenOptimizer,
    StopCriteria,
)

# gen = chem.make_recipe_gen(...)   # already built upstream
# lab = LabExecutor(...)            # already built upstream

objective = SpectrumObjective(
    ObjectiveConfig(
        mode="target",
        target=TargetSpec(
            lambda_nm=411.0,
            lambda_tol_nm=2.0,
            intensity=1.2,
            intensity_tol=0.15,
            intensity_at="peak",
            intensity_min=0.9,
            fwhm=70.0,
            fwhm_tol=10.0,
            fwhm_max=80.0,
            w_lambda=1.5,
            w_intensity=1.5,
            w_fwhm=0.7,
        ),
        window_nm=(340.0, 750.0),
        match_success=0.95,
    )
)

optimizer = RecipeGenOptimizer(
    gen,  # noqa: F821 — provide from notebook
    n_init=30,
    chemistry=chem,  # noqa: F821
    stop=StopCriteria(max_points=80, n_no_improve=999, target_y=0.95),
    history_path="campaign_runs/silver_ag_target/history.csv",
)

camp = ClosedLoopCampaign(
    lab=lab,  # noqa: F821
    objective=objective,
    optimizer=optimizer,
    config=CampaignConfig(campaign_dir="campaign_runs/silver_ag_target"),
)

# camp.start()           # fresh
# camp.start(resume=True)
