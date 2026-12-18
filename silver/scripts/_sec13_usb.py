# USB §13 — Bayes closed-loop (keep in sync with _bayes_start_cell.py)
from closed_loop import (
    ClosedLoopCampaign,
    CampaignConfig,
    LabConfig,
    LabExecutor,
    ObjectiveConfig,
    SpectrumObjective,
    TargetSpec,
    RecipeGenOptimizer,
    StopCriteria,
    ChemistrySpec,
    wash,
    wait,
    blank,
    synthesis,
    measure,
)

DRY = False  # False = живой mf + ocean

chem = ChemistrySpec(
    reagents={"Ag": 0, "ASC": 1, "KOH": 2, "CTAB": 3},
    total_flow=40.0,
    always_on=("Ag", "ASC"),
    ratios={"Ag": 1, "ASC": 1},
    min_fraction_if_on=0.10,
    bounds={"Ag": (4, 28), "ASC": (4, 28), "KOH": (0, 28), "CTAB": (0, 28)},
)
print(chem.describe())

gen = chem.make_recipe_gen(
    time=70,
    data_dir="campaign_runs/recipe_gen",
    minimize=False,
    random_state=42,
)

lab = LabExecutor(
    mf=mf,
    dry_run=DRY,
    config=LabConfig(
        reagents=chem.reagents,
        fill_speed=100.0,
        stages=[
            wash(40, flows={5: 20, 6: 20}),
            wash(70, flows={4: 40}),
            blank(),
            synthesis(70),
            wash(5, pump=4, speed=40),
            wait(180),
            measure(),
            wash(30, pump=4, speed=40),
        ],
        scans_dir="scans/campaign",
    ),
)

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

stop = StopCriteria(
    max_points=80,
    n_no_improve=999,
    eps=1e-3,
    maximize=True,
    target_y=0.95,
    target_tol=0.0,
)

optimizer = RecipeGenOptimizer(
    gen,
    n_init=30,
    stop=stop,
    history_path="campaign_runs/history.csv",
    chemistry=chem,
)

camp = ClosedLoopCampaign(
    lab=lab,
    objective=objective,
    optimizer=optimizer,
    config=CampaignConfig(campaign_dir="campaign_runs"),
)
camp.lab.mf = mf

# camp.start()                 # с нуля
camp.start(resume=True)        # продолжить с диска

print("control:", camp.status())
