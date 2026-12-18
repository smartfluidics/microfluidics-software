# === ONE CELL: Bayes closed-loop (resume) ===
# Перед этим в ядре уже должны быть:
#   mf  — подключен (await mf.connect("COM12"))
#   ocean — подключен, mf.attach(response_devices=[ocean]), dark снят
#
# Не запускай camp.start() дважды. Управление: camp.pause() / camp.resume() / camp.stop()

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

# --- sanity: тот же mf, что подключали ---
assert "mf" in dir() and mf is not None, "сначала создай/подключи mf"
assert getattr(mf, "connected", False), "await mf.connect('COM12') — mf.connected должен быть True"
oceans = [d for d in (getattr(mf, "response_devices", None) or []) if type(d).__name__ == "OceanSpectrometer"]
assert oceans, "mf.attach(response_devices=[ocean])"
assert oceans[0].dark is not None, "await mf.signal_calibrate('dark')"

DRY = False  # живой MF + Ocean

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

FILL_SPEED = 100.0  # µL/s дозаправка шприцев (ScheduleRunner.fill_speed)

lab = LabExecutor(
    mf=mf,
    dry_run=DRY,
    config=LabConfig(
        reagents=chem.reagents,
        fill_speed=FILL_SPEED,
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

# Live objective (rescored points match this exactly):
# window 340–750, soft FWHM 70±10, hard gate fwhm_max=80, Itol=0.15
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
    n_no_improve=999,  # не рвать Bayes рано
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

print(
    "preflight:",
    "connected=", mf.connected,
    "| ocean=", len(oceans),
    "| dark=", oceans[0].dark is not None,
    "| fill_speed=", lab.config.fill_speed,
    "| window=", objective.config.window_nm,
    "| fwhm_max=", objective.config.target.fwhm_max,
)

# продолжить с диска (56+ точек). С нуля — camp.start()
camp.start(resume=True)
print("control:", camp.status())
