# Closed-loop UV–Vis (краткая инструкция)

Автопилот: **IHS-пул → съёмка/обработка налету → Bayes → пока не стоп**.

Работает поверх MF + Ocean (`helper.py`, `ocean.py`). Не заменяет ручной CSV из §9–§10 ноутбука.

---

## Цикл одной точки

1. **Optimizer** предлагает состав `{реагент: скорость}`  
   - сначала очередь **IHS** (`n_init`)  
   - потом **Bayes** (по накопленным y)  
   - констрейнты — **`ChemistrySpec`** (вшиты в RecipeGen, одни для IHS и Bayes)
2. **Lab** собирает mini-schedule из `stages` и делает `mf.run`
3. Спектр → `scans/…`; результаты точки → `campaign_runs/`
4. **Objective** считает метрики → скаляр **y**
5. **observe(x, y)** → история; следующая итерация

**Blank** в каждой точке. **Dark** один раз до кампании (в цикле не переспрашивается).

**Управление:** `camp.start()` / `pause()` / `resume()` / `stop()` / `start(resume=True)`.

---

## Куда пишутся результаты

Папка кампании (`CampaignConfig.campaign_dir`, по умолчанию `campaign_runs/`):

| Файл | Что внутри |
|------|------------|
| **`points.csv`** | плоская таблица: `n`, flows (`x_*`), `y`, метрики (`m_*`), пути к спектрам, phase |
| **`state.json`** | все точки целиком + objective + stop_status |
| **`campaign.log`** | текстовый лог suggest / ok / fail |
| **`optimizer_state.json`** | снимок оптимизатора (если умеет) |
| **`schedules/exp_NNN.csv`** | mini-schedule каждой точки |
| **`history.csv`** | история RecipeGenOptimizer (если задан `history_path`) |

Спектры: `LabConfig.scans_dir` (напр. `scans/campaign/exp_001.txt`).

После запуска смотри абсолютный путь в логе: `results dir: …`.

---

## ChemistrySpec — единые констрейнты (IHS = Bayes)

Файл: **`closed_loop/chemistry.py`**.

```python
from closed_loop import ChemistrySpec

chem = ChemistrySpec(
    reagents={"Ag": 0, "ASC": 1, "Cit": 2, "PVP": 3},
    total_flow=40.0,
    always_on=("Ag", "ASC"),
    ratios={"Ag": 1, "ASC": 1},   # 1:2 → {"Ag": 1, "ASC": 2}
    min_fraction_if_on=0.10,
    bounds={"Ag": (4, 20), "ASC": (4, 20), "Cit": (0, 20), "PVP": (0, 20)},
)
gen = chem.make_recipe_gen(time=60, data_dir="campaign_runs/recipe_gen", minimize=False)
optimizer = RecipeGenOptimizer(gen, n_init=20, stop=stop, chemistry=chem)
```

`install()` вшивает total / ratios / always_on / min% в `RecipeGen._ok` — sampling не принимает чужие точки.
`FlowRules` оставлен как низкоуровневый helper / совместимость.

## Управление кампанией

```python
camp.start()              # фон, ячейка свободна
camp.pause()              # между точками (+ mf.pause)
camp.resume()
camp.stop()
camp.start(resume=True)   # продолжить points/optimizer с диска
camp.status()
```

---

## Протокол Lab (`stages`)

```python
from closed_loop import wash, wait, blank, synthesis, measure

stages = [
    wash(20, flows={7: 8}),
    blank(),          # solvent blank после промывки (не dark)
    synthesis(60),
    wait(5),
    wait(30),
    measure(),
    wash(40, pump=7, speed=10),
]
```

---

## Objective

**Максимизация одной метрики:**
```python
ObjectiveConfig(mode="maximize", primary="intensity_max", maximize=True, ...)
```

**Целевой спектр (λ / I / FWHM) → score 0…1:**
```python
ObjectiveConfig(
    mode="target",
    target=TargetSpec(
        lambda_nm=520.0, lambda_tol_nm=15.0,
        intensity=0.8, intensity_tol=0.15, intensity_min=0.5,
        fwhm_max=60.0,
    ),
)
```

---

## Optimizer

```python
RecipeGenOptimizer(gen, n_init=50, stop=stop, chemistry=chem, ...)
```

| Параметр | Смысл |
|----------|--------|
| `n_init` | размер IHS-пула |
| `max_points` | всего успешных точек (IHS+Bayes) |
| `n_no_improve` | стоп, если Bayes давно не улучшает |
| `chemistry` | `ChemistrySpec` (предпочтительно) |

Алгоритм: GP (Matern) + EI. При краше scipy → subprocess / IHS fallback.

---

## Запуск

1. Ноутбук `проверка.ipynb` → dark один раз (§7), потом **§13**
2. Сначала `DRY=True`, потом железо + `DRY=False`
3. Результаты: `campaign_runs/points.csv`, спектры: `scans/campaign/`

Тесты: `python -m unittest test_closed_loop.py`

---

## Файлы пакета

| Файл | Роль |
|------|------|
| `lab.py` | stages → schedule → run_one |
| `chemistry.py` | единые констрейнты → RecipeGen |
| `flow_rules.py` | canonicalize helper (ratios / total) |
| `objective.py` | спектр → метрики / match_score |
| `optimizer.py` | IHS + Bayes + save/load state |
| `campaign.py` | start/pause/resume/stop + persist |
| `spectrum.py` | парсер, peak, FWHM |
