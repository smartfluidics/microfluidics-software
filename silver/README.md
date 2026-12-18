# silver — оптимизация Ag NP (положение + ширина пика)

Отдельный пакет по **closed-loop Bayesian оптимизации серебра** по UV–Vis:

цель = пик около **λ = 411 nm**, ширина **FWHM ≈ 70 nm** (не шире 80), интенсивность ≈ 1.2.

Bayes максимизирует `match_score` ∈ [0, 1] к `TargetSpec`.

## Разделение внутри `silver/`

| Папка / файл | Содержание |
|--------------|------------|
| [`processing/`](processing/) | Как считается цель: алгоритм, сниппеты, примеры TargetSpec |
| [`data/`](data/) | Таблицы кампании: points, history, unique scores, best point, state |
| [`spectra_mean/`](spectra_mean/) | Усреднённые спектры точек |
| [`spectra_raw_best/`](spectra_raw_best/) | Сырые спектры лучших точек |
| [`figures/`](figures/) | Картинки paper-pack |
| [`schedules_unique/`](schedules_unique/) | Уникальные schedule/рецепты |
| [`scripts/`](scripts/) | Скрипты старта / фигур paper-pack |
| `PAPERPACK_README.md` | Исходный README paper-пакета |

## Где живой код в lab

Не дублируем весь closed-loop здесь. Канон в:

- [`../mf_software/closed_loop/objective.py`](../mf_software/closed_loop/objective.py) — `TargetSpec`, `compute_match_score`
- [`../mf_software/closed_loop/spectrum.py`](../mf_software/closed_loop/spectrum.py) — λ_max / I_max / FWHM
- [`../mf_software/closed_loop_run.ipynb`](../mf_software/closed_loop_run.ipynb) — сборка C (IHS→BO + TargetSpec)

Краткие копии/примеры: `processing/`.

## Рабочий TargetSpec (эта кампания)

| Параметр | Значение |
|----------|----------|
| `lambda_nm` | 411 |
| `lambda_tol_nm` | 2 |
| `intensity` | 1.2 |
| `intensity_min` | 0.9 |
| `fwhm` | 70 |
| `fwhm_tol` | 10 |
| `fwhm_max` | 80 |
| `window_nm` | 340–750 |
| `match_success` | 0.95 |

Подробно: [`processing/ALGORITHM_RU.md`](processing/ALGORITHM_RU.md), [`processing/SILVER_UVVIS_TARGET.md`](processing/SILVER_UVVIS_TARGET.md).
