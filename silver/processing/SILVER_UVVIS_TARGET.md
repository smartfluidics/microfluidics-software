# Silver (Ag NP) UV–Vis: цель по положению пика и ширине

Closed-loop для коллоидного серебра (Ag / ASC / KOH / CTAB → Ocean UV–Vis).

Оптимизатор **не** максимизирует сырую интенсивность, а подгоняет спектр к
`TargetSpec`: положение пика (λ), интенсивность и ширина (FWHM).

## Схема

```
ChemistrySpec → IHS → Lab (wash/blank/synth/measure)
                 → SpectrumObjective → match_score y ∈ [0,1]
                 → RecipeGenOptimizer (GP–EI) → следующая точка
```

Код цели: `closed_loop/objective.py` (`TargetSpec`, `mode="target"`).
Метрики пика: `closed_loop/spectrum.py` (`lambda_max`, `intensity_max`, `fwhm`).

## Рабочие параметры (paper / live)

| Параметр | Значение | Роль |
|---|---|---|
| `lambda_nm` | 411 | цель положения пика |
| `lambda_tol_nm` | 2 | мягкий допуск λ |
| `intensity` | 1.2 | мягкая цель I |
| `intensity_tol` | 0.15 | мягкий допуск I |
| `intensity_min` | 0.9 | нижний gate |
| `fwhm` | 70 | мягкая цель ширины |
| `fwhm_tol` | 10 | мягкий допуск FWHM |
| `fwhm_max` | 80 | верхний gate |
| `w_lambda` | 1.5 | вес положения |
| `w_intensity` | 1.5 | вес интенсивности |
| `w_fwhm` | 0.7 | вес ширины |
| `window_nm` | (340, 750) | окно анализа |
| `match_success` | 0.95 | порог «нашли» |

`match_score` = взвешенное мягкое совпадение (Gaussian) по активным термам;
Bayes **максимизирует** score.

## Пример без железа

См. `examples/silver/ag_np_target_objective.py`.

## Пример в кампании

См. ячейку «C: RecipeGen IHS→BO» в `closed_loop_run.ipynb` и
`examples/silver/ag_np_campaign_snippet.py`.
