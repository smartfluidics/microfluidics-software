# silver / data

Таблицы и состояние **кампании оптимизации серебра** (TargetSpec λ=411, FWHM=70).

| Файл | Содержание |
|------|------------|
| `points.csv` | Точки кампании |
| `history.csv` | История observe |
| `unique_ranked_by_score.csv` | Уникальные рецепты, ранжирование по score |
| `unique_rescored_I1p2.csv` | Rescore при I_target=1.2 |
| `unique_descriptors_full.csv` | Полные дескрипторы уникальных точек |
| `BEST_POINT.json` | Лучшая точка |
| `CONFIG.json` | Конфиг кампании / objective |
| `optimizer_state.json` / `state.json` | Состояние оптимизатора |
| `SUMMARY.txt` | Краткое резюме |

Спектры лежат рядом: `../spectra_mean/`, `../spectra_raw_best/`.
