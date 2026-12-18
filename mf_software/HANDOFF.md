# Handoff: mf_closed_loop (Aligned-PCA closed-loop)

Дата сборки: 2026-11-25.

## Запуск

1. Распаковать zip.  
2. `conda env create -f environment.yml` (или уже есть `bar2-helper`).  
3. `START.bat` → `closed_loop_run.ipynb`.  
4. Спектры Bayes* должны лежать / писаться в **`C:\share`**.

## Сборки

- **A** — повтор точек из `examples/bayes_first_points_replay.csv`  
- **B** — Aligned-PCA (`global_evr`, unc→plateau); спектры → `C:\share`  
- **C** — RecipeGen IHS→BO + `TargetSpec` (опционально)

## Констрейнты B (как на флешке / handoff)

- В AL: `filter_min_on_components` + `filter_export_consistent` (канал off или ≥10%)  
- `n_on≥3` free reagents после integer paste  
- В `AlignedPCAOptimizer`: paste с каналом <10% **отклоняется** (fallback), не «дожимается до 0»  
- TEOS=0, ASC=Ag, сумма → `chem.total_flow` (40)

## Артефакты

| Путь | Что |
|---|---|
| `C:\share\` | Bayes*/IHS*/chem спектры |
| `campaign_runs/aligned_pca/` | points/state/log кампании B |
| `campaign_runs/spectral_al_artifacts/al_rounds/aligned_pca/` | round_NNN (recipe/модель) |

## Тесты без железа

```bat
set PYTHONPATH=%CD%
python -m unittest tests.test_closed_loop tests.test_aligned_pca_loop tests.test_stop_and_replay tests.test_handoff_setup tests.test_prescribed_velocities -q
```
