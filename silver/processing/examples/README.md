# Silver (Ag NP) — цель по λ и FWHM

Готовый `TargetSpec` под коллоидное серебро:

- положение пика ≈ **411 nm**
- ширина (FWHM) ≈ **70 nm** (не шире 80)
- интенсивность ≈ **1.2** (не ниже 0.9)

| Файл | Зачем |
|------|--------|
| `ag_np_target_objective.py` | проверить score на синтетическом пике (без железа) |
| `ag_np_campaign_snippet.py` | вставка в notebook рядом с Lab / RecipeGen |
| `../../docs/SILVER_UVVIS_TARGET.md` | описание алгоритма |

```bat
cd C:\Users\kupriianenko\Desktop\mf_supervisor
python examples\silver\ag_np_target_objective.py
```
