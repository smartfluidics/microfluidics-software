# silver / processing

Обработка спектра → метрики → `match_score` для оптимизации серебра.

## Файлы

| Путь | Зачем |
|------|--------|
| `ALGORITHM_RU.md` | Полное описание алгоритма кампании |
| `SILVER_UVVIS_TARGET.md` | Краткая шпаргалка TargetSpec |
| `examples/ag_np_target_objective.py` | Проверка score на синтетическом пике (без железа) |
| `examples/ag_np_campaign_snippet.py` | Вставка TargetSpec в кампанию |
| `code_snippets/` | Замороженные копии objective/spectrum/optimizer из paper-pack |

## Логика (коротко)

1. Средний спектр в окне 340–750 nm  
2. `lambda_max`, `intensity_max`, `fwhm`  
3. Мягкое совпадение (Gaussian) к целям λ / I / FWHM + gates  
4. `y = match_score` → Bayes (GP–EI) максимизирует y  

Каноническая реализация: `mf_software/closed_loop/objective.py`.
