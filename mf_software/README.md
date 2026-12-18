# mf_software

Основной программный стек supervised microfluidics lab.

## Что это

Единый вход на железо через **DeviceOwner** (`supervised/owner.py` = `MFHeads`), поверх — closed-loop кампании UV–Vis / SAXS.

## Главные части

| Путь | Роль |
|------|------|
| `supervised/` | DeviceOwner, wire COM/A/B, status |
| `device_supervisor/` | retry / policy / facade |
| `closed_loop/` | Lab / Objective / Optimizer / campaign / spectral_al |
| `hub/` | HTTP-витрина статуса |
| `closed_loop_run.ipynb` | **основной ноутбук** кампании |
| `supervised_check.ipynb` | проверка owner / heads |
| `examples/` | CSV replay и пр. |
| `docs/` | архитектура, SAXS, серебро (кратко) |
| `tests/` | unit-тесты |

## Запуск

1. Python 3.11+ / conda (`environment.yml` или `requirements.txt`)
2. Скопируй `mf_heads.example.json` → `mf_heads.json` и пропиши COM
3. Открой `closed_loop_run.ipynb`

Hub (тот же Owner, не параллельно с notebook на тех же COM):

```bat
START_HUB.bat
```

## Серебро (λ + FWHM)

Код цели: `closed_loop/objective.py` (`TargetSpec`, `mode="target"`).  
Данные кампании и разбор — в соседней папке [`../silver/`](../silver/).

## Не коммитить локально

`mf_heads.json`, `scans/*`, `campaign_runs/*`, `logs/*`.
