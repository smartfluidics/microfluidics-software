# microfluidics-software

ПО SmartFluidics: closed-loop микрофлюидика + UV–Vis / SAXS + portable-сборка.

Репозиторий специально разделён на **три независимые части**:

| Папка | Что внутри |
|-------|------------|
| [`mf_software/`](mf_software/) | Основной lab-код: DeviceOwner / supervisor, closed-loop, ноутбуки |
| [`portable/`](portable/) | Портативная сборка (свой Python на флешке), скрипты USB |
| [`silver/`](silver/) | Оптимизация серебра (λ + FWHM): обработка, данные кампании, спектры, фигуры |
| [`chip/`](chip/) | STL микрофлюидного чипа (`Zag008x2.stl`) + описание из статьи |

Каждая папка имеет свой `README.md`.

## Быстрый старт

**Lab (ПК с conda/pip):**
```bat
cd mf_software
pip install -r requirements.txt
:: открой closed_loop_run.ipynb
```

**Portable (флешка / свой runtime):**
```bat
cd portable
:: собрать runtime один раз: make_portable.bat
portable\MF\START_MF.bat
```

**Серебро (цель по положению и ширине пика):**
```bat
cd silver
:: см. silver/README.md
:: код цели живёт в mf_software/closed_loop/objective.py (TargetSpec)
:: данные кампании — в silver/data/
```

**Чип (STL):**
```bat
cd chip
:: Zag008x2.stl — DLP chip; см. chip/README.md
```

## Что не лежит в git

- `portable/**/runtime/` (~1.3 GB Python) — собирается `make_portable.bat`
- живые `scans/`, `campaign_runs/`, COM-конфиги `mf_heads.json`
