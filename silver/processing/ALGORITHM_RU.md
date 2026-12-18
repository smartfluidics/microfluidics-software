# Closed-loop Bayesian optimization — подробное описание алгоритма

Пакет относится к кампании Ocean + Microfluidics (Ag/ASC/KOH/CTAB → UV–Vis),
closed-loop: рецепт → синтез → спектр → match_score → Bayes suggest.

---

## 1. Общая схема

```
ChemistrySpec (feasible flows)
        │
        ▼
IHS warm-start  (n_init = 30 уникальных)
        │
        ▼
для каждой точки:
  LabExecutor → schedule → MF.run → spectrum file
        │
        ▼
SpectrumObjective (окно 340–750 nm)
  → λ_max, I_max, FWHM, match_score y ∈ [0,1]
        │
        ▼
RecipeGenOptimizer.observe(x, y)
        │
        ▼
после IHS: numpy GP–EI Bayes (maximize y)
        │
        ▼
StopCriteria / ручная остановка
```

Фазы в `points.csv` / suggest metadata: `_phase = ihs | bo`.

---

## 2. Химические ограничения (ChemistrySpec)

Реагенты и каналы шприцев:
- Ag → 0, ASC → 1, KOH → 2, CTAB → 3

Фиксировано:
- **total_flow = 40 µL/min** (сумма четырёх потоков)
- **Ag : ASC = 1 : 1** (always_on)
- `min_fraction_if_on = 0.10` (если реагент «включён», не меньше 10% от total, кроме логики KOH/CTAB=0)
- bounds (µL/min): Ag,ASC ∈ [4, 28]; KOH,CTAB ∈ [0, 28]

Эффективная размерность поиска ≈ 3D (Ag задаёт ASC, KOH и CTAB свободны при сумме 40).

Время синтеза в рецепте: **70 s**. Дозаправка шприцев: **fill_speed = 100 µL/s**.

---

## 3. Objective / дескрипторы спектра

### 3.1. Извлечение пика
- Файл Ocean (mean по сканам) → `load_spectrum_mean`
- Окно анализа: **340–750 nm**
- Метрики: `lambda_max`, `intensity_max`, `fwhm`, `intensity_at_lambda`

### 3.2. TargetSpec (для paper rescore и актуальный старт-скрипт)

| Параметр | Значение | Роль |
|---|---|---|
| lambda_nm | **411** | цель пика |
| lambda_tol_nm | **2** | мягкий допуск λ |
| intensity | **1.2** | мягкая цель I (было 1.3 в раннем live) |
| intensity_tol | **0.15** | мягкий допуск I |
| intensity_at | peak | I берётся как I_max |
| intensity_min | **0.9** | жёсткий/мягкий gate снизу |
| fwhm | **70** | мягкая цель FWHM |
| fwhm_tol | **10** | мягкий допуск FWHM |
| fwhm_max | **80** | gate сверху |
| w_lambda | **1.5** | вес |
| w_intensity | **1.5** | вес |
| w_fwhm | **0.7** | вес |
| match_success | **0.95** | порог «успех» |

### 3.3. Мягкое совпадение (Gaussian)

```
soft_match(value, target, tol) = exp( -0.5 * ((value - target) / tol)^2 )
```

Gates:
- `gate_Imin`: 1 если I ≥ intensity_min, иначе soft ramp
- `gate_fwhm`: 1 если FWHM ≤ fwhm_max, иначе soft ramp

### 3.4. Итоговый score

Активные термы (пример):
`gate_Imin`, `gate_fwhm`, `lambda`, `intensity`, `fwhm`

```
y = Σ_k w_k * term_k  /  Σ_k w_k
```

`gates_ok = True`, если выполнены жёсткие проверки I ≥ 0.9 и FWHM ≤ 80.
Bayes **максимизирует** y (не минимизирует).

Пример best (n=68) при I_target=1.2:
- λ=411.9, I=1.195, FWHM=75.4 → **y ≈ 0.958** (≥ 0.95)

---

## 4. IHS warm-start

- `n_init = 30` (уникальных рецептов)
- Latin / IHS sampling в feasible space через `RecipeGen._ihs(n, exclude=...)`
- На resume: **не** переигрывать уже измеренные рецепты (exclude + seed scramble)
- Исторически до фикса были replay-дубликаты; после фикса fresh BO points — NEW

В unique-only анализе: **12 IHS-уникальных** + **32 BO-уникальных** = **44**.

---

## 5. Bayesian optimization (GP–EI) — детали

Реализация: `helper.RecipeGen._bayes` (pure numpy), вызывается из
`closed_loop.optimizer.RecipeGenOptimizer` через subprocess worker
(обход краша sklearn/scipy Cholesky `0xc06d007f`).

### 5.1. Обучение
1. Взять историю (X flows, y = match_score)
2. **Drop replays**: оставить первое измерение каждого уникального рецепта (round 6)
3. Масштаб X: `(X - low) / (high - low)` по bounds
4. Масштаб y: standardize (mean/std)
5. Ядро RBF:
   - `K_ij = var * exp(-0.5 * ||x_i - x_j||^2 / ls^2)`
   - `ls = 0.35` (в scaled-пространстве)
   - `var = 1.0`
   - `jitter = 1e-2` на диагонали
6. Cholesky → predictive `mu`, `std` на кандидатах

### 5.2. Acquisition — Expected Improvement (maximize)

```
y_best = max(y_train)
z = (mu - y_best) / std
EI = (mu - y_best) * Φ(z) + std * φ(z)
```

Каждый suggest:
- сэмплирует **4000** случайных feasible кандидатов
- выбирает argmax EI среди **ещё не виденных** (novelty)
- если все дубли — `_novel_random`

### 5.3. Что это даёт на графиках
- Exploration: точки на краю (KOH=0 / CTAB=0) с y≈0 — нормально для EI
- Exploitation: кластер около Ag≈5–6, KOH≈8–15, CTAB≈15–21
- После best (#38 unique / raw n=68) ещё несколько точек — подтверждение окрестности

---

## 6. StopCriteria (как было в стартовой ячейке)

- `max_points = 80`
- `n_no_improve = 999` (не рвать рано)
- `eps = 1e-3`
- `maximize = True`
- `target_y = 0.95`

Практически кампанию имеет смысл останавливать после hit ≥ 0.95 + несколько confirmation points.

---

## 7. Файлы данных в этом пакете

| Путь | Содержание |
|---|---|
| `data/points.csv` | все evaluations (вкл. исторические replays) |
| `data/unique_rescored_I1p2.csv` | только уникальные, y при I_target=1.2 |
| `data/unique_descriptors_full.csv` | расширенные дескрипторы + terms |
| `data/CONFIG.json` | все пороги/гиперпараметры |
| `data/history.csv` | optimizer history |
| `figures/` | fig1…fig5 (+fig4b), png+pdf |
| `spectra_mean/` | λ, A mean для каждой уникальной точки |
| `spectra_raw_best/` | сырой Ocean-файл best + top spectra |
| `scripts/_paper_figs_unique.py` | скрипт отрисовки |
| `scripts/_bayes_start_cell.py` | стартовая ячейка кампании |

---

## 8. Как перерисовать фигуры

Из корня исходного project (нужен `closed_loop` + пути к scans):

```bash
python _paper_figs_unique.py
```

Либо использовать `spectra_mean/*.csv` + `unique_descriptors_full.csv`
без железа.

---

## 9. Ключевой результат

- Уникальных рецептов: **44** (из ~74 evaluations)
- Best: unique **#38**, raw **n=68**
- Рецепт: Ag=ASC≈5.843, KOH≈7.832, CTAB≈20.482 µL/min
- При I_target=1.2: **y=0.958** (порог успеха 0.95 пройден)
