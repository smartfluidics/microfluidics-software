# SAXS notebooks — как пользоваться (prescribed)

**UV Bayes notebook не менялся:** `closed_loop_run.ipynb`.

Новые файлы:

| Notebook | Режим | Папки |
|---|---|---|
| `closed_loop_saxs_run.ipynb` | только Pilatus | `scans/saxs_prescribed`, `campaign_runs/saxs_prescribed` |
| `closed_loop_dual_run.ipynb` | Ocean + Pilatus | `scans/dual_prescribed`, `scans/dual_prescribed/saxs`, `campaign_runs/dual_prescribed` |

Конфиг детектора: `pilatus_config.yml`  
План: `docs/PILATUS_SAXS_INTEGRATION_PLAN.md`  
Бекап: `Desktop\mf_supervised_lab_backup_20261207_164030` (+ zip code backup рядом)

### NFS `lima_data` (куда пишет SAXS)

На сервере: `10.4.2.4:/lima_data`  
На этом ПК: диск **`L:\`** (NFS).  
`C:\lima_data` через junction **нельзя** — Windows: «требуются локальные тома».

```powershell
cd C:\Users\kupriianenko\Desktop\mf_supervised_lab
.\scripts\setup_lima_nfs.ps1
```

Проверка в **том же** пользователе, где Jupyter: `dir L:\`  
(mount из elevated admin иногда не виден обычному сеансу — тогда смонтируй ещё раз без «другого» admin-only контекста / или работай из той сессии, где mount виден.)

В `pilatus_config.yml`:

- `image_path: /lima_data` — путь на стороне детектора  
- `local_root: L:\` — как видно с Windows  
- `remote_root: /lima_data` — переписывание путей  
- `archive_dir: scans/saxs_archive` — **локальная копия** после каждой съёмки (NFS может отвалиться)

Витрина: `heads.start_vitrine()` / `START_HUB.bat --viewer` → http://127.0.0.1:8765/  
Панель SAXS: редукция 2D→1D по Pauw/pyFAI (`closed_loop/saxs_reduce.py`):
mask → dark → background → solid-angle cos³2θ → (polarization) → I=Σs/ΣΩ → **log I(q)** [nm⁻¹].  
Геометрия и `beam_center` — в `pilatus_config.yml` → `geometry` (центр по центроиду образца **нельзя**).

Bayes в этих двух notebook **пока нет** — только повтор точек из CSV.

---

## Общие правила

1. Один Owner / одни COM — не параллель с другим Jupyter / `START_HUB.bat`.
2. Сначала `DRY=True` (fake TIFF / спектры без железа).
3. На бимлайне: `TANGO_HOST`, `pilatus.connect()`, dark/flat, потом `DRY=False`.
4. CSV очередь — как сборка A: `examples/bayes_first_points_replay.csv` (или свой).
5. Управление: `camp.start()` / `pause()` / `resume()` / `stop()`.
6. Продолжить после обрыва: `camp.start(resume=True)` (читает `state.json`).

---

## Только SAXS

1. Открой `closed_loop_saxs_run.ipynb`.
2. Connect Owner → attach Pilatus → `measure_mode=pilatus`.
3. В stages есть `blank()` — это **не** UV solvent, а **SAXS background** (`saxs_bg`) перед каждой точкой.
4. Objective = `XrayImageObjective` (`total_intensity` и др.).
5. `camp.start()`.

На точке: промывка → **background TIFF** `exp_NNN_background.tif` → синтез → … → **sample** `exp_NNN.tif`.

---

## Dual (SAXS + UV)

1. Открой `closed_loop_dual_run.ipynb`.
2. Attach Ocean **и** Pilatus → `measure_mode=both`.
3. Ocean dark обязателен; Pilatus dark/flat на бимлайне.
4. Stages с `blank()` — **Ocean solvent** (`uvvis_bg`) **и** **SAXS background** (`saxs_bg`) на той же стадии.
5. `measure()` → сначала UV (`uvvis=1`), settle, потом SAXS (`saxs=1`).
6. `DualMeasureObjective`: метрики `uv_*` + `saxs_*`, `y` = primary (`ocean` по умолчанию).

---

## Повтор точек (prescribed) — коротко

| Шаг | Действие |
|---|---|
| CSV | список рецептов / velocities |
| DRY | проверка путей и objective без Tango |
| Бой | dark/flat → `DRY=False` → `camp.start()` |
| Догон | тот же camp / kernel → `camp.start(resume=True)` |
| С нуля | новый `campaign_dir` или удали state, если очередь должна начаться заново |

UV Bayes по-прежнему только в `closed_loop_run.ipynb`.
