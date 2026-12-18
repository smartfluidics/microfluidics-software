# План: Pilatus (SAXS) в mf_supervised_lab

**Статус:** фаза prescribed начата (2026-12-07).  
Добавлены `pilatus_detector.py`, `closed_loop/pilatus_objective.py`, routing `saxs`/`device_kinds`,  
notebooks `closed_loop_saxs_run.ipynb` + `closed_loop_dual_run.ipynb` (без Bayes).  
`closed_loop_run.ipynb` не менялся. См. `docs/SAXS_NOTEBOOKS_USAGE.md`.  
**Дата черновика:** 2026-12-01 · update 2026-12-07  
**Источник анализа (не мержить целиком):**  
`C:\Users\kupriianenko\Desktop\_SDL_saxs_review\`  
(`SDL saxs.zip` → `mf_closed_loop-feature-beamline` + `ksrs_pilatus_client-0.1.0-….whl`)

---

## 1. Цель

Добавить детектор Pilatus (Tango / `ksrs_pilatus_client`) в **текущую** схему с DeviceOwner / DeviceSupervisor / Hub так, чтобы:

1. Можно было работать **только Ocean** (как сейчас, UV-Vis / Aligned-PCA).
2. Можно было работать **только Pilatus** (SAXS-кампания).
3. Можно было работать **обоими** на одной точке (dual): синтез MF → измерение UV и/или SAXS по явной политике.
4. Ничего из текущего Bayes UV-Vis пути не сломать: COM, resume, `C:\share`, syringe budget, Hub-спектр.

Это **не** «влить feature-beamline поверх lab». Это **перенос тонкого адаптера** в нашу архитектуру.

---

## 2. Что уже есть в архиве (переиспользовать)

| Артефакт | Суть | Переносить? |
|---|---|---|
| `ksrs_pilatus_client` wheel | `PilatusCamera`: configure / expose→path / grab_image* | Да, как optional dep |
| `pilatus_detector.py` | `ResponseDevice`, dark/flat, blocking `on_acquire` | Да, **с доработками** (см. §5–6) |
| `closed_loop/pilatus_objective.py` | TIFF → метрики → `y` | Да, для SAXS/dual objective |
| `pilatus_config.yml` | device_name, exposure, threshold, paths | Да, как конфиг |
| unit/integration tests с моком | Хороший каркас | Да, адаптировать под Owner |
| весь старый `mf_closed_loop` корень / notebook / helper | До-supervisor мир | **Нет** — только читать как референс |

Контракт `ResponseDevice` у нас уже тот же (`response_device.py`). Pilatus в архиве правильно сел на этот слой — это сохраняем.

---

## 3. Жёсткие ограничения текущей системы (не забывать)

1. **Один COM-owner на процесс.** Hub/check/второй notebook рядом = смерть кампании. Pilatus на Tango COM не занимает, но второй Owner/Hub-процесс по-прежнему запрещён.
2. **`MF.signal_acquire` / `notify_response_devices("acquire")` сейчас шлёт ВСЕМ** в `response_devices`. Если просто `attach(ocean, pilatus)`, на каждом `uvvis=1` оба стрельнут. Для dual это может быть нужно; для «только UV» — катастрофа (Tango timeout / битые path / падение точки).
3. **Aligned-PCA учится на UV-спектрах `C:\share`.** TIFF Pilatus туда и в spectral AL **нельзя** подмешивать без отдельного пайплайна.
4. **Campaign preflight** ищет `OceanSpectrometer` на mf. На SAXS-only нельзя требовать Ocean dark; на UV-only нельзя требовать Pilatus.
5. **Hub spectrum pipeline** завязан на Ocean preview. Не пихать SAXS-картинку в тот же канал «как спектр».
6. Идёт / может идти live-кампания: любые правки `helper.py` / `lab.py` / `owner.py` / schedule — только после стопа и с тестами.

---

## 4. Самокритика предыдущего черновика решения

Что в первом наброске было слабо / опасно:

| Пробел | Почему плохо | Как исправляем в плане |
|---|---|---|
| «Сначала режим A: один детектор» как главный путь | Нужны **оба и по одному** с первого дизайна API, иначе потом ломать attach/schedule | Явный `MeasureMode`: `ocean` \| `pilatus` \| `both` + маршрутизация сигналов |
| Недооценка routing acquire | Главный риск сломать текущий Bayes | Отдельный слой routing **до** любых dual-тестов на железе |
| `asyncio.to_thread(expose)` вскользь | Мало: pause/stop во время экспозиции, timeout, кто владеет proxy, повторный connect | Отдельная фаза «non-blocking + cancel policy» |
| «SAXS = другой optimizer потом» | Dual без политики `y`/paths размажется | Явно: dual пишет два path; primary `y` конфигурируется; Aligned-PCA только от Ocean path |
| Перенос файлов «как в архиве» в корень lab | Легко задеть import path / notebook | Новые модули + optional import; feature flag default OFF |
| Hub «потом thumbnail» | Ок, но нужно запретить случайно слать image в spectrum SSE | Явный non-goal фазы 1–3 |
| Не зафиксирован контракт имён schedule | `uvvis` vs `saxs` vs оба | Таблица колонок и обратная совместимость |
| Не зафиксирован порядок dual acquire | Ocean и Pilatus одновременно на одном sample — гонки / разное settle | Последовательность + settle в конфиге |
| Риски Tango/PyTango в том же env что bar2-helper | Может сломать env кампании | Optional extra / отдельный marker; UV-кампания не импортирует tango при старте |

---

## 5. Целевой дизайн (осторожный)

### 5.1. Владение (DeviceOwner)

Расширить Owner по аналогии с Ocean, **не** делая второй процесс:

```text
heads.attach_ocean(ocean)      # как сейчас
heads.attach_pilatus(det)      # NEW: owner._pilatus, optional wire
heads.set_measure_mode(...)    # NEW: ocean | pilatus | both
```

Правила:

- Owner **хранит** ссылки на оба прибора всегда (если подключены).
- В `MF.response_devices` попадают **только** приборы, разрешённые текущим `measure_mode` (или routing игнорирует «чужие» — предпочтительнее явный attach set, см. §5.2).
- `connect` Pilatus = Tango proxy; **не** через DeviceSupervisor COM channel.
- `close` / shutdown сессии Owner закрывает оба.
- Повторный `attach_*` идемпотентен; смена mode без «тихого» второго expose.

### 5.2. Маршрутизация acquire (критичный кусок)

**Нельзя** оставить «все devices на любой acquire».

Предлагаемый контракт (обратная совместимость):

| Schedule / Lab | Кому `on_acquire` | Кому blank/dark |
|---|---|---|
| `uvvis=1` (как сейчас) | только Ocean, если mode∈{ocean, both} | Ocean |
| `saxs=1` (новая колонка) | только Pilatus, если mode∈{pilatus, both} | Pilatus flat/dark через calibrate_*, не путать с solvent blank |
| mode=`ocean`, нет saxs-колонок | поведение 1:1 как сегодня | как сегодня |
| mode=`pilatus` | Lab measure ставит `saxs=1` (и/или alias), **не** требует Ocean | Pilatus |
| mode=`both` | Lab measure: **сначала** один, потом другой (порядок в YAML), два path | оба calibrate до старта |

Реализация (выбрать одно и не плодить):

1. **Предпочтительно:** в `notify_response_devices` / `signal_acquire` передавать `device_kinds=` или фильтр по классу; Lab/schedule задаёт kind.
2. Альтернатива: два списка на MF — `response_devices_uvvis` / `response_devices_saxs` — больше ломки helper.

Обратная совместимость: если `saxs` колонки нет и mode=ocean — **байт-в-байт** текущий UV путь.

### 5.3. Blocking / event loop

Архивный `PilatusDetector.on_acquire` блокирует на `exposure_time`.

Обязательно до железа:

- Вызов `expose` (или start+wait) в `asyncio.to_thread` / executor из async signal path.
- Явный timeout ≥ exposure + margin.
- Политика pause/stop **во время** экспозиции: v1 = «дождаться конца кадра, потом остановиться» (как сейчас между points); не обещать mid-expose abort без поддержки Tango StopAcq + тестов.
- Supervisor Modbus poll не должен умирать из‑за блокировки loop (сейчас риск, если acquire на том же loop).

Ocean уже уводили в USB isolation — Pilatus должен получить **свой** non-block контракт, не копировать USB subprocess слепо (Tango — сеть).

### 5.4. Lab / paths / points

- UV: как сейчас (`C:\share\Bayes…` или `scans_dir`).
- SAXS: `pilatus_config.image_path` / `scans/pilatus` / путь детектора; в `PointRecord` поля минимум:
  - `sample_path` — primary для текущего objective (чтобы не ломать campaign.save);
  - `saxs_path` (meta) и/или `uvvis_path` при dual.
- `file_pattern` раздельный; **не** писать TIFF рядом с Bayes absorbance под теми же именами.

### 5.5. Objective / optimizer

| Mode | Objective | Optimizer |
|---|---|---|
| ocean | Spectrum / Aligned-PCA (как сейчас) | AlignedPCA / RecipeGen |
| pilatus | `XrayImageObjective` | Отдельный простой BO/random **сначала**; не Aligned-PCA |
| both | Конфиг: `primary_source: ocean|pilatus`; второй path только в metrics/meta | UV-Aligned-PCA **только** если primary=ocean; иначе не смешивать |

Запрет: кормить SAXS TIFF в `spectral_al` / dataset.npz UV.

### 5.6. Hub

Фазы 1–3: **не трогать** spectrum SSE под SAXS.  
Позже отдельный ключ snapshot `saxs: {last_path, status, exposure_s}` + опциональный preview.  
Никогда не подменять `spectrum` массивом картинки.

### 5.7. Конфиг

Один `pilatus_config.yml` (или секция в `sample_config.yml`):

- tango_host, device_name, exposure_time, nimages, threshold, image_path, file_pattern  
- measure_mode default: `ocean`  
- dual_order: `[ocean, pilatus]`  
- dual_settle_s between acquires  
- feature `enabled: false` по умолчанию  

Импорт `pilatus.api` / tango — только если enabled или явный attach.

---

## 6. Риски (чеклист перед каждой фазой)

1. Случайный dual-attach во время UV Bayes → ложные Tango errors / сдвиг tube / stop.  
2. Сломать `uvvis` парсер schedule → не стартует текущая кампания.  
3. Preflight «нет Ocean» на UV или «нет dark» на SAXS.  
4. PyTango / wheel ломает `bar2-helper` env.  
5. Blocking expose → Hub «мертвый», COM reconnect storms.  
6. Пути: detector пишет на машину бимлайна, а lab читает локально — нужен `local_root` / share mount (есть в API клиента).  
7. Dark/flat Pilatus ≠ solvent blank Ocean; не вызывать не тот calibrate.  
8. Resume: state со `sample_path` спектров vs TIFF — не перепутать objective при resume.  
9. Тесты с моком зелёные, на реальном Tango — emulator/demo отдельно.  
10. Документация notebook: enroll/save, START_HUB, check — не размножать вторые connect.

---

## 7. Фазы внедрения (строго по порядку)

Каждая фаза: ветка → тесты → ручной smoke → merge.  
**Между фазами можно остановить и откатить.** Код в main lab не включать, пока фаза не закрыта чеклистом.

### Фаза 0 — подготовка (без поведения)

- [ ] Кампания остановлена / нет live Owner на тех же правках.  
- [ ] Ветка от актуального `mf_supervised_lab`.  
- [ ] Скопировать в ветку (не «merge zip»):  
  - wheel в `vendor/` или extras в environment  
  - `pilatus_detector.py`, `closed_loop/pilatus_objective.py`, `pilatus_config.yml`  
  - тесты из архива → `tests/test_pilatus_*.py` с правками импортов  
- [ ] Feature flag default **OFF**; UV notebook path не импортирует tango.  
- [ ] Зафиксировать в README/docs ссылку на этот план.

**Критерий выхода:** UV suite как сейчас зелёный; новый код мёртв без flag.

### Фаза 1 — мок-детектор + objective изолированно

- [ ] Unit: connect/configure/acquire/dark/flat на MockPilatusCamera.  
- [ ] Unit: XrayImageObjective на fake TIFF.  
- [ ] **Ещё нет** изменений Owner/Hub/schedule.

**Критерий:** `unittest` pilatus_* зелёный без железа и без Tango.

### Фаза 2 — Owner API + mode (без железа)

- [ ] `attach_pilatus` / `set_measure_mode`.  
- [ ] Правило: mode=ocean ⇒ Pilatus не в acquire path.  
- [ ] Тесты Owner: ocean-only, pilatus-only, both (мок devices).  
- [ ] Не менять default notebook cells.

**Критерий:** переключение mode не ломает ocean-only attach тесты supervisor.

### Фаза 3 — маршрутизация schedule / Lab (самая опасная для UV)

- [ ] Добавить `saxs` / aliases в schedule parser **опционально**.  
- [ ] `uvvis=1` → только Ocean.  
- [ ] `saxs=1` → только Pilatus.  
- [ ] Lab: генерация measure-рядов от mode.  
- [ ] Регрессия: существующие schedules без saxs-колонки = как раньше.  
- [ ] Dual order + settle из конфига.  
- [ ] Preflight зависит от mode.

**Критерий:** прогон replay/UV dry кампании **без** Pilatus в env; points/Bayes path не изменились.  
Отдельный dry SAXS с мок spectrum_factory/TIFF.

### Фаза 4 — non-blocking acquire + pause policy

- [ ] Async wrapper вокруг expose.  
- [ ] Timeout / last_error / status для Hub later.  
- [ ] Документировать: stop mid-exposure = после кадра (v1).

**Критерий:** во время «длинного» mock sleep Hub/status tick жив (если vitrine on).

### Фаза 5 — SAXS-only campaign wiring

- [ ] Notebook секция или отдельный `closed_loop_saxs_run.ipynb` (безопаснее не мешать UV notebook).  
- [ ] Campaign + XrayImageObjective + простой optimizer.  
- [ ] Свой `campaign_runs/saxs_*`, не `aligned_pca`.

**Критерий:** dry + mock e2e; resume saxs state не читает UV objective.

### Фаза 6 — dual mode

- [ ] both: два path в meta; primary_y из конфига.  
- [ ] Если primary=ocean — Aligned-PCA видит только UV path.  
- [ ] Тесты: оба мока вызваны в правильном порядке ровно один раз на точку.

**Критерий:** dual dry стабилен; UV-only регрессия всё ещё зелёная.

### Фаза 7 — реальное железо (отдельное окно)

- [ ] Optional install PyTango + wheel в env **копии** или документированный extra.  
- [ ] Smoke из `test_pilatus_real_hardware` (адаптировать пути).  
- [ ] Проверить image_path / local_root (файлы реально читаются с lab PC).  
- [ ] Dark/flat процедура на бимлайне (чеклист оператора).

**Критерий:** 1–3 точки SAXS-only на emulator/beamline; затем осторожный dual.

### Фаза 8 — Hub SAXS status (опционально)

- [ ] Snapshot fields, без spectrum channel.  
- [ ] Не открывать второй Hub-процесс.

---

## 8. Что переносить из архива аккуратно (чеклист файлов)

**Брать:**

- `pilatus_detector.py` → доработать: filter config keys, thread/async note, kind tag `device_kind="pilatus"`.  
- `closed_loop/pilatus_objective.py`  
- `pilatus_config.yml` (default mode ocean / enabled false)  
- `tests/test_pilatus_detector.py`, `test_pilatus_objective.py`, куски closed_loop/real_hardware  
- METADATA/API из wheel как dependency, не копипастить `pilatus/api.py` в дерево без нужды  

**Не брать / не мержить:**

- старый `helper.py`, `campaign.py`, `lab.py` из zip целиком  
- notebook feature-beamline как замену нашему  
- HANDOFF/START от старого корня без Owner  

**Сверять вручную при переносе:**

- сигнатуры `ResponseDevice`  
- как Lab пишет `uvvis_file` сегодня vs новое `saxs_file`  
- campaign `objective.evaluate(sample_path)` — dual должен выбрать правильный path  

---

## 9. Операционные правила (когда дойдём до внедрения)

1. Не внедрять во время live UV Bayes.  
2. Не запускать START_HUB / check параллельно с Owner кампании.  
3. Dual на бимлайне — только после SAXS-only smoke.  
4. Любой PR: отдельный checklist «UV regression».  
5. Если сомнение в schedule routing — **сначала** тесты parser + Lab rows, потом железо.  
6. Откат: flag OFF + не attach pilatus = система как до ветки.

---

## 10. Открытые решения (закрыть до фазы 3)

Зафиксировать ответы письменно в этом файле перед кодом:

1. Имя колонки: `saxs` или `acquire_saxs`? Aliases?  
2. Dual order default: Ocean→Pilatus или наоборот?  
3. В dual что писать в `sample_path` (primary) vs meta?  
4. Нужен ли solvent-like «blank» для SAXS или только dark/flat?  
5. Отдельный notebook SAXS vs секции в `closed_loop_run.ipynb`? (рекомендация плана: **отдельный notebook**)  
6. Env: extra в том же conda или второй env только для beamline days?  

---

## 11. Definition of Done (всего проекта Pilatus)

- [ ] mode ocean / pilatus / both работают по документации.  
- [ ] UV Aligned-PCA кампания без Pilatus ≡ поведение до фичи (регрессия).  
- [ ] SAXS-only dry + real smoke.  
- [ ] Dual dry; real dual только с операторским чеклистом.  
- [ ] Нет tango import на critical UV cold-start path.  
- [ ] Этот план обновлён «что сделали / что осталось» после каждой фазы.

---

## 12. Быстрый возврат к работе

Когда скажем «возвращаемся к Pilatus»:

1. Прочитать §3–§6 ещё раз.  
2. Закрыть §10.  
3. Начать с **фазы 0**, не прыгать на железо.  
4. Архив смотреть только как read-only референс:  
   `Desktop\_SDL_saxs_review\`.

**Не сейчас. Не во время текущей кампании.**
