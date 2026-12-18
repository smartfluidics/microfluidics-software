# Умная фабрика: архитектура на Tango Controls

Документ-контракт (только дизайн).  
Альтернатива схеме «Core + gRPC» (см. `SMART_FACTORY_CORE_GRPC_ARCHITECTURE.md`).

Цель та же: MF, Ocean, SAXS, Raman и агент без одного Jupyter-монолита; приборы как сервисы; **ноды на разных ПК** (Ocean — отдельно).

---

## 1. Что такое Tango в этой постановке

[Tango Controls](https://www.tango-controls.org/) — стандарт для big science / beamlines:

| Понятие | Смысл |
|---------|--------|
| **Tango Database** (`TANGO_HOST`) | Реестр устройств, адреса, свойства |
| **Device Server** | Процесс, который «владеет» прибором |
| **Device** | Логический объект (`domain/family/member`) |
| **Attribute** | Тег (чтение/запись, события) |
| **Command** | Действие (`Start`, `Stop`, `Acquire`) |
| **Client** | Агент, HMI, Jupyter, оркестратор — через Tango API |

Клиент говорит с **устройством по имени**, не с COM-портом.  
Где крутится Device Server (какой ПК) задаётся при экспорте в БД.

Это уже близко к тому, как у вас мыслится SAXS/lima; Ocean и MF можно оформить так же.

---

## 2. Слои

```
┌──────────────────────────────────────────────────────────┐
│  Clients: Agent · Hub/HMI · Jupyter · Orchestrator app     │
└────────────────────────────┬─────────────────────────────┘
                             │  Tango protocol (CORBA/ZeroMQ
                             │  в зависимости от версии стека)
┌────────────────────────────▼─────────────────────────────┐
│  TANGO_HOST = tango-db PC (Database + Starter optional)    │
└───┬──────────────┬──────────────┬──────────────┬─────────┘
    │              │              │              │
 DS mf          DS ocean       DS saxs        DS raman
 (ПК стенда)    (ПК Ocean)     (ПК/сеть)      (ПК Raman)
    │              │              │              │
 Modbus A/B      USB Ocean     lima/NFS       USB/SDK
```

**Важно:** Tango Database может жить на отдельном ПК; Device Servers — на машинах у железа. Клиент (агент) может быть на третьей машине и знать только `TANGO_HOST` + имена устройств.

---

## 3. Карта устройств (naming)

Рекомендуемый namespace для стенда `mfcl` (microfluidics closed loop):

```text
mfcl/mf/stand01          — dual-head MF (или mfcl/mf/head_a + head_b)
mfcl/stock/Ag            — опционально отдельные «каналы» как devices
mfcl/ocean/uvvis01
mfcl/pilatus/saxs01
mfcl/raman/raman01
mfcl/orchestrator/run01  — device-оркестратор кампаний (логика плейбуков)
mfcl/policy/budget01     — caps/used (если не держать только в оркестраторе)
```

Практика beamline: один Device Server процесс может экспортировать **несколько** devices (например MF: `stand01`, плюс alias на heads).

### Вариант A — одна MF device

- Attributes: `Stage`, `PointN`, `AgUsedMl`, `AgLeftMl`, …
- Commands: `Pause`, `Resume`, `Stop`, `RunSchedule(json)`, `ValvesClose`

### Вариант B — голова как device

- `mfcl/mf/head_a`, `mfcl/mf/head_b` + `mfcl/mf/scheduler`
- Удобнее, если головы физически на разных ПК (редко); у вас обычно **оба COM на одном ПК стенда** → достаточно варианта A.

**Рекомендация для вас:** вариант A (одна MF device на ПК стенда), Ocean — отдельный device на **другом ПК**.

---

## 4. Куда втыкать железо (мульти-ПК с первого дня)

| Device Server | Физический ПК | Железо | Почему отдельно |
|---------------|---------------|--------|-----------------|
| `TangoDb` | `pc-tango` или стенд | — | Центральный реестр |
| `MfDS` | `pc-mf` (стенд насосов) | USB-Serial головы A и B | Modbus рядом с COM |
| `OceanDS` | **`pc-ocean` (другой ПК)** | Ocean USB | USB isolation, не мешать MF/Jupyter |
| `SaxsDS` | `pc-mf` или `pc-beam` | Сеть lima / NFS `L:\` | Уже сетевой; DS может быть где есть доступ к lima |
| `RamanDS` | `pc-raman` | Raman USB/SDK | Тот же принцип, что Ocean |
| Orchestrator client/DS | `pc-tango` или `pc-mf` | — | Не держит USB |
| Agent / Hub | любой ПК в LAN | — | Только Tango client |

Сетевые требования:

- Все ПК в одной LAN (или VPN), DNS/IP стабильные.
- Firewall: порты Tango DB + device servers (документировать в deploy).
- Часы синхронизированы (NTP) — иначе timestamps атрибутов разъедутся.

Пример inventory:

```yaml
# deploy/inventory_tango.yaml
hosts:
  pc-tango: { ip: 10.4.10.10, role: [tango_db, orchestrator] }
  pc-mf:    { ip: 10.4.10.20, role: [mf_ds, hub_optional] }
  pc-ocean: { ip: 10.4.10.30, role: [ocean_ds] }
  pc-raman: { ip: 10.4.10.40, role: [raman_ds] }
  # saxs access from pc-mf or dedicated
tango_host: "pc-tango:10000"
devices:
  mfcl/mf/stand01:      { server: MfDS/1, host: pc-mf }
  mfcl/ocean/uvvis01:   { server: OceanDS/1, host: pc-ocean }
  mfcl/pilatus/saxs01:  { server: SaxsDS/1, host: pc-mf }
  mfcl/raman/raman01:   { server: RamanDS/1, host: pc-raman }
  mfcl/orchestrator/run01: { server: OrchDS/1, host: pc-tango }
```

Перенос ноды = сменить `host` в inventory + переустановить/запустить DS на новом ПК + обновить export в Tango DB. Клиенты **не меняются** (имена устройств те же).

---

## 5. Attributes / Commands по приборам

### MF (`mfcl/mf/stand01`)

| Kind | Name | Смысл |
|------|------|--------|
| Attr | `State`, `Status` | Tango state machine |
| Attr | `ScheduleStage` | wash / synthesis / fill / wait / … |
| Attr | `PointN` | номер точки |
| Attr | `AgUsedMl`, `AgCapMl`, `AgLeftMl`, … | budget зеркало |
| Attr | `HeadAOnline`, `HeadBOnline` | связь |
| Cmd | `RunSchedule` | JSON/YAML стадий или file path |
| Cmd | `Pause`, `Resume`, `Stop` | как сейчас camp |
| Cmd | `ValvesClose` | emergency |
| Cmd | `ResetUsed` | сброс used после дозаправки (с записью в лог) |
| Event | change on `ScheduleStage`, `*LeftMl` | подписка HMI/агента |

`FILL_START` / `FILL_DONE` — либо отдельные commands callbacks → push events, либо DevEnum attr `DosePhase`.

### Ocean (`mfcl/ocean/uvvis01`) на pc-ocean

| Kind | Name |
|------|------|
| Attr | `Connected`, `LastPath`, `LastAlive`, `LastLmax`, `LastAmax` |
| Cmd | `Dark`, `Blank`, `Acquire`, `Preview` |
| Prop | `ScansRoot`, integration time defaults |

Файлы спектров пишутся **на pc-ocean** (или в общий SMB/NFS). В атрибут — UNC/URL путь, доступный оркестратору/Hub.

### SAXS / Raman

Аналогично: `Expose` / `Acquire`, пути артефактов, health. SAXS уже ближе к «сетевому device».

### Orchestrator (`mfcl/orchestrator/run01`)

| Kind | Name |
|------|------|
| Attr | `RunId`, `RunState`, `NOk`, `QueueLeft`, `LastError` |
| Cmd | `SubmitRun(spec)`, `Pause`, `Resume`, `Stop` |
| Attr | `PlaybookUri` |

Оркестратор — **Tango client** к MF/Ocean/SAXS/Raman + сам может быть device для агента (агент дергает только orchestrator + читает attrs).

---

## 6. Логика одной точки (Tango)

```
Orchestrator.SubmitRun:
  1. write/read mfcl/mf/stand01 → RunSchedule(wash…synth…wait)
  2. subscribe ScheduleStage / wait command finished
  3. mfcl/ocean/uvvis01 → Blank / Acquire   # RPC на ДРУГОЙ ПК
  4. optional mfcl/pilatus/saxs01 → Expose
  5. optional mfcl/raman/raman01 → Acquire
  6. collect paths + metrics → update RunState, log
  7. check budget attrs; if LeftMl<=0 → Stop + alarm
```

Устройства **не вызывают друг друга** напрямую (анти-паттерн). Только Orchestrator (или явный high-level device).

---

## 7. Агент

```
Agent
  → Tango client to mfcl/orchestrator/run01 (commands)
  → subscribe attributes (budget, stage, last spectrum flags)
  → НЕ открывает Ocean USB / Modbus
```

Агент может жить на ноутбуке оператора; `TANGO_HOST=pc-tango:10000`.

Опционально: тонкий HTTP/gRPC gateway перед агентом, если неудобен нативный Tango из выбранного LLM runtime — но семантика остаётся tango-device.

---

## 8. Логирование

| Канал | Куда |
|-------|------|
| Tango logging | стандартные логи DS на каждом ПК |
| HDB++ / Timeseries (опционально) | архив attributes |
| Application event log | Orchestrator пишет run ledger (как campaign.log, но центрально) |
| Artifacts | файлы на ПК ноды или общий `\\nas\scans` |

Проблема «FILL не видно» закрывается events/attrs на MF DS + подписка оркестратора в ledger.

---

## 9. Связь с текущим кодом

| Сейчас | Tango-обёртка |
|--------|----------------|
| `helper.MFHeads` / LabExecutor | Device Server `MfDS` вызывает тот же Python |
| Ocean USB isolation | `OceanDS` **только на pc-ocean** |
| Pilatus / lima | `SaxsDS` (часть уже tango-like) |
| `ClosedLoopCampaign` | клиент → `OrchDS` или отдельный orchestrator app |
| Hub `:8765` | читает attrs через pytango / REST-bridge |

Миграция: сначала поднять `OceanDS` на втором ПК (самый ясный выигрыш), MF DS на стенде, оркестратор ходит по именам.

---

## 10. Плюсы и минусы Tango для вас

**Плюсы**

- Зрелый паттерн «прибор = device», multi-host из коробки.
- SAXS/beamline экосистема знакома.
- Attributes + events ≈ SCADA tags.
- Смена ПК ноды без смены клиентов.

**Минусы**

- Тяжелее онбординг (DB, starters, версии Tango), чем свой тонкий gRPC Core.
- Агент/современный web часто хотят HTTP/gRPC — нужен bridge.
- Windows + Tango иногда больнее Linux (нужен проверенный install path).
- Два стиля (свой closed_loop + Tango) надо дисциплины.

---

## 11. Когда выбирать Tango

- Нужна стыковка с существующими Tango/lima устройствами на линии.
- Несколько ПК и долгий горизонт «как на beamline».
- Готовы сопровождать Tango DB и Device Servers.

Если цель — быстрый свой агент + web Hub и минимум ops — см. отчёт **Core + gRPC**.

---

## 12. Этапы внедрения (только план)

1. Inventory ПК + `TANGO_HOST`.
2. `OceanDS` на **pc-ocean**, проверка Acquire с другого хоста.
3. `MfDS` на pc-mf (обёртка helper).
4. Orchestrator device/app: одна UV-точка end-to-end.
5. Budget attrs + ResetUsed с persist.
6. SaxsDS / RamanDS.
7. Agent client; Jupyter → только SubmitRun.

---

## 13. Открытые решения

1. Один MF device или head_a/head_b?
2. Общий NAS для спектров или локальный диск pc-ocean + SMB share?
3. HDB++ сразу или только application ledger?
4. Hub: pytango напрямую или HTTP gateway?

---

*Файл: `docs/SMART_FACTORY_TANGO_ARCHITECTURE.md`*  
*Пара: `docs/SMART_FACTORY_CORE_GRPC_ARCHITECTURE.md`*
