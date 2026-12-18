# Умная фабрика: архитектура Core + gRPC + protobuf (мульти-ПК)

Документ-контракт (только дизайн).  
Альтернатива схеме на Tango (см. `SMART_FACTORY_TANGO_ARCHITECTURE.md`).

Цель: MF, Ocean, SAXS, Raman, агент; **ноды с первого дня рассчитаны на разные ПК** (Ocean — отдельная машина). Jupyter не оркестрирует железо.

Предыдущий черновик `SMART_FACTORY_ARCHITECTURE.md` сохраняется как обзор; **этот файл — канон для варианта Core**.

---

## 1. Идея

Свой «заводской» контур без Tango DB:

| Роль | Функция |
|------|---------|
| **Core** | Реестр нод, TagSpace, Command bus, Event log, Orchestrator, Policy (budget/ACL) |
| **Node** | Процесс у железа; protobuf/gRPC наружу; драйвер внутри |
| **Client** | Agent, Hub, Jupyter, CLI — только к Core |

Связь: **gRPC + protobuf**. Ноды инициируют **bidi stream** к Core (удобно за NAT/firewall: наружу только Core port).

---

## 2. Слои (логика)

```
┌─────────────────────────────────────────────────────────────┐
│  Clients (любой ПК в LAN): Agent · Hub · Jupyter · CLI        │
└──────────────────────────────┬──────────────────────────────┘
                               │ gRPC → Core :50051
┌──────────────────────────────▼──────────────────────────────┐
│  CORE  (pc-core)                                              │
│  Registry · TagSpace · CommandBus · EventLog · Orchestrator   │
│  Policy (syringe budget, ACL) · Artifact index (URI)          │
└───────┬──────────────┬──────────────┬──────────────┬────────┘
        │ bidi         │ bidi         │ bidi         │ bidi
┌───────▼────┐  ┌──────▼─────┐  ┌─────▼─────┐  ┌────▼──────┐
│ node-mf    │  │ node-uvvis │  │ node-saxs │  │ node-raman│
│ pc-mf      │  │ pc-ocean   │  │ pc-mf/beam│  │ pc-raman  │
└─────┬──────┘  └──────┬─────┘  └─────┬─────┘  └────┬──────┘
   Modbus A/B       USB Ocean      lima/NFS      USB/SDK
```

Клиенты **не** коннектятся к нодам напрямую (в отличие от типичного Tango client→device). Это сознательный hub: один ACL, один лог, один агент API.

---

## 3. Мульти-ПК с первого дня (inventory)

Не проектируем «сначала localhost, потом разнесём» — сразу явные хосты.

```yaml
# deploy/inventory_core.yaml
core:
  host: pc-core          # 10.4.10.10
  listen: "0.0.0.0:50051"
  public: "pc-core:50051"

nodes:
  mf:
    id: mf-stand-alpha
    host: pc-mf          # 10.4.10.20 — USB-Serial голов
    core: pc-core:50051
    ports_map: config/ports_alpha.yaml
  uvvis:
    id: ocean-uvvis-01
    host: pc-ocean       # 10.4.10.30 — ТОЛЬКО Ocean USB
    core: pc-core:50051
    scans_root: "D:/ocean_scans"
    publish_share: "\\\\pc-ocean\\ocean_scans"   # или NFS/SMB для Hub
  saxs:
    id: pilatus-01
    host: pc-mf          # или pc-beam, если ближе к lima
    core: pc-core:50051
    lima_root: "L:/"
  raman:
    id: raman-01
    host: pc-raman       # 10.4.10.40
    core: pc-core:50051

clients:
  hub:    { host: pc-mf }       # витрина может быть на стенде
  agent:  { host: any }
  jupyter:{ host: any }         # только SubmitRun / Subscribe
```

### Перенос ноды на другой ПК

1. Остановить node process на старом хосте.  
2. Установить runtime + конфиг на новом (тот же `node_id` или новый с update registry).  
3. В inventory сменить `host`; нода при старте делает `RegisterNode` + bidi к **тому же** `core`.  
4. Клиенты и плейбуки **не меняются** (обращение по `node_id` / tag id).  
5. Для Ocean: перенести USB, открыть SMB/NFS share на новый `scans_root`, обновить `publish_share` в конфиге ноды (тег `uvvis.last.path` начинает отдавать новый URI).

### Почему Ocean сразу на другом ПК

- USB isolation уже болел в одном процессе с MF/campaign.  
- Отдельный `pc-ocean` = отдельный OS scheduling, свой Python env, рестарт без остановки насосов.  
- Core/Orchestrator шлёт `Command Acquire` по сети; файл лежит на pc-ocean, в шину — URI.

---

## 4. Куда втыкать железо

| Нода | ПК | Физика | Внутренний код (сейчас) | Наружу (теги/команды) |
|------|-----|--------|-------------------------|------------------------|
| **mf** | pc-mf | COM головы **A и B** | `helper`, LabExecutor | `mf.stock.*`, `mf.schedule.*`, pause/stop/run_schedule |
| **uvvis** | **pc-ocean** | Ocean USB | ocean + usb_isolation | blank/acquire, `uvvis.last.*` |
| **saxs** | pc-mf или pc-beam | сеть lima | pilatus_detector | expose/reduce, tif/Iq URI |
| **raman** | pc-raman | USB/SDK | TBD | acquire, last metrics/path |
| **core** | pc-core | нет | новый сервис | registry/tags/commands/events/runs |

Головы MF **не** разносятся на два gRPC-node без нужды: multihead schedule и budget логичнее в одном `node-mf`. Если когда-нибудь голова B окажется на другом ПК — тогда split + оркестрация двух mf-node (редкий кейс).

---

## 5. Как нода подключается к Core

### Канал

- Нода → TCP `core:50051`.  
- `RegisterNode(NodeInfo)`.  
- Долгий **Bidirectional stream**:
  - **up:** Heartbeat, TagSample batch, Event, CommandResult;
  - **down:** CommandRequest, TagWrite (policy), ConfigPush (optional).

### Health

- Heartbeat 1–2 с.  
- Missed → Core помечает node `OFFLINE`, Orchestrator не стартует шаги на ней, Event `NODE_OFFLINE`.  
- Reconnect: тот же `node_id`, stream заново; in-flight cmd → fail с retry policy по `cmd_id`.

### Создание новой ноды (чеклист)

1. Скопировать template `nodes/<kind>/`.  
2. Реализовать adapter к драйверу.  
3. Объявить `capabilities` (commands + tag metas).  
4. YAML: `node_id`, `core`, local device settings.  
5. Зарегистрировать в inventory + плейбуках (если нужны новые steps).  
6. Проверка: `ListNodes`, Subscribe tags, одна test command.

---

## 6. Protobuf-сервисы (Core API)

Кратко (детали сообщений — как в обзорном доке; здесь акцент на распределённости).

| Service | Кто вызывает | Назначение |
|---------|--------------|------------|
| `Registry` | nodes, clients | Register/List/status |
| `TagSpace` | clients; nodes push via stream | Get/Set/Subscribe |
| `CommandBus` | clients → Core → node stream | Execute с `cmd_id` |
| `EventLog` | all | Append/Subscribe/Query |
| `Orchestrator` | agent, jupyter | SubmitRun/Pause/Resume/Stop/SubscribeRun |

Нода **не** реализует публичный Orchestrator — только node stream protocol.

### Идемпотентность и актёр

Каждая команда: `cmd_id`, `actor` (`agent:…`, `user:…`, `orchestrator`).  
EventLog обязателен до/после критичных cmd (Stop, ResetUsed, RunSchedule).

---

## 7. Пространство тегов

```text
mf.stock.Ag.used_ml | cap_ml | left_ml
mf.schedule.stage | point_n
mf.head.A.online | mf.head.B.online
mf.node.health                      # ONLINE|OFFLINE|DEGRADED

uvvis.device.connected
uvvis.last.path                     # URI readable by Hub (SMB/http)
uvvis.last.alive | lmax_nm | amax
uvvis.node.health

saxs.last.tif_uri | Iq_uri
raman.last.path | …

orchestrator.run.id | state | n_ok | queue_left
policy.budget.Ag.cap_ml             # writable policy side
```

Writable: в основном policy/caps и команды через CommandBus, не «любой тег».

---

## 8. Логика общения

### Телеметрия

```
pc-ocean Ocean USB → node-uvvis → stream → Core TagSpace
                                         → Hub / Agent Subscribe
pc-mf Modbus → node-mf → stream → Core → …
```

### Команда агента

```
Agent (любой ПК)
  → Core.Execute(Acquire, node=ocean-uvvis-01)
  → ACL + Event
  → down-stream to pc-ocean node-uvvis
  → USB acquire
  → Result + tags last.path (\\\\pc-ocean\\…)
```

### Одна точка (Orchestrator на pc-core)

```
1. Execute mf RunSchedule(...)     # pc-mf
2. Wait events STAGE / cmd result
3. Execute uvvis Blank+Acquire     # pc-ocean  ← другой ПК
4. Optional saxs / raman           # свои ПК
5. Index artifacts (URI list)
6. Policy budget check → stop or next point
```

Ноды **не знают** IP друг друга. Только Core.

---

## 9. Артефакты через машины

Проблема: спектр на `D:\` pc-ocean, Hub на pc-mf.

Варианты (выбрать один в deploy):

| Режим | Как | Плюс |
|-------|-----|------|
| **SMB/NFS share** | `publish_share` на pc-ocean | Просто для Windows Hub |
| **Artifact proxy** | Core `GET /artifacts/{id}` тянет с ноды | Единый URL, ACL |
| **Object store** | minio/S3 на LAN | Масштаб, тяжелее ops |

MVP: SMB share с pc-ocean + URI в теге; позже proxy.

Метаданные (alive, lmax) всегда в TagSpace — Hub может рисовать без копирования полного файла.

---

## 10. Policy: syringe budget

Болезнь сейчас: Hub reset used, `resume` поднимает старое из `state.json`.

В Core-схеме:

- **Caps/used** владеет **Core Policy** (persist в DB/файле Core).  
- `ResetUsed` — Command с actor + Event; сразу persist.  
- node-mf на каждом fill/dose спрашивает/получает **clip** (лимит) с Core или кэширует policy snapshot.  
- Campaign `state.json` больше не единственный source of truth для used.

---

## 11. Клиенты

| Client | Где | Как |
|--------|-----|-----|
| Hub | pc-mf или pc-core | gRPC-Web/gateway → Subscribe tags, Execute |
| Agent | любой | gRPC → Orchestrator + Tags + Events |
| Jupyter | любой | SubmitRun / SubscribeRun; без COM |
| CLI | любой | debug ListNodes, Execute test |

---

## 12. Сравнение с Tango-вариантом (кратко)

| | Core + gRPC | Tango |
|--|-------------|--------|
| Реестр | свой Registry | Tango DB |
| Клиент→прибор | только через Core | часто напрямую к device |
| Web/агент | нативный gRPC/protobuf | часто нужен bridge |
| Multi-host | inventory + bidi | native |
| Ops | проще свой тонкий стек | тяжелее, но standard beamline |
| SAXS lima | node-saxs | часто уже Tango device |

Оба поддерживают Ocean на отдельном ПК. Разница — экосистема и точка входа агента.

---

## 13. Миграция с текущего стенда

| Этап | Действие | Критерий |
|------|----------|----------|
| 0 | Утвердить inventory (pc-core, pc-mf, **pc-ocean**, …) | Сеть пингуется, shares ок |
| 1 | Core MVP на pc-core | Register + Subscribe empty |
| 2 | node-mf на pc-mf | volumes/stage по stream |
| 3 | node-uvvis на **pc-ocean** | Acquire с другого ПК виден в Core |
| 4 | Orchestrator одна UV-точка | end-to-end без Jupyter USB |
| 5 | Policy budget в Core | ResetUsed переживает resume |
| 6 | Hub → Core | витрина с URI pc-ocean |
| 7 | Campaign → Orchestrator | Jupyter = клиент |
| 8 | saxs / raman nodes | multi-measure playbook |

---

## 14. Отказоустойчивость

| Сбой | Поведение |
|------|-----------|
| pc-ocean down | uvvis OFFLINE; run pause; MF можно оставить safe |
| pc-mf down | mf OFFLINE; Stop motors локальным watchdog на ноде |
| pc-core down | ноды safe-stop; клиенты reconnect; cmds не принимаются |
| Повтор Acquire с тем же cmd_id | один результат, без второго экспонирования |

Watchdog на ноде: нет связи с Core N секунд → valves close / Stop (конфиг).

---

## 15. Чего не делаем

- Агент с USB Ocean «для удобства».  
- Прямой gRPC mf→ocean в обход Core.  
- Хранение used только в campaign `state.json`.  
- Предположение, что всё на localhost (даже в dev — поднимать процессы раздельно, Ocean можно симулировать).

---

## 16. Открытые решения перед кодом

1. Artifact: SMB vs Core proxy?  
2. Core DB: SQLite MVP vs Postgres?  
3. Orchestrator in-process с Core или отдельный бинарь на pc-core?  
4. TLS в LAN сразу или сначала trusted network?  
5. Сохранять ли Tango только для SAXS, а остальное Core (гибрид)?

---

## 17. Связь с болями стенда

| Боль | Как закрывает Core multi-PC |
|------|------------------------------|
| USB Ocean vs campaign | Ocean на pc-ocean |
| FILL не в логе | EventLog с node-mf |
| Resume откатывает budget | Policy persist на Core |
| Jupyter не тянет | Клиент; железо в нодах |
| Новый Raman | pc-raman + node template |

---

*Файл: `docs/SMART_FACTORY_CORE_GRPC_ARCHITECTURE.md`*  
*Пара: `docs/SMART_FACTORY_TANGO_ARCHITECTURE.md`*
