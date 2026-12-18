# Умная фабрика / SCADA: обзор (черновик)

Статус: **обзорный черновик**. Актуальные полные отчёты (мульти-ПК, Ocean на отдельном хосте):

- **Tango:** [`SMART_FACTORY_TANGO_ARCHITECTURE.md`](./SMART_FACTORY_TANGO_ARCHITECTURE.md)
- **Core + gRPC:** [`SMART_FACTORY_CORE_GRPC_ARCHITECTURE.md`](./SMART_FACTORY_CORE_GRPC_ARCHITECTURE.md)

Ниже — ранняя сводка gRPC/Core; при расхождении приоритет у двух канонических файлов выше.

---

Стек сегодня: Jupyter + `helper` (Modbus MF) + Ocean/Pilatus + Hub `:8765` + `closed_loop`.  
Цель: разнести железо по **нодам**, управление агентом/HMI, сборка установок «как хотим».

Статус: **дизайн**, код по этим документам ещё не пишется, пока не утвердим.

---

## 1. Зачем

Один Jupyter не тянет роль SCADA:

- USB Ocean и Modbus MF конкурируют за внимание процесса;
- долгая точка блокирует UI и агента;
- новый прибор (Raman) = ещё один кусок в том же ноутбуке;
- нет единого лога команд/тегов для «кто что сделал».

Нужна **шина** (gRPC + protobuf) и **ядро** (Core), а железо — за адаптерами-нодами.

---

## 2. Слои (кто с кем говорит)

```
┌─────────────────────────────────────────────────────────────┐
│  Clients                                                     │
│  Agent · Hub/HMI · Jupyter (тонкий клиент) · CLI             │
└───────────────────────────┬─────────────────────────────────┘
                            │  gRPC (protobuf)
┌───────────────────────────▼─────────────────────────────────┐
│  CORE SERVER                                                 │
│  Registry · TagSpace · Command bus · Event log · Historian   │
│  Orchestrator (кампании / плейбуки) · Policy (budget/ACL)    │
└───────┬─────────────┬─────────────┬─────────────┬───────────┘
        │             │             │             │
   gRPC node     gRPC node     gRPC node     gRPC node
        │             │             │             │
┌───────▼───┐  ┌──────▼────┐  ┌─────▼─────┐  ┌───▼──────┐
│ Node: MF  │  │ Node: UV  │  │ Node: SAXS│  │ Node:    │
│ heads A/B │  │ Ocean     │  │ Pilatus   │  │ Raman    │
└─────┬─────┘  └─────┬─────┘  └─────┬─────┘  └────┬─────┘
      │              │              │              │
   Modbus RTU      USB/SDK       Tango/NFS       USB/SDK
   шприцы/клапаны  спектрометр   детектор        прибор
```

**Правило:** клиенты и агент **никогда** не открывают Modbus/USB напрямую. Только Core → Node → драйвер.

---

## 3. Физика: куда «втыкать» железо

Нода = **процесс на машине**, к которой подключено железо (часто тот же Windows-ПК у стенда).

| Нода | Что подключаем физически | Драйвер сегодня | Заметки |
|------|--------------------------|-----------------|---------|
| **mf** | Головы MF A/B по USB-Serial (Modbus) | `helper.py` / `MFHeads` | Порты COM, registry голов, valves FILL/WORK |
| **uvvis** | Ocean Optics по USB | ocean + usb_isolation | Dark/blank/acquire только в этой ноде |
| **saxs** | Pilatus / lima (сеть) | `pilatus_detector`, NFS/`/lima_data` | Сеть 10.4.x, не USB ПК оператора |
| **raman** | будущий прибор | TBD SDK | Та же схема ноды, новый adapter |
| **core** | ничего железного | — | Может жить на том же ПК или отдельном |

### Головы MF

- Обе головы (**A** и **B**) живут **внутри одной ноды `mf`**, не как две gRPC-ноды (общий multihead schedule, общий syringe budget на уровне политики).
- Внутри ноды: как сейчас `ports = {"Ag": ("A", 1), "H2O": ("B", 2), ...}`.
- Наружу Core видит логические каналы: `mf.stock.Ag.used_ml`, `mf.head.A.connected`, не «COM3».

### Спектрометр / Raman / SAXS

- Отдельные процессы-ноды → падение Ocean не убивает MF.
- Артефакты (`.txt`, `.tif`) пишутся в **локальный/сетевой store**; в шину уходят **метаданные + URI**, не сырой спектр целиком (опционально thumbnail / downsampled curve).

### Конфиг «куда воткнуто» (пример)

```yaml
# deploy/stand-alpha.yaml
core:
  listen: "0.0.0.0:50051"

nodes:
  mf:
    id: "mf-stand-alpha"
    host: "127.0.0.1"
    ports_map: "config/ports_alpha.yaml"   # Ag→A1, H2O→B2, …
    com: { A: "auto", B: "auto" }          # или явные COM
  uvvis:
    id: "ocean-1"
    device: "auto"
    scans_root: "D:/scans"
  saxs:
    id: "pilatus-1"
    lima_root: "L:/"
    config: "pilatus_config.yml"
  # raman:
  #   id: "raman-1"
  #   ...
```

Собрали другой стенд → другой YAML, те же бинарники нод.

---

## 4. Как создать ноду (шаблон)

Каждая нода — маленький сервис:

1. **Adapter** к железу (обёртка над текущим кодом).
2. **gRPC NodeService** (см. контракт ниже): heartbeat, caps, execute command, publish tags.
3. **Local config**: id, endpoint Core, карта портов / device id.
4. При старте: `RegisterNode` → периодический heartbeat → публикация тегов.

### Минимальный lifecycle ноды

```
start → connect drivers → RegisterNode(core)
     → loop: Heartbeat + push TagUpdates / Events
     → on Command from Core: execute → CommandResult + Events
     → shutdown: Unregister / graceful stop motors
```

### Capabilities (что умеет нода)

При регистрации нода объявляет:

```text
mf:     commands=[pause, resume, stop, run_schedule, valves_close, refill_ack]
        tags=[stock.*.used_ml, stock.*.left_ml, schedule.stage, head.*.online]
uvvis:  commands=[dark, blank, acquire, preview]
        tags=[last.path, last.alive, last.lmax, last.amax, connected]
saxs:   commands=[expose, background, reduce]
        tags=[last.tif, last.Iq_path, beam.ok]
raman:  commands=[acquire, …]
```

Core по caps строит UI и разрешает оркестратору шаги.

---

## 5. Связь и discovery: как ноды «подключаются»

### Вариант A (рекомендуем для старта) — конфиг + явная регистрация

1. Core слушает фиксированный порт (`50051`).
2. Нода знает `core_addr` из YAML/env.
3. Нода вызывает `RegisterNode`.
4. Core держит таблицу `node_id → last_seen, caps, endpoint`  
   (для команд Core может ходить **на ноду** reverse-channel, либо нода держит **bidirectional stream** — см. ниже).

### Вариант B — только исходящий stream с ноды (удобно за NAT)

Нода открывает **bidi stream** к Core:

- вверх: TagUpdate, Event, Heartbeat, CommandResult;
- вниз: CommandRequest.

Firewall проще: ноды инициируют соединение.

**Рекомендация:** bidi stream нода→Core как основной канал команд/телеметрии.

### Health

- Heartbeat каждые 1–2 с.
- Нет heartbeat N секунд → нода `OFFLINE`, оркестратор не стартует шаги на ней, агент видит аларм.

---

## 6. Контракт protobuf (логическая схема)

Один репозиторий/папка `proto/` — source of truth. Генерация: Python / TS / Go.

### 6.1. Типы значений и тегов

```protobuf
syntax = "proto3";
package factory.v1;

message Value {
  oneof v {
    double f64 = 1;
    int64 i64 = 2;
    bool b = 3;
    string s = 4;
  }
}

message TagMeta {
  string id = 1;          // "mf.stock.Ag.used_ml"
  string unit = 2;        // "mL"
  string node_id = 3;
  double min = 4;
  double max = 5;
}

message TagSample {
  string tag_id = 1;
  Value value = 2;
  int64 unix_ms = 3;
  string quality = 4;     // GOOD | UNCERTAIN | BAD
}
```

### 6.2. Registry

```protobuf
message NodeInfo {
  string node_id = 1;
  string kind = 2;        // mf | uvvis | saxs | raman
  repeated string commands = 3;
  repeated TagMeta tags = 4;
  string version = 5;
}

service Registry {
  rpc RegisterNode(NodeInfo) returns (RegisterAck);
  rpc ListNodes(Empty) returns (NodeList);
}
```

### 6.3. Tags + Subscribe

```protobuf
service TagSpace {
  rpc Get(TagGetRequest) returns (TagSampleList);
  rpc Set(TagSetRequest) returns (TagSetAck);     // только writable
  rpc Subscribe(TagSubRequest) returns (stream TagSampleList);
}
```

Клиенты (Hub, агент) подписываются на нужные теги; Core мультиплексирует обновления с нод.

### 6.4. Commands

```protobuf
message CommandRequest {
  string cmd_id = 1;      // uuid, идемпотентность
  string node_id = 2;
  string name = 3;        // "run_schedule" | "acquire" | …
  map<string, Value> args = 4;
  string actor = 5;       // "agent:gpt" | "user:ivan" | "orchestrator"
}

message CommandResult {
  string cmd_id = 1;
  bool ok = 2;
  string error = 3;
  map<string, Value> outputs = 4;
}

service CommandBus {
  // Клиент → Core; Core маршрутизирует на ноду
  rpc Execute(CommandRequest) returns (CommandResult);
}
```

### 6.5. Events / Log

```protobuf
message Event {
  int64 unix_ms = 1;
  string node_id = 2;
  string kind = 3;        // FILL_START | FILL_DONE | STAGE | ALARM | CMD
  string message = 4;
  map<string, Value> fields = 5;
  string actor = 6;
}

service EventLog {
  rpc Append(Event) returns (Empty);           // внутри нод/Core
  rpc Subscribe(EventFilter) returns (stream Event);
  rpc Query(EventQuery) returns (EventList);   // historian
}
```

Сюда же: `FILL` mid-synthesis — то, чего сейчас нет в `campaign.log`.

### 6.6. Orchestrator (кампании)

```protobuf
service Orchestrator {
  rpc SubmitRun(RunSpec) returns (RunHandle);
  rpc Pause(RunId) returns (Ack);
  rpc Resume(RunId) returns (Ack);
  rpc Stop(RunId) returns (Ack);
  rpc GetStatus(RunId) returns (RunStatus);
  rpc SubscribeRun(RunId) returns (stream RunEvent);
}
```

`RunSpec` = плейбук (YAML/JSON): шаги wash/blank/synth/measure с привязкой к `node_id`.

---

## 7. Логика общения (runtime)

### 7.1. Телеметрия

```
MF hardware → Node MF → TagUpdates stream → Core TagSpace
                                            → Hub Subscribe
                                            → Agent Subscribe
                                            → Historian
```

### 7.2. Команда от агента

```
Agent Execute(cmd)
  → Core ACL check + log Event(CMD)
  → route to node via bidi stream
  → Node executes (Modbus/USB)
  → CommandResult + Events (FILL_START/…)
  → Core updates tags + EventLog
  → Agent gets result
```

### 7.3. Одна экспериментальная точка (плейбук)

```
Orchestrator:
  1. Command mf.run_schedule(stages=[wash, blank_flag, synth, wash, wait])
  2. wait Event STAGE=ready_for_measure OR schedule done up to measure
  3. Command uvvis.blank / uvvis.acquire  (и/или saxs.expose, raman.acquire)
  4. collect artifact URIs + metrics → RunEvent POINT_DONE
  5. Policy: syringe budget; if exhausted → Stop + ALARM
```

Ноды **не знают** друг о друге. Связь только через Core/Orchestrator.

### 7.4. Почему не «нода MF зовёт Ocean напрямую»

Прямые связи MF↔Ocean дают mesh и ад для отладки.  
Оркестратор явно описывает порядок; логирование централизовано; агент видит один граф.

---

## 8. Пространство тегов (naming)

Единый стиль:

```text
{node_kind}.{area}.{object}.{field}

mf.stock.Ag.used_ml
mf.stock.Ag.cap_ml
mf.stock.Ag.left_ml
mf.schedule.stage          // wash | blank | synthesis | wait | measure | fill
mf.schedule.point_n
mf.head.A.online
mf.head.B.online

uvvis.device.connected
uvvis.last.path
uvvis.last.alive
uvvis.last.lmax_nm
uvvis.last.amax

saxs.last.tif_uri
saxs.last.Iq_uri

orchestrator.run.id
orchestrator.run.state      // idle | running | paused | error
orchestrator.run.n_ok
```

Writable теги ограничены (уставки, caps); остальное read-only с ноды.

---

## 9. Политики (budget, ACL)

| Политика | Где живёт | Почему |
|----------|-----------|--------|
| Syringe budget caps / used | **Core Policy** (+ зеркало тегов) | Сейчас used сбрасывается в Hub и откатывается с `state.json`; центральная политика чище |
| Clip fill на шприце | **Node MF** исполняет лимит, присланный Core | Железо не должно «угадывать» кампанию |
| Кто может Stop / Set flows | **Core ACL** | Агент / оператор / orchestrator |
| Артефакты | Node пишет файл; Core хранит URI | Не гонять мегабайты спектров по gRPC без нужды |

---

## 10. Клиенты

### Hub / HMI

- Сегодня: HTTP + SSE к lab в том же процессе.
- Цель: Hub → gRPC-Web/gateway → Core Subscribe(tags) + Execute(commands).
- Витрина спектров может по-прежнему ходить за файлом по URI от тега `uvvis.last.path`.

### Jupyter

- Не владеет COM/USB.
- `SubmitRun` / `Pause` / `SubscribeRun` — тонкий клиент.
- Для отладки ноды можно поднять lab-mode, но не в проде кампании.

### Агент

- Тот же CommandBus + TagSpace + EventLog.
- Контекст: последние Events, статус run, left_ml.
- Действия: pause, сменить плейбук, запросить refill_ack после дозаправки, не лезть в Modbus.

---

## 11. Деплой на одном стенде (практика)

Все процессы на ПК стенда:

| Процесс | Порт | Железо |
|---------|------|--------|
| `factory-core` | 50051 | — |
| `node-mf` | (только исходящий stream) | COM головы A/B |
| `node-uvvis` | исходящий | Ocean USB |
| `node-saxs` | исходящий | сеть lima |
| `hub-gateway` | 8765 | — (браузер) |

Оркестратор может быть модулем внутри Core (MVP) или отдельным процессом.

---

## 12. Миграция с текущего кода (без большого взрыва)

| Этап | Что делаем | Критерий готово |
|------|------------|-----------------|
| **0** | Зафиксировать `proto/` + этот документ | Контракт согласован |
| **1** | `node-mf`: обернуть `helper`/`LabExecutor`, bidi к Core-заглушке | pause/stop/volumes по gRPC |
| **2** | Core MVP: Registry, TagSpace, EventLog, CommandBus | Hub читает теги с Core |
| **3** | `node-uvvis`: blank/acquire | Точка: MF schedule + UV command через Orchestrator |
| **4** | Перенос `ClosedLoopCampaign` → Orchestrator service | Jupyter только SubmitRun |
| **5** | Policy budget в Core; reset used = команда + persist | Нет отката лимитов с сюрпризом |
| **6** | `node-saxs`, потом `node-raman` | Плейбук multi-measure |

Существующие `ports`, stages wash/blank/synth, syringe_budget — **переезжают в node-mf + Core Policy**, логика рецептов сохраняется.

---

## 13. Отказоустойчивость и границы

- Нода offline → run переходит в `paused_error` или ждёт (политика).
- Идемпотентность `cmd_id`: повтор агента не двойной dose.
- Core падает → ноды в safe mode (motors stop по watchdog).
- Не хранить секреты приборов в protobuf; только локальный конфиг ноды.

---

## 14. Что сознательно не делаем

- Protobuf/gRPC вместо Modbus на шприцах.
- Прямые вызовы Ocean из MF-ноды.
- Агент с открытым COM-портом.
- Один процесс «всё как сейчас, но с gRPC снаружи» без разделения нод.

---

## 15. Решение, которое нужно утвердить до кода

1. **Канал команд:** bidi stream нода→Core (да/нет)?
2. **Orchestrator:** внутри Core или отдельный сервис?
3. **Budget owner:** Core Policy (рекомендуем) или только node-mf?
4. **Первая нода в работе:** MF или UV?
5. **Хранение артефактов:** локальные `scans/` + URI, или сразу object store?

---

## 16. Связь с текущими болями стенда

| Боль сейчас | Как закрывает архитектура |
|-------------|---------------------------|
| FILL не видно в логе | Event `FILL_START/DONE` с node-mf |
| Resume откатывает syringe used | Policy + persist в Core, не только `state.json` кампании |
| Jupyter + USB + campaign в одном процессе | Разнос по нодам + Orchestrator |
| Новый Raman | Новый node package + caps, без переписывания MF |

---

*Документ: `docs/SMART_FACTORY_ARCHITECTURE.md`*  
*Стек-ориентир: mf_supervised_lab (helper, closed_loop, hub).*
