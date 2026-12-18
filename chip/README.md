# chip — 3D-printed microfluidic chip (`Zag008x2.stl`)

STL-модель микрофлюидного чипа платформы **self-driving droplet microfluidics** для синтеза плазмонных наночастиц (Au / Ag).

Источник описания: Kupriianenko et al., *Self-driving microfluidics for plasmonic nanoparticle synthesis* (основной текст статьи, Methods §2.1.1).

## Файл

| Файл | Описание |
|------|----------|
| [`Zag008x2.stl`](Zag008x2.stl) | Геометрия чипа для DLP 3D-печати |

## Назначение

Чип используется в автономной droplet-микрофлюидной платформе SmartFluidics:

- программируемая подача реагентов (до 8 шприцевых насосов);
- генерация капель (flow-focusing);
- inline UV–Vis;
- скрининг Au NP и closed-loop Bayes-оптимизация Ag NP.

Тот же DLP-печатный чип применялся и в open-loop Au-кампаниях, и в closed-loop Ag NP кампании.

## Конструкция (по статье)

- **CAD:** Autodesk Fusion 360  
- **Изготовление:** digital light processing (**DLP**) 3D-печать (методика как в предыдущей работе группы)  
- **Ключевые элементы:**
  - flow-focusing droplet generator;
  - **3** водных входа + **1** вход непрерывной фазы (oil / TEOS);
  - serpentine **pre-mixer** до генератора капель;
  - serpentine **mixing channel** после генератора (смешение внутри капли);
  - номинальная ширина каналов **50–100 μm**.
- К чипу подключаются до **четырёх** жидкостных inlets; реальные насосы (до 8) маршрутизируются через внешний tubing/manifold без пересборки чипа.

Схема чипа в статье: **Figure 1(b)** (*Three-dimensional schematic of the DLP-printed chip*).

## Как используется в экспериментах

### Au NP screening (droplet)

- Непрерывная фаза: **TEOS**
- Водные потоки: прекурсор / добавки / восстановитель по выбранной химии
- После чипа — FEP tubing к UV–Vis (ID 1.0 mm / OD 1.6 mm)
- Опциональные внешние delay lines 0 / 1 / 2 m для кинетики (citrate–ascorbic)

### Ag NP closed-loop (Bayes)

- Тот же DLP-чип, конфигурация на **7 насосов**
- AgNO₃ и CTAB — отдельные inlets; KOH + ascorbic — через Y-connector
- Суммарный поток реагентов нормализован к **40 μL·s⁻¹**
- Выход: tubing 1.5 m, ID 0.8 mm / OD 1.6 mm → спектрометр

Альтернатива: PTFE-чип (химически инертный) — детали в Supporting Information статьи (Section 8); STL здесь — DLP-вариант `Zag008x2`.

## Связь с остальным репозиторием

| Папка | Связь |
|-------|--------|
| [`../mf_software/`](../mf_software/) | Управление насосами / closed-loop ПО |
| [`../portable/`](../portable/) | Портативный запуск на стенде |
| [`../silver/`](../silver/) | Данные Bayes-оптимизации Ag (λ≈411.9 nm vs target 411 nm) |

## Печать / использование

1. Открой `Zag008x2.stl` в слайсере DLP / совместимом ПО.  
2. Печатай по вашему DLP-процессу (параметры смолы/экспозиции — по локальной методике лаборатории, см. статью и SI).  
3. После постобработки подключай inlets/outlets фитингами под используемый tubing.  

> Этот README суммирует публичное описание из основного текста статьи; полные fab-детали, manifold и PTFE-вариант — в Supporting Information оригинальной публикации.
