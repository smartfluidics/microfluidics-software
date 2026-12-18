# Повторный аудит (2026-12-01) — проверка фактами

## Прогнано

- 16 unit-тестов — **OK**
- `MFHeads is DeviceOwner` — **True**
- `compat.MFHeads is owner.MFHeads` — **True**
- `helper.MFHeads` — **другой класс** (обход возможен, если импортировать сырой helper)
- Overrides: `connect_saved`, `disconnect_all`, `open_status_window`, `attach_ocean` — **есть**
- Hub стартует через `DeviceOwner`, не через сырой helper — **да**

## Что реально реализовано

| Требование | Статус |
|------------|--------|
| Один вход `MFHeads` = Owner | ✅ |
| После connect — auto wire A/B через supervisor | ✅ |
| Ocean через `attach_ocean` / status window | ✅ |
| Один активный Owner на процесс | ✅ |
| Привычные команды mf_a/mf_b | ✅ |
| Hub = витрина на Owner | ✅ |
| Нельзя взять `helper.MFHeads` и обойти | ❌ дисциплина импорта |
| Кампания запрещена говорить с raw MF | ❌ mf из `heads["A"]` — тот же объект, но уже wired |

## Механика (не маркетинг)

Owner **не переписывает** dose/Bayes. Он:
1. connect как обычный MFHeads;
2. патчит `mf._link` (+ Ocean acquire/preview) через DeviceSupervisor;
3. не даёт второму Owner в том же процессе заявить сессию.

Это **единый владелец сессии в процессе**, не новый язык команд и не полный «kernel OS» для лаборатории.

## Вердикт

**Да — DeviceOwner реализован и согласован (owner/compat/hub/tests).**  
**Нет — это ещё не абсолютный запрет обхода через `helper.MFHeads`.**  
Для работы из `supervised_check.ipynb` с импортом `supervised.owner` — путь единый и сделан.
