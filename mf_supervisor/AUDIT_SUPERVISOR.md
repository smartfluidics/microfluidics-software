# Аудит первой версии supervisor → что исправлено

## Критика (было плохо)

1. **MFAdapterBackend.open() → mf.connect()** под уже взятым `MF._modbus_lock`  
   → гарантированный **deadlock** на asyncio.Lock при reconnect mid-command.
2. Патч `MF.write_*` вместо `_link` → тот же deadlock (Start держит lock и зовёт write).
3. Ocean `acquire(**kwargs)` — у Ocean нет `acquire`, путь кампании = `on_acquire`.
4. Любой Exception с подстрокой `"busy"`/`"timeout"` ретраился; `ValueError` тоже мог.
5. `close_all` через gather на двух CDC головах — лишний USB-шторм.
6. «Адаптеры» не закрывали реальный dose/status path — это был демо-слой, не прод.

## Как сделано сейчас

- Wire на **`mf._link.*`**, reconnect = `link.close()` + `link.open(saved_com)`.
- Transient classification в `transient.py` (ValueError/TypeError не ретраятся).
- Ocean: wrap **`on_acquire`**.
- Отдельный runnable: `supervised_stack/` + `hw_check.py`.
- 13 unit-тестов green.

## Ограничения (честно)

- Status Snap (Tk sync) не полностью сериализован через channel — campaign `on_acquire` да.
- Supervisor не лечит мёртвое железо без питания; даёт 2–3 попытки reopen.
- Копия `closed_loop/` в stack — для импорта `supervised_lab`; алгоритм Bayes тот же, helper берётся из **родительского** репо.
