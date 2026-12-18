# device_supervisor

Очередь на физический канал + reconnect/retry.

**Для железа используй** `supervised_stack/` (там live-wire на `MF._link`).
Этот пакет — ядро; моки и unit-тесты.

Аудит / исправления относительно первой версии:
- reconnect через `_link.open/close`, без `mf.connect()` под уже взятым lock
- классификация transient вынесена (`transient.py`), ValueError не ретраится
- адаптеры MF/Ocean с «полным reconnect через connect()» убраны как опасные
- `close_all` последовательный (меньше шторма на USB hub)
