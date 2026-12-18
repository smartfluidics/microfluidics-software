# mf_supervised_lab — единый DeviceOwner

Да, раньше дважды делалась «обёртка retry». Сейчас вход один:

```python
from supervised.owner import MFHeads   # = DeviceOwner

heads = MFHeads(Path("sample_config.yml"))
await heads.connect_saved(Path("mf_heads.json"))
mf_a, mf_b = heads["A"], heads["B"]
heads.open_status_window(force=True)
await mf_a.valves_close()
```

Команды те же. Owner сам wire’ит A/B (и Ocean при `open_status_window(ocean=...)`).

В одном процессе нельзя два активных Owner (защита COM).

## Hub

`START_HUB.bat` = витрина **на том же Owner**.  
Не параллельно с notebook на тех же COM.

## Файлы

- `supervised/owner.py` — единый владелец  
- `AUDIT.md` — что правда / что ещё нет  
