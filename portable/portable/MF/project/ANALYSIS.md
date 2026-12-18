# Portable MF — поиск исходников и итог

## Что искали

Полноценная portable-сборка как на флешке:

```
E:\BAR2\BAR2\
  runtime\     встроенный Python + libs
  project\     helper / configs / notebooks
  START_BAR2.bat
```

## Что нашлось на диске

| Артефакт | Статус |
|----------|--------|
| `E:\BAR2\BAR2` | флешка **не подключена** |
| `make_portable.bat` / `portable\BAR2\` в `mf_opt2` | **нет** (только описаны в README.txt) |
| `BAR2.zip` с runtime | **не найден** |
| Desktop `mf_opt2` | потомок `project` (код MF) |
| `mf_supervised_lab` | актуальный DeviceSupervisor |

## Что сделано

Пересобрана **реальная** portable-папка:

`mf_portable_supervisor\portable\BAR2\`

- `runtime\` — conda-pack env `bar2-helper` (~1.3 GB), свой `python.exe`
- `project\` — helper + ocean + device_supervisor + supervised
- `START_LAB.bat` — запуск **без Jupyter**
- `START_BAR2.bat` — Jupyter **только** из `runtime\`

Скрипты в корне репо: `make_portable.bat`, `sync_all.bat`, `make_usb.bat`.
