# portable

Портативная сборка **из `mf_software` / `mf_supervised_lab`**: свой Python + project + Jupyter.

## Структура

```
portable/
  portable/MF/
    runtime/          # НЕ в git (~1.3 GB) — make_portable.bat
    project/          # код + closed_loop_run.ipynb
    START_MF.bat      # запуск
    START_SUPERVISOR.bat
  make_portable.bat   # собрать runtime
  make_usb.bat        # залить на флешку → E:\MF\MF
  sync_all.bat        # обновить project из Desktop\mf_supervised_lab
  tools/              # sync_portable_project.ps1
```

## Запуск

```bat
portable\MF\START_MF.bat
```

Откроется Jupyter с **`closed_loop_run.ipynb`**.

## Флешка

```bat
make_usb.bat E:\
```

На флешке: `E:\MF\MF\START_MF.bat`.

Только обновить код (без runtime):

```bat
sync_all.bat E:\MF\MF
```

## Важно

- Runtime **не** хранится в GitHub (слишком большой).
- Имя conda-env для сборки пока `bar2-helper` (историческое); пути пакета — `MF`.
