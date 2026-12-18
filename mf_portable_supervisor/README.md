# mf_portable_supervisor

Портативная сборка **из `mf_supervised_lab`**: свой Python + supervisor-код + Jupyter.

> Runtime (`portable/MF/runtime`, ~1.3 GB) **не коммитится** в GitHub — собирается локально через `make_portable.bat` или копируется на флешку.

## Запуск на этом ПК

```
portable\MF\START_MF.bat
```

Главный ноутбук: **`closed_loop_run.ipynb`**.

## Обновить код из лаборатории

```bat
sync_all.bat
```

На флешку (только project, без runtime):

```bat
sync_all.bat E:\MF\MF
```

## Флешка (полный пакет)

```bat
make_usb.bat E:\
```

На флешке: `E:\MF\MF\START_MF.bat`

## Пересобрать runtime (редко)

```bat
make_portable.bat
```
