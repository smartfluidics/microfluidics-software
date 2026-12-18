bar2_helper
===========

Лабораторный helper (MF + принтер + расписание). Папку бар2 не трогает.

Портабельная флешка (Windows x64)
--------------------------------
На целевом ПК НЕ нужны Python, Conda, pip, библиотеки или интернет.
Python 3.12, Jupyter и все requirements находятся на флешке.

Подготовить мастер-копию один раз (нужен интернет):
    make_portable.bat
Результат:
    portable\BAR2\
        runtime\    встроенные Python + Jupyter + библиотеки
        project\    helper.py, ноутбуки, таблицы и настройки
        START_BAR2.bat

Сделать новую флешку:
1. Отформатировать её в exFAT.
2. Выполнить: make_usb.bat D:
3. На любом Windows x64: BAR2\START_BAR2.bat
Флешка должна оставаться вставлена во время работы.

Синхронизация рабочих зон (обязательно после правок кода/ноутбуков):
    sync_all.bat
    sync_all.bat D:\BAR2\BAR2
Обновляет: work -> portable\BAR2\project + START_BAR2.bat + portable\BAR2.zip
и при указании пути — ту же копию на флешку.

Обновить только USB-код (без пересборки zip):
    update_usb_code.bat D:


Ограничения:
- Windows x64 (64-bit); для ARM/32-bit нужен другой Python runtime.
- Драйвер USB/COM устройства может потребоваться отдельно, если Windows
  не установит его автоматически.
- Не использовать FAT32: длинные пути и тысячи файлов копируются ненадёжно.

Установка (не portable)
-----------------------
    install.bat

    conda activate bar2-helper

Ноутбук: проверка.ipynb , kernel  Python (bar2_helper)

Принтер
-------
    from helper import create_printer, SmallPrinter, BigPrinter
    printer = create_printer("small")   # или "big"
    # позже: добавить класс в PRINTERS

Сценарий
--------
1. await MF.connect()
2. MF.open_status_window()
3. printer.connect(mf=MF); printer.calibrate()   # home + Z 35→75
4. jog_*; mark_origin()
5. await MF.run("table.csv", printer=printer)    # фон; pause/resume/stop

Расписание
----------
await MF.run(...)          # фон
MF.pause() / MF.resume()
await MF.stop()            # система
await MF.Start()           # только вручную, НЕ во время расписания

Тесты
-----
    conda run -n bar2-helper python -m unittest test_helper -q
