@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo ========================================
echo   mf_supervised_lab — Jupyter
echo ========================================
echo Folder: %CD%
echo.

set "PROJECT=%CD%"
set "LOG=%CD%\logs\run_local.log"
set "PY=C:\Users\kupriianenko\AppData\Local\miniconda3\envs\bar2-helper\python.exe"

set "JUPYTER_CONFIG_DIR="
set "IPYTHONDIR="
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%PROJECT%"
set "MPLBACKEND=module://matplotlib_inline.backend_inline"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"

if not exist "%CD%\logs" mkdir "%CD%\logs" >nul 2>&1

echo === mf_supervised_lab ===>"%LOG%"
echo TIME=%DATE% %TIME%>>"%LOG%"

if not exist "%PY%" (
  echo ERROR: conda env bar2-helper not found: %PY%
  goto fail
)

if not exist "%PROJECT%\helper.py" (
  echo ERROR: helper.py missing
  goto fail
)

echo [1/2] Checking imports...
"%PY%" -c "import sys; print(sys.version); import device_supervisor, supervised; print('supervisor OK'); print('exe=', sys.executable)"
if errorlevel 1 goto fail

echo [2/2] Starting Jupyter
echo   check:    supervised_check.ipynb
echo   campaign: closed_loop_run.ipynb  (same logic + DeviceOwner)
echo.
"%PY%" -m notebook --notebook-dir="%PROJECT%"
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" goto fail
echo Jupyter closed normally.
pause
endlocal
exit /b 0

:fail
echo.
echo ---- FAILED ----
if exist "%LOG%" type "%LOG%"
pause
endlocal
exit /b 1
