@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM Portable Jupyter from mf_supervised_lab — uses ONLY runtime\ (no PC conda)
set "ROOT=%CD%"
set "PY=%ROOT%\runtime\python.exe"
set "PROJECT=%ROOT%\project"

set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%PROJECT%"
set "MPLBACKEND=module://matplotlib_inline.backend_inline"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "JUPYTER_CONFIG_DIR="
set "IPYTHONDIR="

if not exist "%PY%" (
  echo ERROR: missing runtime python: %PY%
  echo Run make_portable.bat first.
  pause
  exit /b 1
)
if not exist "%PROJECT%\helper.py" (
  echo ERROR: missing project\helper.py — run sync_all.bat
  pause
  exit /b 1
)
if not exist "%PROJECT%\closed_loop_run.ipynb" (
  echo ERROR: missing closed_loop_run.ipynb — run sync_all.bat
  pause
  exit /b 1
)

echo.
echo ========================================
echo   MF Supervisor portable Jupyter
echo ========================================
echo Python:  %PY%
echo Project: %PROJECT%
echo.
echo Open notebook:
echo   closed_loop_run.ipynb     ^<-- main
echo   supervised_check.ipynb
echo.

cd /d "%PROJECT%"
"%PY%" -c "import sys; print(sys.version); import helper, device_supervisor, supervised, closed_loop; print('imports OK')"
if errorlevel 1 (
  echo IMPORT FAIL
  pause
  exit /b 1
)

"%PY%" -m notebook --notebook-dir="%PROJECT%" --NotebookApp.default_url="/notebooks/closed_loop_run.ipynb"
set "ERR=%ERRORLEVEL%"
echo Notebook exit: %ERR%
pause
endlocal
exit /b %ERR%
