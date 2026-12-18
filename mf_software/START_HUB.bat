@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=C:\Users\kupriianenko\AppData\Local\miniconda3\envs\bar2-helper\python.exe"
set "PYTHONPATH=%CD%"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "KMP_DUPLICATE_LIB_OK=TRUE"

echo.
echo ========================================
echo   MF Device Hub + web vitrine
echo ========================================
echo URL: http://127.0.0.1:8765/
echo.
echo If notebook already owns COM: use viewer mode
echo   START_HUB.bat --viewer
echo Soft default: pumps may fail, SAXS panel still works.
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8765/"

if not exist "%PY%" (
  echo ERROR: bar2-helper not found
  echo Expected: %PY%
  pause
  exit /b 1
)

"%PY%" -m hub %*
echo.
echo Hub stopped. Exit code=%ERRORLEVEL%
pause
