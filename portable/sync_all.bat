@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Sync lab -> portable\MF\project ...
powershell -NoProfile -ExecutionPolicy Bypass -File "%CD%\tools\sync_portable_project.ps1"
if errorlevel 1 exit /b 1

REM optional: sync_all.bat E:\MF\MF
if not "%~1"=="" (
  set "USB=%~1"
  if "%USB:~-1%"=="\" set "USB=%USB:~0,-1%"
  echo Sync also to %USB%\project ...
  if not exist "%USB%\project" mkdir "%USB%\project"
  robocopy "%CD%\portable\MF\project" "%USB%\project" /E /XD __pycache__ .ipynb_checkpoints /NFL /NDL /NJH /NJS /nc /ns /np
  copy /Y "%CD%\portable\MF\START_MF.bat" "%USB%\START_MF.bat" >nul
  copy /Y "%CD%\portable\MF\START_SUPERVISOR.bat" "%USB%\START_SUPERVISOR.bat" >nul
  copy /Y "%CD%\portable\MF\README.txt" "%USB%\README.txt" >nul
)

echo OK
endlocal
exit /b 0
