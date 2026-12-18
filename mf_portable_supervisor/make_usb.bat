@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM PowerShell tip:  .\make_usb.bat E:\

if "%~1"=="" (
  echo Usage: make_usb.bat E:\
  echo Copies portable\MF to E:\MF\MF
  exit /b 1
)

set "DRIVE=%~d1"
if "%DRIVE%"=="" set "DRIVE=%~1"
if "%DRIVE:~-1%"==":" set "DRIVE=%DRIVE%\"
set "DEST=%DRIVE%MF\MF"

echo Sync project first...
call "%CD%\sync_all.bat"
if errorlevel 1 (
  echo ERROR: sync_all.bat failed
  exit /b 1
)

echo.
echo Copying portable\MF -^> %DEST%
echo This can take a while (runtime ~ 1 GB+)...
if not exist "%DRIVE%" (
  echo ERROR: drive %DRIVE% not found
  exit /b 1
)

mkdir "%DEST%" 2>nul
robocopy "%CD%\portable\MF" "%DEST%" /E /XD __pycache__ .ipynb_checkpoints /R:1 /W:1
set "RC=%ERRORLEVEL%"
if %RC% GEQ 8 (
  echo robocopy failed RC=%RC%
  exit /b %RC%
)

echo.
echo USB ready. On the stick open:
echo   %DEST%\START_MF.bat
echo   (or START_SUPERVISOR.bat — same)
endlocal
exit /b 0
