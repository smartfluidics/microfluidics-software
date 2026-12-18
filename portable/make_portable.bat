@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo.
echo === make_portable: pack env -^> portable\MF\runtime ===
echo Needs internet + local conda env bar2-helper once.
echo.

set "CONDA=C:\Users\kupriianenko\AppData\Local\miniconda3\Scripts\conda.exe"
set "PACK=%CD%\portable\_mf_helper_pack.tar.gz"
set "RT=%CD%\portable\MF\runtime"

if not exist "%CONDA%" (
  echo ERROR: conda not found: %CONDA%
  exit /b 1
)

"%CONDA%" install -n bar2-helper -c conda-forge conda-pack -y
if errorlevel 1 exit /b 1

"%CONDA%" run -n bar2-helper conda-pack -n bar2-helper -o "%PACK%" --ignore-editable-packages --ignore-missing-files --force
if errorlevel 1 exit /b 1

if exist "%RT%" rmdir /s /q "%RT%"
mkdir "%RT%" 2>nul
tar -xzf "%PACK%" -C "%RT%"
if errorlevel 1 exit /b 1

if exist "%RT%\Scripts\conda-unpack.exe" (
  "%RT%\Scripts\conda-unpack.exe"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%CD%\tools\sync_portable_project.ps1"
if errorlevel 1 exit /b 1

echo.
echo DONE.
echo   portable\MF\runtime\
echo   portable\MF\project\
echo   portable\MF\START_MF.bat   ^<-- Jupyter notebook
echo.
pause
endlocal
exit /b 0
