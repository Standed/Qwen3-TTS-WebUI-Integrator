@echo off
setlocal
:: Set paths relative to this script
set ROOT=%~dp0..
set PYTHON=%ROOT%\walkingwithai\python.exe

:: Check if the embedded python exists, otherwise assume system python
if not exist "%PYTHON%" (
    echo Embedded python not found at %PYTHON%
    echo Attempting to use system python...
    set PYTHON=python
)

cd /d "%~dp0"
"%PYTHON%" app_optimized.py > debug_log.txt 2>&1
type debug_log.txt
pause
