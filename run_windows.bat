@echo off
setlocal
cd /d "%~dp0"
title MedInsight AI
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -c "import numpy,pandas,sklearn,reportlab" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" app.py --open
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup or startup failed. Check Python 3.12, internet, or whether port 8502 is in use.
pause
exit /b 1
