@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" main.py
) else (
    echo .venv not found - run install.ps1 first:
    echo   powershell -ExecutionPolicy Bypass -File install.ps1
    pause
)
