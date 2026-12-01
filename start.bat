@echo off
cd /d "%~dp0"
rem Program Files is read-only for normal users: the bot could not save logs or settings there.
echo "%~dp0" | find /i "\Program Files" >nul && (
    echo This folder is inside Program Files, where Windows blocks the bot from saving files:
    echo   %~dp0
    echo Move the whole folder to C:\cookierun-mumu, then double-click install.bat there.
    pause
    exit /b 1
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" main.py
    exit /b 0
)
echo The bot is not installed in this folder yet.
choice /c YN /m "Install it now"
if errorlevel 2 exit /b 1
call "%~dp0install.bat"
if exist ".venv\Scripts\pythonw.exe" start "" ".venv\Scripts\pythonw.exe" main.py
