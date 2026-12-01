@echo off
rem Double-click installer: asks which graphics card, then runs install.ps1.
rem Optional argument skips the menu: install.bat cpu | nvidia | amd | none
setlocal
cd /d "%~dp0"
echo ==================================================
echo   CookieRun MuMu Bot - install
echo ==================================================
set "GPU=%~1"
if defined GPU goto run
echo Graphics card for the learning AI:
echo   1 = Not sure / no graphics card (CPU, recommended)
echo   2 = NVIDIA
echo   3 = AMD
echo   4 = Skip the learning AI (fastest install)
choice /c 1234 /n /m "Type 1, 2, 3 or 4: "
if errorlevel 4 (set "GPU=none") else if errorlevel 3 (set "GPU=amd") else if errorlevel 2 (set "GPU=nvidia") else (set "GPU=cpu")
:run
echo.
echo Installing with: %GPU%
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Gpu %GPU%
if errorlevel 1 (
    echo.
    echo *** Install did NOT finish. Read the message above. ***
) else (
    echo.
    echo Install finished. Double-click start.bat to open the bot.
)
pause
