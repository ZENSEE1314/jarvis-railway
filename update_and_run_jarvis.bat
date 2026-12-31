@echo off
setlocal
cd /d "%~dp0"
echo Updating JARVIS...
git pull --ff-only
if errorlevel 1 (
  echo.
  echo Update failed. Screenshot this window and send it to Pika.
  pause
  exit /b 1
)
echo.
echo Checking JARVIS setup...
py -3 check_jarvis.py 2>nul || python check_jarvis.py
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_desktop_jarvis.ps1"
pause
