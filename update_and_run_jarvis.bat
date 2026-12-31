@echo off
setlocal
cd /d "%~dp0"
echo JARVIS folder: %CD%
if exist ".git" (
  echo Updating JARVIS from GitHub...
  git pull --ff-only
  if errorlevel 1 (
    echo.
    echo Update failed - starting the version already here.
    echo Screenshot this window and send it to Pika if it keeps failing.
  )
) else (
  echo ZIP install - no auto-update. Run INSTALL_JARVIS.bat to update.
)
echo.
echo Checking JARVIS setup...
py -3 check_jarvis.py 2>nul || python check_jarvis.py
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_desktop_jarvis.ps1"
pause
