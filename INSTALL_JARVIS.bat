@echo off
setlocal
cd /d "%~dp0"
echo Installing / updating JARVIS MARK XXXIX...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_jarvis.ps1"
if errorlevel 1 (
  echo.
  echo Install failed. Screenshot this window and send it to Pika.
  pause
)
