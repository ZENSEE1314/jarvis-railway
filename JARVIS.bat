@echo off
setlocal
title J.A.R.V.I.S
rem The ONLY launcher. This finds Python, then jarvis_setup.py
rem auto-updates from GitHub main (only changed files) and runs JARVIS.
rem No manual redownload: just double-click this bat / the shortcut.
rem Run from a temp copy so an update can safely replace JARVIS.bat itself.
if not defined JARVIS_BAT_TMP (
  set "JARVIS_BAT_TMP=1"
  set "JARVIS_BAT_DIR=%~dp0"
  set "JARVIS_BAT_TMPFILE=%TEMP%\JARVIS-launch-%RANDOM%%RANDOM%.bat"
  copy /y "%~f0" "%JARVIS_BAT_TMPFILE%" >nul
  call "%JARVIS_BAT_TMPFILE%" %*
  exit /b %ERRORLEVEL%
)
cd /d "%JARVIS_BAT_DIR%"

where py >nul 2>nul
if not errorlevel 1 (
  py -3 jarvis_setup.py %*
  goto :done
)
where python >nul 2>nul
if not errorlevel 1 (
  python jarvis_setup.py %*
  goto :done
)

echo Python not found. Installing Python 3.12...
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
where py >nul 2>nul
if not errorlevel 1 (
  py -3 jarvis_setup.py %*
  goto :done
)
echo Python still not found. Install from python.org, tick "Add python.exe to PATH", then double-click JARVIS.bat again.
pause
exit /b 1

:done
if errorlevel 1 pause
exit /b %ERRORLEVEL%
