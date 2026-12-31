@echo off
setlocal
title J.A.R.V.I.S
rem Run from a temp copy so auto-update can safely replace JARVIS.bat itself.
if not defined JARVIS_BAT_TMP (
  set "JARVIS_BAT_TMP=1"
  set "JARVIS_BAT_DIR=%~dp0"
  copy /y "%~f0" "%TEMP%\JARVIS-launch.bat" >nul
  call "%TEMP%\JARVIS-launch.bat"
  exit /b %ERRORLEVEL%
)
cd /d "%JARVIS_BAT_DIR%"
set "INSTALL_DIR=%USERPROFILE%\jarvis"

rem Clean old launchers in this folder - only JARVIS.bat stays.
for %%F in (INSTALL_JARVIS.bat update_and_run_jarvis.bat run_desktop_jarvis.bat run_pc_jarvis.bat run_pc_worker.bat run_pc_awareness.bat build_pc_jarvis_exe.bat) do (
  if exist "%%F" del /q "%%F"
)

rem Not in the install folder yet (e.g. opened from the downloaded ZIP):
rem install/update C:\Users\Zen See\jarvis, then that copy launches.
if /i not "%CD%"=="%INSTALL_DIR%" (
  echo Installing / updating JARVIS in %INSTALL_DIR% ...
  powershell -NoProfile -ExecutionPolicy Bypass -File "%JARVIS_BAT_DIR%install_jarvis.ps1"
  exit /b %ERRORLEVEL%
)

rem Already installed: auto-update first. If offline/update fails,
rem still open the version already here.
echo Updating JARVIS...
powershell -NoProfile -ExecutionPolicy Bypass -File "%JARVIS_BAT_DIR%install_jarvis.ps1" -SkipBackup -NoLaunch
if errorlevel 1 echo Update failed - opening the version already here.

echo Starting JARVIS...
powershell -NoProfile -ExecutionPolicy Bypass -File "%JARVIS_BAT_DIR%run_desktop_jarvis.ps1"
pause
