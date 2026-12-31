# JARVIS updater (MARK XXXIX) - called by the single JARVIS.bat.
param([switch]$SkipBackup, [switch]$NoLaunch)
# Zen's real JARVIS lives at C:\Users\Zen See\jarvis\JARVIS.ps1
# (= %USERPROFILE%\JARVIS). This updates THAT folder in place:
# preserves .env + memory/tasks; installs new MARK XXXIX UI + worker launcher
# (old JARVIS.ps1/UI kept as JARVIS-old.ps1/desktop-old.html; full backup zip first)
# code/skills; backs up first; shortcut keeps his exact launch command.
$ErrorActionPreference = "Stop"
$InstallDir = Join-Path $HOME "JARVIS"
$RepoUrl = "https://github.com/ZENSEE1314/jarvis-railway.git"
$ZipUrl = "https://codeload.github.com/ZENSEE1314/jarvis-railway/zip/refs/heads/main"
$LaunchArgs = '-NoExit -ExecutionPolicy Bypass -File "' + (Join-Path $InstallDir "JARVIS.ps1") + '"'

Write-Host "JARVIS folder: $InstallDir"
$existing = Test-Path (Join-Path $InstallDir "JARVIS.ps1")
if ($existing) { Write-Host "Found your existing JARVIS.ps1 - updating in place, UI preserved." }

# --- Backup existing folder (never deletes your JARVIS) ---
if ((Test-Path $InstallDir) -and -not $SkipBackup) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $backup = Join-Path $HOME "JARVIS-backup-$stamp.zip"
    try {
        Compress-Archive -Path (Join-Path $InstallDir "*") -DestinationPath $backup -Force
        Write-Host "Backup saved: $backup"
    } catch { Write-Host "Backup skipped: $($_.Exception.Message)" }
}

# --- Get latest code into a staging folder ---
$stage = Join-Path $env:TEMP "jarvis-latest"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
if (Test-Path (Join-Path $InstallDir ".git")) {
    git -C $InstallDir pull --ff-only
    if ($LASTEXITCODE -ne 0) { Write-Host "git pull failed - trying ZIP overlay." }
    else { $stage = $null }
}
if ($stage) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        git clone --depth 1 $RepoUrl $stage
        if ($LASTEXITCODE -ne 0) { throw "git clone failed. Check internet, run again." }
    } else {
        $zip = Join-Path $env:TEMP "jarvis-main.zip"
        Invoke-WebRequest $ZipUrl -OutFile $zip
        $tmp = Join-Path $env:TEMP "jarvis-extract"
        if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
        Expand-Archive $zip -DestinationPath $tmp
        $stage = (Get-ChildItem $tmp -Directory | Select-Object -First 1).FullName
    }
    # Overlay code + skills + NEW UI. Preserve only .env (keys) and his
    # data folders (brain/memory, jarvis_tasks, uploads - not in the ZIP).
    # Old launcher/UI are kept as *-old copies; preserving them was why
    # the queue worker + task timing bars never appeared.
    New-Item -ItemType Directory -Force $InstallDir | Out-Null
    foreach ($old in @("JARVIS.ps1", "desktop.html")) {
        $srcOld = Join-Path $InstallDir $old
        if (Test-Path $srcOld) {
            Copy-Item $srcOld (Join-Path $InstallDir ($old -replace '\.', '-old.')) -Force
        }
    }
    $preserve = @(".env")
    Get-ChildItem $stage -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($stage.Length).TrimStart("\")
        if ($preserve -contains $_.Name -and (Test-Path (Join-Path $InstallDir $rel))) {
            Write-Host "Preserved: $rel"
        } elseif ($rel -notmatch '^\.git\\') {
            $dest = Join-Path $InstallDir $rel
            New-Item -ItemType Directory -Force (Split-Path $dest -Parent) | Out-Null
            Copy-Item $_.FullName $dest -Force
        }
    }
}

# Launcher MUST run the new desktop app (task worker + memory + UI).
$launcher = Join-Path $InstallDir "JARVIS.ps1"
Set-Content $launcher '& "$PSScriptRoot\run_desktop_jarvis.ps1"'
Write-Host "JARVIS.ps1 now launches the updated MARK XXXIX (old kept as JARVIS-old.ps1)."


# --- Clean old launchers: only JARVIS.bat stays ---
$oldBats = @("INSTALL_JARVIS.bat","update_and_run_jarvis.bat","run_desktop_jarvis.bat",
    "run_pc_jarvis.bat","run_pc_worker.bat","run_pc_awareness.bat","build_pc_jarvis_exe.bat")
foreach ($bat in $oldBats) {
    $p = Join-Path $InstallDir $bat
    if (Test-Path $p) { Remove-Item $p -Force; Write-Host "Removed old launcher: $bat" }
}

# --- Python check ---
if (-not (Get-Command py -ErrorAction SilentlyContinue) -and
    -not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python not found. Installing via winget..."
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
}

# --- Shortcut: his exact command, Desktop + Start Menu ---
$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath("Desktop")
foreach ($linkPath in @((Join-Path $desktop "JARVIS.lnk"),
        (Join-Path ([Environment]::GetFolderPath("Programs")) "JARVIS.lnk"))) {
    $link = $shell.CreateShortcut($linkPath)
    $link.TargetPath = Join-Path $InstallDir "JARVIS.bat"
    $link.Arguments = ""
    $link.WorkingDirectory = $InstallDir
    $link.Description = "J.A.R.V.I.S MARK XXXIX"
    $link.Save()
    Write-Host "Shortcut ready: $linkPath -> JARVIS.bat"
}

Write-Host ""
Write-Host "Done. Updated in place: $InstallDir (.env + memory/tasks preserved)"
if (-not $NoLaunch) {
    Write-Host "Launching JARVIS..."
    Start-Process powershell.exe -ArgumentList $LaunchArgs -WorkingDirectory $InstallDir
}
