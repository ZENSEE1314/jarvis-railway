# JARVIS one-click updater (MARK XXXIX).
# Zen's real JARVIS lives at C:\Users\Zen See\jarvis\JARVIS.ps1
# (= %USERPROFILE%\JARVIS). This updates THAT folder in place:
# preserves JARVIS.ps1, the existing UI, and .env; overlays new backend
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
if (Test-Path $InstallDir) {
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
    # Overlay backend code + skills. Preserve: JARVIS.ps1, .env, existing UI.
    New-Item -ItemType Directory -Force $InstallDir | Out-Null
    $preserve = @("JARVIS.ps1", ".env")
    if ($existing) { $preserve += @("desktop.html", "mobile.html", "settings.html") }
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

# If no JARVIS.ps1 existed, create launcher so shortcut command works.
$launcher = Join-Path $InstallDir "JARVIS.ps1"
if (-not (Test-Path $launcher)) {
    Set-Content $launcher '& "$PSScriptRoot\run_desktop_jarvis.ps1"'
    Write-Host "Created JARVIS.ps1 launcher."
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
    $link.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $link.Arguments = $LaunchArgs
    $link.WorkingDirectory = $InstallDir
    $link.Description = "J.A.R.V.I.S MARK XXXIX"
    $link.Save()
    Write-Host "Shortcut ready: $linkPath -> powershell $LaunchArgs"
}

Write-Host ""
Write-Host "Done. Updated in place: $InstallDir (UI + .env preserved)"
Write-Host "Launching JARVIS..."
Start-Process powershell.exe -ArgumentList $LaunchArgs -WorkingDirectory $InstallDir
