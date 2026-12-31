$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# Settings come from .env next to desktop_jarvis.py (loaded by the app).
# Only fill defaults here; never override what Zen set.
if (-not $env:JARVIS_SERVER_URL) { $env:JARVIS_SERVER_URL = "https://jarvis-railway-production-42ff.up.railway.app" }
if (-not $env:JARVIS_WORK_DIR) { $env:JARVIS_WORK_DIR = "$HOME\Documents\Jarvis Work" }

$python = Get-Command py -ErrorAction SilentlyContinue
if ($python) {
    Write-Host "Starting Desktop JARVIS (py -3)..."
    py -3 desktop_jarvis.py @args
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    Write-Host "Starting Desktop JARVIS (python)..."
    python desktop_jarvis.py @args
} else {
    Write-Host "Python not found. Install Python 3.11+ from python.org, tick 'Add python.exe to PATH', then run this again."
    exit 1
}
