# JARVIS on your PC — MARK XXXIX (read this, Zen)

## Your real JARVIS folder
```
C:\Users\Zen See\jarvis\JARVIS.ps1
```
GitHub fixes do **not** auto-download there. Run the installer once per update.

## One-click update
1. GitHub → `ZENSEE1314/jarvis-railway` → green **Code** → **Download ZIP**.
2. Open ZIP, double-click **`INSTALL_JARVIS.bat`**.
3. It backs up your folder (zip), keeps `.env`, memory and tasks, installs the
   new MARK XXXIX UI + task worker (old kept as `JARVIS-old.ps1` /
   `desktop-old.html`), resets the Desktop shortcut, and launches.

## Face swap (how it works now)
1. Type: `do face swap video`
2. Jarvis creates a task on the **left, below calendar** and asks for what's
   missing: **face image** + **video**.
3. Drop both files into **FILE UPLOAD** (right side). He starts automatically.
4. Watch the task: **WAITING INPUT → QUEUED → IN PROCESS** (timing bar,
   elapsed + ETA) **→ COMPLETE** with the output path, or **FAILED** with why.
   If FaceFusion is not installed he says so — say `install face swap`, then
   `install face swap confirm`.

## Memory
Every instruction + task result is saved on the PC. Close and reopen Jarvis:
tasks, queue and memory are still there; a task interrupted mid-run is
queued again automatically.

## Quick tests (COMMAND INPUT)
`open video folder` · `move mouse to 500 400` · `list skills` · `task status`
