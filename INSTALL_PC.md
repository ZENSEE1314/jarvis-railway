# JARVIS on your PC — MARK XXXIX (read this, Zen)

## Your real JARVIS folder (found from shortcut Properties)
```
C:\Users\Zen See\jarvis\JARVIS.ps1
```
Shortcut target:
```
powershell -NoExit -ExecutionPolicy Bypass -File "C:\Users\Zen See\jarvis\JARVIS.ps1"
```
That folder is your actual MARK XXXIX. GitHub fixes do **not** auto-download
there — that's why he couldn't move / open a folder.

## One-click update (preserves your UI)
1. GitHub → `ZENSEE1314/jarvis-railway` → green **Code** → **Download ZIP**.
2. Open ZIP, double-click **`INSTALL_JARVIS.bat`**.
3. It backs up `C:\Users\Zen See\jarvis`, overlays new backend code/skills
   into that same folder, **preserves `JARVIS.ps1`, your UI, and `.env`**,
   resets the Desktop shortcut to your exact command above, and launches.

## Manual copy (if installer fails)
Copy these from the ZIP into `C:\Users\Zen See\jarvis\` (overwrite):
- `instant_commands.py`  ← fixes "can you open the video folder…"
- `desktop_jarvis.py`, `mark_tools.py`, `desktop_control.py`
- `skills\` folder, `skills_loader.py`, `action_guard.py`
- Do **not** overwrite `JARVIS.ps1`, `.env`, or your UI html.

Then double-click Desktop **JARVIS** icon.

## Test he can move (COMMAND INPUT)
1. `open video folder`
2. `can you open the video folder u done previously`
3. `move mouse to 500 400`
4. `screenshot`
5. `list skills`

All tasks: **left side, below calendar**. No Tasks button on top.
