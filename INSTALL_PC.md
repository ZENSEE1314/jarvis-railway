# JARVIS on your PC — MARK XXXIX (read this, Zen)

## One file only: JARVIS.bat
There is now **one** launcher. All the old `.bat` files
(`INSTALL_JARVIS.bat`, `update_and_run_jarvis.bat`, `run_*.bat`,
`build_pc_jarvis_exe.bat`) are removed automatically.

## First time / update
1. GitHub → `ZENSEE1314/jarvis-railway` → green **Code** → **Download ZIP**.
2. Open ZIP, double-click **`JARVIS.bat`**.
3. It installs/updates `C:\Users\Zen See\jarvis`, backs up first, keeps
   `.env`, memory and tasks, deletes the old `.bat` files, resets the
   Desktop shortcut to `JARVIS.bat`, and launches.

## Every day after that
Double-click the Desktop **JARVIS** shortcut (or `JARVIS.bat` in
`C:\Users\Zen See\jarvis`). It auto-updates first; if you are offline it
still opens the version already on the PC.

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
