# JARVIS on your PC — read this, Zen

## No .ps1 needed. One bat only: JARVIS.bat
Clean layout, all in one folder `C:\Users\Zen See\jarvis`:

- **`JARVIS.bat`** — the only launcher you ever double-click
- **`jarvis_setup.py`** — downloads/updates, cleans old launchers, runs JARVIS
- **the rest `.py`** (+ `desktop.html`, `skills/`) — JARVIS itself
- **`.env`, memory, tasks, uploads** — yours, never overwritten or deleted

All old `.bat` and `.ps1` files (`JARVIS.ps1`, `install_jarvis.ps1`,
`run_*.ps1`, …) are deleted automatically on install/update.
A backup zip is saved in your home folder first.

## First time / update
1. GitHub → `ZENSEE1314/jarvis-railway` → green **Code** → **Download ZIP**.
2. Open ZIP, double-click **`JARVIS.bat`**.
3. It installs into `C:\Users\Zen See\jarvis`, keeps `.env`/memory/tasks,
   cleans old launchers, makes the Desktop shortcut, and launches.
   No Python on the PC? The bat installs it (winget) first.

## Every day after that
Double-click the Desktop **JARVIS** shortcut. It downloads the latest
version first; offline, it still opens the version already on the PC.

## Face swap
1. Type: `do face swap video`
2. Task appears **left, below calendar**; Jarvis asks for **face image** + **video**.
3. Drop both into **FILE UPLOAD** (right). He starts automatically.
4. Watch: **WAITING INPUT → QUEUED → IN PROCESS** (timing bar, elapsed + ETA)
   **→ COMPLETE** with output path, or **FAILED** with why.

## Memory
Every instruction + task result is saved. Close and reopen: tasks, queue and
memory are still there; an interrupted task is queued again automatically.

## Quick tests (COMMAND INPUT)
`open video folder` · `move mouse to 500 400` · `list skills` · `task status`

## Muse bridge (Muse controls JARVIS on this PC) — QR pairing, no token typing
1. Railway: set `JARVIS_BRIDGE_TOKEN` (Muse's token, long random) and
   `JARVIS_ADMIN_TOKEN` (your admin token) in Variables, attach a volume
   mounted at `/data`, set `JARVIS_DATA_DIR=/data`, redeploy, and make sure
   the service has a public domain (Settings → Networking → Generate Domain).
2. Double-click `JARVIS.bat`. If this PC is not paired yet, the JARVIS window
   shows a **QR code + XXXX-XXXX code**.
3. Scan the QR with your phone (or open `https://<your-domain>/pair`), check
   the code matches, enter your admin token, tap **Approve pairing**.
4. Done: the PC receives its own worker token once, saves it to `.env`
   (`JARVIS_WORKER_TOKEN` + `JARVIS_SERVER_URL`), and starts polling.
   Console says `Muse bridge paired`. Muse's token never goes to the PC.
5. Muse sends tasks with `muse_bridge.py send "..."` and reads
   status/result/screenshot back. Sensitive tasks (send/pay/delete/install)
   stop as `waiting_confirm` until Zen confirms in chat.
