"""JARVIS PC setup: download, clean, run. No .ps1 needed.

One entry point, called by the single JARVIS.bat:
- Opened from the downloaded ZIP: installs/updates %USERPROFILE%\\jarvis
  (C:\\Users\\Zen See\\jarvis), preserving .env, memory and tasks, deleting
  every old .bat/.ps1 launcher, then launches JARVIS from the install folder.
- Opened from the install folder: auto-updates from GitHub main
  (ZENSEE1314/jarvis-railway) downloading ONLY changed files
  (auto_update.py), then launches. No manual ZIP redownload, ever.
  Offline: launches what's here.

Stdlib only. Zen, 2026-12-31: "just use 1 bat to download it n run,
the rest py file all in 1 folder make it clean".
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

from single_instance import SingleInstance, focus_existing_window

ZIP_URL = "https://codeload.github.com/ZENSEE1314/jarvis-railway/zip/refs/heads/main"
SERVER_URL = "https://jarvis-railway-production-42ff.up.railway.app"

# Never overwritten/deleted on update: keys, memory, tasks, uploads.
PRESERVE_NAMES = {
    ".env", "data", "uploads", "brain", "memory", "jarvis_tasks",
    "tasks", "jarvis_memory.json", "settings.json", "settings.json.bak",
    "wa_auth",
}
PRESERVE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
# Old launchers removed from the install folder. Only JARVIS.bat stays.
OLD_LAUNCHERS = {
    "install_jarvis.bat", "update_and_run_jarvis.bat", "run_desktop_jarvis.bat",
    "run_pc_jarvis.bat", "run_pc_worker.bat", "run_pc_awareness.bat",
    "build_pc_jarvis_exe.bat", "jarvis-old.ps1", "desktop-old.html",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def is_preserved(rel: Path) -> bool:
    """True if a path relative to the install folder must survive updates."""
    parts = [p.lower() for p in rel.parts]
    if any(p in PRESERVE_NAMES for p in parts):
        return True
    return rel.suffix.lower() in PRESERVE_SUFFIXES


def is_junk(rel: Path) -> bool:
    """Old launchers / caches that never belong in the clean folder."""
    if any(p in SKIP_DIRS for p in rel.parts):
        return True
    name = rel.name.lower()
    return name in OLD_LAUNCHERS or name.endswith(".ps1")


def overlay(src: Path, dst: Path) -> int:
    """Copy src tree over dst, preserving Zen's data. Returns files copied."""
    copied = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if is_junk(rel) or is_preserved(rel):
            continue
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    return copied


def clean(dst: Path) -> list[str]:
    """Delete old .bat/.ps1 launchers and caches from the install folder."""
    removed: list[str] = []
    if not dst.is_dir():
        return removed
    for path in sorted(dst.rglob("*"), reverse=True):
        rel = path.relative_to(dst)
        if is_preserved(rel):
            continue
        # WhatsApp bridge deps must survive updates, or QR breaks every time.
        if "whatsapp_bridge" in rel.parts and "node_modules" in rel.parts:
            continue
        if path.is_dir() and path.name in SKIP_DIRS:
            shutil.rmtree(path, ignore_errors=True)
            removed.append(str(rel))
        elif path.is_file() and is_junk(rel):
            path.unlink()
            removed.append(str(rel))
    return removed


def backup(dst: Path) -> Path | None:
    if not dst.is_dir() or not any(dst.iterdir()):
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path.home() / f"JARVIS-backup-{stamp}.zip"
    try:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in dst.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    zf.write(path, path.relative_to(dst))
        return out
    except OSError as exc:
        print(f"Backup skipped: {exc}")
        return None


def download_latest() -> Path:
    """Download main ZIP to a temp folder; return the extracted root."""
    tmp = Path(tempfile.mkdtemp(prefix="jarvis-latest-"))
    zip_path = tmp / "jarvis-main.zip"
    print("Downloading latest JARVIS...")
    urllib.request.urlretrieve(ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)
    roots = [p for p in tmp.iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"Unexpected ZIP layout in {tmp}")
    return roots[0]


def make_shortcut(install: Path) -> None:
    """Desktop + Start Menu shortcut -> JARVIS.bat. Best effort, Windows only."""
    if os.name != "nt":
        return
    bat = install / "JARVIS.bat"
    script = (
        "$s=New-Object -ComObject WScript.Shell;"
        "foreach($d in @([Environment]::GetFolderPath('Desktop'),"
        "[Environment]::GetFolderPath('Programs'))){"
        "$l=$s.CreateShortcut((Join-Path $d 'JARVIS.lnk'));"
        f"$l.TargetPath='{bat}';$l.WorkingDirectory='{install}';"
        "$l.Description='J.A.R.V.I.S';$l.Save()}"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=True, capture_output=True, timeout=30,
        )
        print("Shortcut ready: Desktop JARVIS -> JARVIS.bat")
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Shortcut skipped ({exc}). Open JARVIS.bat in {install}.")


def ensure_whatsapp_bridge(install: Path) -> None:
    """Install WhatsApp QR bridge deps once (Node + segno). Best effort."""
    bridge = install / "whatsapp_bridge"
    if bridge.is_dir() and not (bridge / "node_modules").exists():
        npm = shutil.which("npm")
        if npm:
            print("Installing WhatsApp QR bridge (first time only)...")
            try:
                subprocess.run([npm, "install", "--omit=dev", "--no-audit", "--no-fund"],
                               cwd=str(bridge), timeout=600)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"WhatsApp bridge install skipped ({exc}). QR will say why.")
        else:
            print("Node.js not found - WhatsApp QR needs it (nodejs.org).")
    try:
        import segno  # noqa: F401
    except ImportError:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--user", "segno"],
                           timeout=300, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            pass


def ensure_native_window() -> None:
    """pywebview = native PC app window (WebView2), no browser tab."""
    try:
        import webview  # noqa: F401
        return
    except ImportError:
        print("Installing native window (pywebview, first time only)...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--user",
                            "pywebview"], timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"pywebview install failed ({exc}); JARVIS will retry on launch.")


# Watchdog: restart ONLY a truly hung Jarvis. Old rule (heartbeat
# >45s stale after 60s) fired on slow starts and while Zen dragged /
# resized the window, so Jarvis closed and reopened by itself.
WATCHDOG_GRACE_SECONDS = 300    # never judge the first 5 minutes
WATCHDOG_STALE_SECONDS = 180    # heartbeat must be 3+ minutes old
WATCHDOG_SUSTAINED_SECONDS = 60  # ...continuously, before restarting


def watchdog_decision(started: float, now: float, heartbeat_age: float,
                      stale_since: float | None) -> tuple[bool, float | None]:
    """(restart?, new stale_since). Pure, so it is unit-testable."""
    if now - started < WATCHDOG_GRACE_SECONDS:
        return False, None
    if heartbeat_age <= WATCHDOG_STALE_SECONDS:
        return False, None
    since = stale_since if stale_since is not None else now
    return (now - since >= WATCHDOG_SUSTAINED_SECONDS), since


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill JARVIS *and* its children (WebView2 etc).

    proc.kill() alone left orphan window processes alive, so every
    watchdog restart stacked another window on Zen's screen.
    """
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def launch(install: Path) -> int:
    env = dict(os.environ)
    env.setdefault("JARVIS_SERVER_URL", SERVER_URL)
    env.setdefault("JARVIS_WORK_DIR", str(Path.home() / "Documents" / "Jarvis Work"))
    ensure_native_window()
    print("Starting JARVIS PC app...")
    # pythonw = no console window behind the app (Windows). Log to file
    # so errors are still visible if the window does not open.
    exe = sys.executable
    pythonw = Path(exe).with_name("pythonw.exe")
    if os.name == "nt" and pythonw.exists():
        log = open(install / "jarvis.log", "ab")
        for attempt in range(4):
            hb = install / ".jarvis-heartbeat"
            try: hb.unlink()
            except OSError: pass
            proc = subprocess.Popen(
                [str(pythonw), str(install / "desktop_jarvis.py")],
                cwd=str(install), env=env, stdout=log, stderr=log)
            started = time.time(); stale_since = None
            while proc.poll() is None:
                time.sleep(5)
                try: age = time.time() - float(hb.read_text())
                except Exception: age = time.time() - started
                restart, stale_since = watchdog_decision(
                    started, time.time(), age, stale_since)
                if restart:
                    print("JARVIS not responding for minutes - "
                          "watchdog restarting...")
                    kill_tree(proc); break
            else:
                return proc.returncode or 0
        return 1
    return subprocess.call(
        [exe, str(install / "desktop_jarvis.py")], cwd=str(install), env=env)


def same_dir(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install/update + run JARVIS")
    parser.add_argument("--install-dir", type=Path, default=Path.home() / "jarvis")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--no-update", action="store_true",
                        help="skip download, just clean + launch")
    parser.add_argument("--skip-backup", action="store_true")
    args = parser.parse_args(argv)

    # ONE launcher/watchdog only. Every extra JARVIS.bat click used to
    # spawn its own setup + watchdog + window ("open it open many"),
    # and auto-update rewrote files under the running app. The lock is
    # held for this whole process; the OS frees it on exit/kill/crash.
    guard = SingleInstance("JARVIS-launcher")
    if not guard.acquired:
        focus_existing_window()
        print("JARVIS is already open - bringing that window to front.")
        return 0

    here = Path(__file__).resolve().parent
    install: Path = args.install_dir
    print(f"JARVIS folder: {install}")

    if not same_dir(here, install):
        # Opened from the ZIP: install from this copy, no download needed.
        if not args.skip_backup:
            saved = backup(install)
            if saved:
                print(f"Backup saved: {saved}")
        install.mkdir(parents=True, exist_ok=True)
        copied = overlay(here, install)
        removed = clean(install)
        print(f"Installed {copied} files, removed {len(removed)} old launchers.")
        print("Preserved: .env, memory, tasks, uploads.")
        make_shortcut(install)
        try:
            import auto_update
            auto_update.apply(install)  # sync manifest; only diffs download
        except Exception:
            pass  # next JARVIS.bat launch will sync
    elif not args.no_update:
        try:
            import auto_update
            result = auto_update.apply(install)
            removed = clean(install)
            if result["already_latest"]:
                print(f"JARVIS already latest ({result['commit'][:7]}).")
            else:
                print(f"Auto-updated from GitHub: {result['downloaded']} "
                      f"changed files, {result['deleted']} removed, "
                      f"now {result['commit'][:7]}.")
        except Exception as exc:  # offline etc: still open what's here
            print(f"Auto-update skipped ({exc}) - opening version here.")
            clean(install)
    else:
        clean(install)

    ensure_whatsapp_bridge(install)
    if args.no_launch:
        print("Done. Double-click JARVIS.bat to open JARVIS.")
        return 0
    return launch(install)


if __name__ == "__main__":
    raise SystemExit(main())
