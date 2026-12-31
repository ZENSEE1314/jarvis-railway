"""Single-instance guard for JARVIS (stdlib only).

Zen, 2026-12-31: "Jarvis when open it open many".
Every JARVIS.bat click used to spawn its own setup + watchdog + desktop
process, so windows, task workers, WhatsApp and bridge pollers multiplied.
One named lock per role fixes it at the source:

- Windows: named mutex (CreateMutexW). The OS releases it when the
  process dies, even on kill/crash, so no stale lock can brick JARVIS.
- POSIX: flock() on a temp lock file, same OS-release property.

The second launch exits immediately and brings the existing window to
the front instead of opening another copy.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from types import TracebackType

_ERROR_ALREADY_EXISTS = 183
_SW_RESTORE = 9


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "jarvis"


class SingleInstance:
    """Hold for the whole process lifetime; `acquired` False = duplicate."""

    def __init__(self, name: str) -> None:
        self.name = _safe_name(name)
        self.acquired = False
        self._handle: int | None = None      # Windows mutex handle
        self._file: object | None = None     # POSIX lock file object
        self._acquire()

    def _acquire(self) -> None:
        if os.name == "nt":
            self._acquire_windows()
        else:
            self._acquire_posix()

    def _acquire_windows(self) -> None:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # Local\ = per-login-session, exactly one JARVIS per desktop.
        handle = kernel32.CreateMutexW(None, False, f"Local\\{self.name}")
        if not handle:
            # Mutex creation itself failed: fail OPEN, never brick JARVIS.
            self.acquired = True
            return
        if kernel32.GetLastError() == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            self.acquired = False
            return
        self._handle = int(handle)
        self.acquired = True

    def _acquire_posix(self) -> None:
        import fcntl

        path = Path(tempfile.gettempdir()) / f"{self.name}.lock"
        fh = open(path, "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            self.acquired = False
            return
        self._file = fh
        self.acquired = True

    def release(self) -> None:
        if self._handle is not None:
            import ctypes

            ctypes.windll.kernel32.CloseHandle(self._handle)  # type: ignore[attr-defined]
            self._handle = None
        if self._file is not None:
            self._file.close()  # type: ignore[attr-defined]
            self._file = None
        self.acquired = False

    def __enter__(self) -> "SingleInstance":
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.release()


def focus_existing_window(title: str = "J.A.R.V.I.S - MARK XXXIX") -> bool:
    """Bring the already-open JARVIS window to front. Best effort."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return False
        user32.ShowWindow(hwnd, _SW_RESTORE)
        return bool(user32.SetForegroundWindow(hwnd))
    except Exception:
        return False
