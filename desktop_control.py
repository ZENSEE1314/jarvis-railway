"""Mouse / keyboard / screenshot control for Desktop JARVIS (Windows).

Why this exists: JARVIS had file/shell/open tools but NO way to move the
mouse, click, type, or see the screen, so "do it on my PC" tasks that need
the GUI silently went nowhere. This is stdlib-only (ctypes user32) so the
PC needs no pip install. Set JARVIS_DESKTOP_CONTROL=0 in .env to disable.

Every function returns a short text result the model (or Zen) can verify,
and fails with a clear reason instead of hanging.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

VK = {
    "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B, "tab": 0x09,
    "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10,
    "win": 0x5B, "windows": 0x5B,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


def enabled() -> bool:
    return os.getenv("JARVIS_DESKTOP_CONTROL", "1") != "0"


def _user32():
    if os.name != "nt":
        return None
    import ctypes
    return ctypes.windll.user32


def _blocked() -> str | None:
    if not enabled():
        return "Desktop control is off (JARVIS_DESKTOP_CONTROL=0 in .env)."
    if os.name != "nt":
        return "Desktop control needs Windows (this is not Windows)."
    return None


def screen_size() -> tuple[int, int]:
    user32 = _user32()
    if user32 is None:
        return (0, 0)
    return (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))


def cursor_pos() -> tuple[int, int]:
    user32 = _user32()
    if user32 is None:
        return (0, 0)
    import ctypes

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    point = POINT()
    user32.GetCursorPos(ctypes.byref(point))
    return (point.x, point.y)


def mouse_move(x: int, y: int) -> str:
    blocked = _blocked()
    if blocked:
        return blocked
    width, height = screen_size()
    x = max(0, min(int(x), max(width - 1, 0)))
    y = max(0, min(int(y), max(height - 1, 0)))
    _user32().SetCursorPos(x, y)
    time.sleep(0.05)
    return f"Mouse moved to {cursor_pos()} (screen {width}x{height})."


def mouse_click(x: int | None = None, y: int | None = None,
                button: str = "left", double: bool = False) -> str:
    blocked = _blocked()
    if blocked:
        return blocked
    if x is not None and y is not None:
        mouse_move(int(x), int(y))
    user32 = _user32()
    down, up = (0x0008, 0x0010) if button.lower() == "right" else (0x0002, 0x0004)
    for _ in range(2 if double else 1):
        user32.mouse_event(down, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(up, 0, 0, 0, 0)
        time.sleep(0.08)
    return f"{'Double-clicked' if double else 'Clicked'} {button} at {cursor_pos()}."


def mouse_scroll(amount: int = -5) -> str:
    blocked = _blocked()
    if blocked:
        return blocked
    _user32().mouse_event(0x0800, 0, 0, int(amount) * 120, 0)
    return f"Scrolled {amount} notch(es) at {cursor_pos()}."


def _send_unicode(text: str) -> None:
    import ctypes

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort),
                    ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("ki", KEYBDINPUT),
                    ("padding", ctypes.c_ubyte * 8)]

    user32 = _user32()
    for char in text:
        if char == "\n":
            press_key("enter")
            continue
        for flags in (0x0004, 0x0004 | 0x0002):  # KEYEVENTF_UNICODE [+ KEYUP]
            event = INPUT(type=1, ki=KEYBDINPUT(0, ord(char), flags, 0, None))
            user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))
        time.sleep(0.01)


def type_text(text: str) -> str:
    blocked = _blocked()
    if blocked:
        return blocked
    if not text:
        return "No text to type."
    _send_unicode(str(text)[:2000])
    return f"Typed {len(str(text)[:2000])} character(s)."


def press_key(keys: str) -> str:
    """One key or a hotkey like 'ctrl+s', 'alt+tab', 'enter'."""
    blocked = _blocked()
    if blocked:
        return blocked
    parts = [p.strip().lower() for p in str(keys).split("+") if p.strip()]
    if not parts:
        return "No key given."
    codes = []
    for part in parts:
        if part in VK:
            codes.append(VK[part])
        elif len(part) == 1:
            codes.append(_user32().VkKeyScanW(ord(part)) & 0xFF)
        else:
            return f"Unknown key: {part}. Known: {', '.join(sorted(VK))}, a-z, 0-9."
    user32 = _user32()
    for code in codes:
        user32.keybd_event(code, 0, 0, 0)
        time.sleep(0.03)
    for code in reversed(codes):
        user32.keybd_event(code, 0, 0x0002, 0)
    return f"Pressed {'+'.join(parts)}."


def screenshot(work_dir: Path, name: str = "") -> str:
    blocked = _blocked()
    if blocked:
        return blocked
    folder = Path(work_dir) / "screenshots"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name or f"screen-{time.strftime('%Y%m%d-%H%M%S')}.png")
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    script = (
        "Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
        "$b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds;"
        "$bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height;"
        "$g=[System.Drawing.Graphics]::FromImage($bmp);"
        "$g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size);"
        f"$bmp.Save('{path}');$g.Dispose();$bmp.Dispose()"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=30)
    except Exception as exc:
        return f"Screenshot failed: {exc}"
    if result.returncode != 0 or not path.is_file():
        return f"Screenshot failed: {(result.stderr or result.stdout).strip()[:300]}"
    return f"Screenshot saved: {path} ({path.stat().st_size} bytes, screen {screen_size()})."


def status() -> str:
    if os.name != "nt":
        return "Desktop control: Windows only."
    if not enabled():
        return "Desktop control: OFF (JARVIS_DESKTOP_CONTROL=0)."
    return (f"Desktop control: ON, screen {screen_size()}, "
            f"mouse at {cursor_pos()}. Tools: mouse_move, mouse_click, "
            "mouse_scroll, type_text, press_key, screenshot.")
