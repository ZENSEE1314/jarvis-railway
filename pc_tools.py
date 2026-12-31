"""PC tools for the JARVIS agent loop.

These are the hands the model can call: read/edit files, search, run a shell
command, open things, fetch a web page. Safety rules:

- Writes only inside the Jarvis work folder (or a folder the user named in
  JARVIS_WRITE_ROOTS, comma separated).
- Shell commands that delete, format, shut down, or change system settings
  are refused unless the caller passes approved=True (the UI asks first).
- Every tool returns a short text result the model can verify against.
"""

from __future__ import annotations

import os
import re
import subprocess
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Callable

import desktop_control
from face_swap import face_swap_status, run_face_swap
from mark_tools import find_files, list_files, open_target, resolve_path

MAX_READ_CHARS = 12000
MAX_OUTPUT_CHARS = 6000
SHELL_TIMEOUT_SECONDS = 60

DESTRUCTIVE = re.compile(
    r"\b(del|erase|rmdir|rd\s+/s|remove-item|format|shutdown|restart-computer|"
    r"reg\s+(add|delete)|net\s+user|diskpart|bcdedit|takeown|icacls)\b"
    r"|\brm\s+-[a-z]*r|remove-item[^|;]*-recurse",
    re.IGNORECASE,
)
PRIVATE_HOST = re.compile(
    r"^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|::1|0\.0\.0\.0)",
    re.IGNORECASE,
)


def write_roots(work_dir: Path) -> list[Path]:
    roots = [work_dir.resolve()]
    for raw in os.getenv("JARVIS_WRITE_ROOTS", "").split(","):
        if raw.strip():
            roots.append(resolve_path(raw).resolve())
    return roots


def _inside(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def make_tools(work_dir: Path, approve: Callable[[str], bool] | None = None) -> dict[str, dict[str, Any]]:
    """Tool registry: name -> {description, parameters, run(args)->str}."""
    work_dir.mkdir(parents=True, exist_ok=True)
    roots = write_roots(work_dir)

    def guard_write(path: Path) -> str | None:
        if _inside(path.resolve(), roots):
            return None
        return (
            f"Refused: {path} is outside the Jarvis write folders "
            f"({', '.join(str(r) for r in roots)}). Ask the user to add it to JARVIS_WRITE_ROOTS."
        )

    def read_file(args: dict) -> str:
        path = resolve_path(str(args.get("path", "")))
        if not path.is_absolute():
            # Same rule as write/edit: relative means the Jarvis work folder.
            # Before, read resolved against the process folder, so verifying
            # a file the model just wrote failed with "Not a file".
            path = work_dir / path
        if not path.is_file():
            return f"Not a file: {path}"
        with path.open(encoding="utf-8", errors="replace") as handle:
            text = handle.read(MAX_READ_CHARS + 1)
        return text[:MAX_READ_CHARS] + ("\n[truncated]" if len(text) > MAX_READ_CHARS else "")

    def write_file(args: dict) -> str:
        path = resolve_path(str(args.get("path", "")))
        if not path.is_absolute():
            path = work_dir / path
        blocked = guard_write(path)
        if blocked:
            return blocked
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(args.get("content", "")), encoding="utf-8")
        return f"Wrote {path} ({path.stat().st_size} bytes)."

    def edit_file(args: dict) -> str:
        path = resolve_path(str(args.get("path", "")))
        if not path.is_absolute():
            path = work_dir / path
        blocked = guard_write(path)
        if blocked:
            return blocked
        if not path.is_file():
            return f"Not a file: {path}"
        text = path.read_text(encoding="utf-8", errors="replace")
        old, new = str(args.get("old", "")), str(args.get("new", ""))
        if not old or old not in text:
            return "Edit failed: the exact old text was not found. Read the file first."
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return f"Edited {path}."

    def run_shell(args: dict) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            return "No command given."
        if DESTRUCTIVE.search(command) and not (approve and approve(command)):
            return f"Refused without approval (destructive/system command): {command}"
        try:
            result = subprocess.run(
                command, shell=True, cwd=str(work_dir), capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=SHELL_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return f"Timed out after {SHELL_TIMEOUT_SECONDS}s: {command}"
        out = (result.stdout or "") + (("\n" + result.stderr) if result.stderr else "")
        return f"exit={result.returncode}\n{out.strip()[:MAX_OUTPUT_CHARS]}"

    def fetch_url(args: dict) -> str:
        url = str(args.get("url", ""))
        if not re.match(r"^https?://", url, re.I):
            return "Only http/https URLs can be fetched."
        host = re.sub(r"^https?://", "", url, flags=re.I).split("/")[0].split("@")[-1]
        if PRIVATE_HOST.match(host):
            return "Refused: that is a local/private address."
        req = urllib.request.Request(url, headers={"User-Agent": "Jarvis/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read(200_000).decode("utf-8", errors="replace")
        except Exception as exc:
            return f"Fetch failed: {exc}"
        text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()[:MAX_OUTPUT_CHARS]

    def open_thing(args: dict) -> str:
        return open_target(str(args.get("target", "")))

    def safe(fn: Callable[[str], str], value: str) -> str:
        try:
            return fn(value)
        except Exception as exc:
            return f"Failed: {exc}"

    def system_status(args: dict) -> str:
        import shutil as _shutil
        lines = [f"CPU cores: {os.cpu_count()}"]
        try:
            load = os.getloadavg()[0]
            lines.append(f"Load (1m): {load:.2f}")
        except (AttributeError, OSError):
            pass
        if os.name == "nt":
            try:
                import ctypes
                class _Mem(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong),
                                ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong),
                                ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong),
                                ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong),
                                ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
                mem = _Mem(); mem.dwLength = ctypes.sizeof(_Mem)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
                lines.append(f"Memory used: {mem.dwMemoryLoad}% of "
                             f"{mem.ullTotalPhys / 1e9:.1f} GB")
            except Exception:
                pass
        disk = _shutil.disk_usage(work_dir)
        lines.append(f"Disk free: {disk.free / 1e9:.1f} GB")
        lines.append(desktop_control.status())
        status = face_swap_status(work_dir)
        lines.append(f"GPU: {status['gpu']['detail']}")
        lines.append(f"Face swap: {'installed at ' + str(status['facefusion_dir']) if status['installed'] else 'not installed'}")
        return "\n".join(lines)

    def face_swap(args: dict) -> str:
        return run_face_swap(str(args.get("source", "")), str(args.get("target", "")),
                             str(args.get("output", "")), work_dir)

    def _settings():
        from settings_store import Settings
        return Settings(work_dir / "settings.json")

    def connector_status_tool(args: dict) -> str:
        import connectors as _c
        return "\n".join(f"{c['name']}: {c['status']} - {c['detail']}"
                         for c in _c.status_list(_settings()))

    def email_unread(args: dict) -> str:
        import integrations, oauth_login
        st = _settings()
        if st.get("gmail_refresh_token"):
            items = integrations.fetch_unread_oauth(st.get("imap_user"), oauth_login.gmail_access_token(st))
        elif st.get("imap_password"):
            items = integrations.fetch_unread(st.get("imap_host"), int(st.get("imap_port","993") or 993),
                                              st.get("imap_user"), st.get("imap_password"))
        else:
            return "Gmail not linked yet. Tell Zen: Connectors > Link Gmail."
        return integrations.format_emails(items)

    def github_summary(args: dict) -> str:
        import github_tools
        st = _settings()
        if not st.get("github_token"):
            return "GitHub not linked yet. Tell Zen: Connectors > Link GitHub."
        return github_tools.summary(st.get("github_token"))

    def queue_task(args: dict) -> str:
        import task_queue
        task = task_queue.enqueue(work_dir, str(args.get("prompt", "")),
                                  kind=str(args.get("kind", "agent")),
                                  source="jarvis")
        return f"Queued task {task['id']} ({task['kind']}). It runs in the background."

    def _open_safe(args: dict) -> str:
        try:
            return open_thing(args)
        except Exception as exc:
            return f"Failed: {exc}"

    def str_param(name: str, desc: str) -> dict:
        return {"type": "object", "properties": {name: {"type": "string", "description": desc}},
                "required": [name]}

    return {
        "read_file": {"description": "Read a text file on this PC.", "parameters": str_param("path", "File path"),
                      "run": read_file},
        "write_file": {"description": "Write a whole text file (Jarvis work folder).",
                       "parameters": {"type": "object", "properties": {
                           "path": {"type": "string"}, "content": {"type": "string"}},
                           "required": ["path", "content"]}, "run": write_file},
        "edit_file": {"description": "Replace exact old text with new text in a file.",
                      "parameters": {"type": "object", "properties": {
                          "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                          "required": ["path", "old", "new"]}, "run": edit_file},
        "list_files": {"description": "List a folder (desktop, documents, downloads, or a path).",
                       "parameters": str_param("location", "Folder name or path"),
                       "run": lambda a: safe(list_files, str(a.get("location", "desktop")))},
        "find_files": {"description": "Find files by name.",
                       "parameters": str_param("query", "Name to search for"),
                       "run": lambda a: safe(find_files, str(a.get("query", "")))},
        "run_shell": {"description": "Run a shell command in the Jarvis work folder. Destructive commands need approval.",
                      "parameters": str_param("command", "Command to run"), "run": run_shell},
        "fetch_url": {"description": "Fetch a web page and return its text.",
                      "parameters": str_param("url", "http/https URL"), "run": fetch_url},
        "face_swap": {"description": "Swap a face from a source image onto a target image/video locally (FaceFusion/inswapper on the GPU). For Zen's own or consented media. If not installed, returns install instructions.",
                      "parameters": {"type": "object", "properties": {
                          "source": {"type": "string", "description": "Source face image path"},
                          "target": {"type": "string", "description": "Target image/video path"},
                          "output": {"type": "string", "description": "Output path (optional)"}},
                          "required": ["source", "target"]}, "run": face_swap},
        "system_status": {"description": "PC status: CPU, memory, disk, GPU, face-swap installed or not.",
                          "parameters": {"type": "object", "properties": {}},
                          "run": system_status},
        "connector_status": {"description": "Status of linked accounts: Gmail, GitHub, MCP, WhatsApp. Check before email/GitHub tasks.",
                       "parameters": {"type": "object", "properties": {}},
                       "run": connector_status_tool},
        "email_unread": {"description": "Read unread Gmail/email (read-only).",
                       "parameters": {"type": "object", "properties": {}},
                       "run": email_unread},
        "github_summary": {"description": "GitHub account, repos, open PRs/issues (read-only).",
                       "parameters": {"type": "object", "properties": {}},
                       "run": github_summary},
        "queue_task": {"description": "Queue a long task (agent, face_swap, install_face_swap, self_upgrade) to run in the background.",
                       "parameters": {"type": "object", "properties": {
                           "prompt": {"type": "string"}, "kind": {"type": "string"}},
                           "required": ["prompt"]}, "run": queue_task},

        "mouse_move": {"description": "Move the mouse cursor to screen x,y pixels.",
                       "parameters": {"type": "object", "properties": {
                           "x": {"type": "integer"}, "y": {"type": "integer"}},
                           "required": ["x", "y"]},
                       "run": lambda a: desktop_control.mouse_move(int(a.get("x", 0)), int(a.get("y", 0)))},
        "mouse_click": {"description": "Click the mouse, optionally at x,y first. button left/right, double true for double-click.",
                        "parameters": {"type": "object", "properties": {
                            "x": {"type": "integer"}, "y": {"type": "integer"},
                            "button": {"type": "string"}, "double": {"type": "boolean"}}},
                        "run": lambda a: desktop_control.mouse_click(a.get("x"), a.get("y"), str(a.get("button", "left")), bool(a.get("double")))},
        "mouse_scroll": {"description": "Scroll the mouse wheel; negative amount scrolls down.",
                         "parameters": {"type": "object", "properties": {"amount": {"type": "integer"}}},
                         "run": lambda a: desktop_control.mouse_scroll(int(a.get("amount", -5)))},
        "type_text": {"description": "Type text with the keyboard into the focused window.",
                      "parameters": str_param("text", "Text to type"),
                      "run": lambda a: desktop_control.type_text(str(a.get("text", "")))},
        "press_key": {"description": "Press a key or hotkey, e.g. enter, esc, ctrl+s, alt+tab.",
                      "parameters": str_param("keys", "Key or hotkey"),
                      "run": lambda a: desktop_control.press_key(str(a.get("keys", "")))},
        "screenshot": {"description": "Take a screenshot of the PC screen, saved in the Jarvis work folder.",
                       "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
                       "run": lambda a: desktop_control.screenshot(work_dir, str(a.get("name", "")))},
        "screen_agent": {"description": "Autonomous screen loop: screenshot, vision-plan, click/type, verify, repeat until done. Use for GUI tasks on Zen's PC.",
                         "parameters": str_param("task", "What to do on screen"),
                         "run": lambda a: __import__("screen_agent").run_screen_agent(str(a.get("task", "")), work_dir)[1]},
        "open": {"description": "Open an app, file, folder, or URL on this PC.",
                 "parameters": str_param("target", "App name, path, or URL"), "run": _open_safe},
    }
