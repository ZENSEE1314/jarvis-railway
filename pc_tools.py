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

from mark_tools import find_files, list_files, open_target, resolve_path

MAX_READ_CHARS = 12000
MAX_OUTPUT_CHARS = 6000
SHELL_TIMEOUT_SECONDS = 60

DESTRUCTIVE = re.compile(
    r"\b(del|erase|rmdir|rd\s+/s|remove-item|format|shutdown|restart-computer|"
    r"reg\s+(add|delete)|net\s+user|diskpart|bcdedit|takeown|icacls)\b",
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
        if not path.is_file():
            return f"Not a file: {path}"
        text = path.read_text(encoding="utf-8", errors="replace")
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
                text=True, timeout=SHELL_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return f"Timed out after {SHELL_TIMEOUT_SECONDS}s: {command}"
        out = (result.stdout or "") + (("\n" + result.stderr) if result.stderr else "")
        return f"exit={result.returncode}\n{out.strip()[:MAX_OUTPUT_CHARS]}"

    def fetch_url(args: dict) -> str:
        url = str(args.get("url", ""))
        if not re.match(r"^https?://", url, re.I):
            return "Only http/https URLs can be fetched."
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
                       "run": lambda a: list_files(str(a.get("location", "desktop")))},
        "find_files": {"description": "Find files by name.",
                       "parameters": str_param("query", "Name to search for"),
                       "run": lambda a: find_files(str(a.get("query", "")))},
        "run_shell": {"description": "Run a shell command in the Jarvis work folder. Destructive commands need approval.",
                      "parameters": str_param("command", "Command to run"), "run": run_shell},
        "fetch_url": {"description": "Fetch a web page and return its text.",
                      "parameters": str_param("url", "http/https URL"), "run": fetch_url},
        "open": {"description": "Open an app, file, folder, or URL on this PC.",
                 "parameters": str_param("target", "App name, path, or URL"), "run": open_thing},
    }
