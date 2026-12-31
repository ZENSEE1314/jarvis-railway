"""Desktop JARVIS UI for Windows.

This starts a local web UI with normal chat, dashboard, calendar, and PC action
support. It uses the Railway JARVIS server as the online brain.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import urllib.parse
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agent_loop import agent_status, run_agent
import task_queue
from jarvis_env import load_env
from self_upgrade import install_face_swap, self_upgrade
import desktop_control
from instant_commands import parse_mouse, parse_open_target
from mark_tools import handle_mark_tool, open_target
import connectors as connector_status
import weather as weather_service
import startup_briefing
import oauth_login
import integrations
from settings_store import Settings
from single_instance import SingleInstance, focus_existing_window
from next_step import IMAGE_EXTS, VIDEO_EXTS, is_action, is_followup, queued_reply, upload_options

ENV_FILE = load_env()  # .env next to this file / cwd; real env vars win
from pc_jarvis import DEFAULT_SERVER, DEFAULT_WORK_DIR, JarvisApi, PcActions, poll_once


def resource_path(name: str) -> Path:
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        return Path(bundle_dir) / name
    return Path(__file__).with_name(name)


DESKTOP_HTML = resource_path("desktop.html")


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


class LocalBrain:
    def __init__(self, work_dir: Path):
        self._lock = threading.Lock()
        self.root = work_dir / "brain"
        self.root.mkdir(parents=True, exist_ok=True)
        self.memory_file = self.root / "memory.json"
        self.chat_file = self.root / "chat_history.json"
        self.reminder_file = self.root / "reminders.json"
        self.skill_file = self.root / "missing_skills.json"

    def _read(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return default
        # A hand-edited / half-written file must not crash every chat.
        if isinstance(default, list) and not isinstance(data, list):
            return default
        return data

    def _write(self, path: Path, data: Any) -> None:
        tmp = path.with_suffix(path.suffix + f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def remember(self, text: str, source: str = "user") -> dict[str, Any] | None:
        with self._lock:
            return self._remember(text, source)

    def _remember(self, text: str, source: str = "user") -> dict[str, Any] | None:
        clean = text.strip()
        if len(clean) < 3:
            return None
        key = normalize(clean)[:200]
        memories = self._read(self.memory_file, [])
        now = datetime.now().isoformat(timespec="seconds")
        memories = [m for m in memories if isinstance(m, dict) and m.get("key")]
        for item in memories:
            if item["key"] == key:
                item["text"] = clean
                item["source"] = source
                item["updated_at"] = now
                item["count"] = int(item.get("count", 1)) + 1
                self._write(self.memory_file, memories)
                return item
        item = {"key": key, "text": clean, "source": source, "created_at": now, "updated_at": now, "count": 1}
        memories.append(item)
        self._write(self.memory_file, memories[-2000:])
        return item

    def log_chat(self, user_text: str, reply: str, mode: str) -> None:
        with self._lock:
            self._log_chat(user_text, reply, mode)

    def _log_chat(self, user_text: str, reply: str, mode: str) -> None:
        history = self._read(self.chat_file, [])
        history.append(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "user": user_text,
                "reply": reply,
                "mode": mode,
            }
        )
        self._write(self.chat_file, history[-1000:])

    def search(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        terms = [term for term in normalize(query).split() if len(term) > 2]
        memories = self._read(self.memory_file, [])
        scored = []
        for item in memories:
            if not isinstance(item, dict):
                continue
            haystack = item.get("key", "")
            score = sum(1 for term in terms if term in haystack)
            if score:
                scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], pair[1].get("updated_at", "")), reverse=True)
        return [item for _, item in scored[:limit]]

    def recent_chat(self, limit: int = 6) -> list[dict[str, str]]:
        """Last exchanges as model history, so follow-ups have context."""
        history = self._read(self.chat_file, [])
        messages: list[dict[str, str]] = []
        for item in history[-limit:]:
            if isinstance(item, dict) and item.get("user") and item.get("reply"):
                messages.append({"role": "user", "content": str(item["user"])[:2000]})
                messages.append({"role": "assistant", "content": str(item["reply"])[:2000]})
        return messages

    def recent(self, limit: int = 8) -> list[dict[str, Any]]:
        return self._read(self.memory_file, [])[-limit:]

    def add_reminder(self, title: str, due_at: datetime) -> dict[str, Any]:
        reminders = self._read(self.reminder_file, [])
        item = {
            "id": f"local_reminder_{int(datetime.now().timestamp())}_{len(reminders) + 1}",
            "title": title.strip(),
            "description": title.strip(),
            "agent_id": "scheduler",
            "status": "pending",
            "source": "desktop-local",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "due_at": due_at.isoformat(timespec="seconds"),
        }
        reminders.append(item)
        self._write(self.reminder_file, reminders[-1000:])
        self.remember(f"Reminder: {title.strip()} at {item['due_at']}", "reminder")
        return item

    def reminders(self) -> list[dict[str, Any]]:
        return self._read(self.reminder_file, [])

    def add_missing_skill(self, request: str, reason: str = "") -> dict[str, Any]:
        skills = self._read(self.skill_file, [])
        item = {
            "id": f"missing_skill_{int(datetime.now().timestamp())}_{len(skills) + 1}",
            "request": request,
            "reason": reason or "No local handler is installed yet.",
            "status": "needed",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "search": f"https://github.com/search?q={urllib.parse.quote(request + ' automation skill')}&type=repositories",
        }
        skills.append(item)
        self._write(self.skill_file, skills[-300:])
        return item

    def missing_skills(self) -> list[dict[str, Any]]:
        return self._read(self.skill_file, [])


WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def parse_time(text: str) -> tuple[int, int]:
    match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", text, re.I)
    if not match:
        return 9, 0
    hour = int(match.group(1))
    minute = int(match.group(2) or "0")
    meridiem = (match.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    if not meridiem and hour < 8:
        hour += 12
    return max(0, min(hour, 23)), max(0, min(minute, 59))


def parse_due_datetime(text: str) -> datetime:
    now = datetime.now()
    lowered = text.lower()
    base = now
    if "day after tomorrow" in lowered:
        base = now + timedelta(days=2)
    elif "tomorrow" in lowered:
        base = now + timedelta(days=1)
    elif "next week" in lowered:
        base = now + timedelta(days=7)
    else:
        weekday_match = re.search(r"\bnext\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", lowered)
        if weekday_match:
            target = WEEKDAYS[weekday_match.group(1)]
            days = (target - now.weekday()) % 7
            base = now + timedelta(days=days or 7)
        elif "today" in lowered:
            base = now
    date_match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lowered)
    if date_match:
        base = datetime(int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3)))
    hour, minute = parse_time(lowered)
    due = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if due < now and "today" in lowered:
        due += timedelta(days=1)
    return due


def system_stats() -> dict[str, Any]:
    """Stdlib CPU/MEM/DISK for the MARK XXXIX left panel. GPU: N/A."""
    import shutil as _shutil
    mem = None
    try:
        if os.name == "nt":
            import ctypes
            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS(); ms.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            mem = int(ms.dwMemoryLoad)
        else:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, v = line.partition(":")
                info[k] = int(v.split()[0]) if v.split() else 0
            if info.get("MemTotal"):
                mem = int(100 * (1 - info.get("MemAvailable", 0) / info["MemTotal"]))
    except Exception:
        mem = None
    try:
        usage = _shutil.disk_usage(str(Path.home()))
        disk = int(100 * usage.used / usage.total) if usage.total else None
    except Exception:
        disk = None
    try:
        load = os.getloadavg()[0]
        cpu = min(100, int(100 * load / max(1, os.cpu_count() or 1)))
    except Exception:
        cpu = None
    return {"cpu": cpu, "mem": mem, "disk": disk, "gpu": None,
            "net": "local", "procs": None}


class DesktopState:
    def __init__(self, server_url: str, token: str, work_dir: Path, speak: bool):
        self.worker_id = os.getenv("JARVIS_WORKER_ID", "pc-jarvis-desktop")
        self.api = JarvisApi(server_url, token)
        self.actions = PcActions(work_dir, speak_enabled=speak)
        self.brain = LocalBrain(work_dir)
        self.settings = Settings(work_dir / "settings.json")
        # Keep anything Zen set before: old install-folder / work-folder
        # settings + legacy .env names + free MCP defaults, saved atomically.
        here = Path(__file__).resolve().parent
        self.settings.migrate([here / "settings.json",
                               Path.home() / "jarvis" / "settings.json",
                               work_dir / "data" / "settings.json"])
        self.whatsapp = None
        self.polling = False
        self.poll_thread: threading.Thread | None = None


    def attach_whatsapp(self, port: int) -> None:
        """Start QR-linked WhatsApp on desktop (was server-only before)."""
        try:
            import wa_link
        except Exception as exc:
            print(f"WhatsApp QR not started: {exc}")
            return
        def on_message(text, image_b64=""):
            self.brain.remember(f"WhatsApp: {text}", "whatsapp")
            reply, handled = self.offline_reply(text or "Describe this photo")
            if not handled:
                data = self.api.chat(text)
                reply = data.get("response") or data.get("error") or ""
            if reply and self.whatsapp is not None:
                self.whatsapp.send(reply[:3500])
        self.whatsapp = wa_link.WhatsAppLink(
            self.actions.work_dir, port, on_message)
        connector_status.whatsapp_qr = self.whatsapp
        auth = self.actions.work_dir / "wa_auth"
        if self.settings.get("whatsapp_qr").lower() in ("1", "true", "on", "yes") or auth.exists():
            self.whatsapp.start()
            print(f"WhatsApp QR: {self.whatsapp.state} {self.whatsapp.detail}")

    # ---- Face-swap intake: ask for missing files, then really queue ----
    def faceswap_reply(self, text: str) -> tuple[str, bool]:
        lowered = text.lower()
        if "face" not in lowered or "swap" not in lowered:
            return "", False
        if "install" in lowered:
            return "", False  # install commands handled below
        work = self.actions.work_dir
        task = task_queue.find_waiting(work, "face_swap")
        payload = dict((task or {}).get("payload") or {})
        # Paths typed in chat count as supplied files.
        for raw in re.findall(r'[A-Za-z]:\\[^\s"\']+|~?/[^\s"\']+', text):
            ext = Path(raw.strip(".,")).suffix.lower()
            if ext in {".jpg", ".jpeg", ".png", ".webp"}:
                payload["source"] = raw.strip(".,")
            elif ext in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
                payload["target"] = raw.strip(".,")
        if task is None:
            task = task_queue.enqueue(work, "Face swap video", kind="face_swap",
                                      source="zen", payload=payload, status="waiting")
        elif payload != (task.get("payload") or {}):
            task = task_queue.update_task(work, task["id"], payload=payload) or task
        return self._faceswap_next(task), True

    def _faceswap_next(self, task: dict[str, Any]) -> str:
        payload = task.get("payload") or {}
        missing = []
        if not payload.get("source"):
            missing.append("1) FACE IMAGE (photo of the face to use)")
        if not payload.get("target"):
            missing.append("2) VIDEO (the video to swap into)")
        if missing:
            task_queue.update_task(self.actions.work_dir, task["id"], status="waiting",
                                   stage="Waiting for: " + ", ".join(m.split(")")[0] + ")" for m in missing),
                                   progress=0)
            return ("Face swap task created on the left (WAITING INPUT). "
                    "Send me:\n" + "\n".join(missing) +
                    "\nDrop the file(s) in FILE UPLOAD on the right. "
                    "As soon as I have both, I start automatically - no need to ask again.")
        task_queue.update_task(self.actions.work_dir, task["id"], status="pending",
                               stage="Queued", progress=0, payload=payload)
        task["status"] = "pending"; task["payload"] = payload
        return (f"Got both files. Face swap is QUEUED and will start by itself "
                f"(task {task['id']}). Watch ALL TASKS on the left: "
                "Queued -> In process (timing bar) -> Complete, with the output path.")

    # ---- Pending uploads: a sent file is never a dead end ----
    def _pending_uploads(self) -> list[str]:
        path = self.actions.work_dir / "uploads" / "pending.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return [p for p in data if Path(p).exists()] if isinstance(data, list) else []
        except Exception:
            return []

    def _save_pending(self, paths: list[str]) -> None:
        path = self.actions.work_dir / "uploads" / "pending.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(paths[-10:]), encoding="utf-8")

    def _recent_instruction(self) -> str:
        for item in reversed(self.brain.recent(20)):
            text = str(item.get("text", ""))
            if text.startswith("Zen asked: "):
                return text.removeprefix("Zen asked: ")
        return ""

    def receive_upload(self, name: str, data_b64: str) -> tuple[str, dict[str, Any] | None]:
        safe = Path(name or "upload.bin").name
        uploads = self.actions.work_dir / "uploads"; uploads.mkdir(parents=True, exist_ok=True)
        dest = uploads / f"{datetime.now().strftime('%Y%m%d%H%M%S')}-{safe}"
        dest.write_bytes(base64.b64decode(data_b64))
        ext = dest.suffix.lower()
        self.brain.remember(f"Zen uploaded file: {dest}", "upload")
        task = task_queue.find_waiting(self.actions.work_dir, "face_swap")
        if task is None and ext in IMAGE_EXTS | VIDEO_EXTS:
            # Image+video pair, or recent face-swap context: start by itself.
            pending = self._pending_uploads()
            partner = next((p for p in pending
                            if (ext in IMAGE_EXTS) != (Path(p).suffix.lower() in IMAGE_EXTS)
                            and Path(p).suffix.lower() in IMAGE_EXTS | VIDEO_EXTS), "")
            recent = self._recent_instruction().lower()
            if partner or ("face" in recent and "swap" in recent):
                payload = {}
                for p in (partner, str(dest)):
                    if not p:
                        continue
                    payload["source" if Path(p).suffix.lower() in IMAGE_EXTS else "target"] = p
                task = task_queue.enqueue(self.actions.work_dir, "Face swap video",
                                          kind="face_swap", source="zen",
                                          payload=payload, status="waiting")
                self._save_pending([p for p in pending if p != partner])
                return self._faceswap_next(task), task
        if task is None:
            self._save_pending(self._pending_uploads() + [str(dest)])
            return f"Saved {dest.name}. {upload_options(ext)}", None
        payload = dict(task.get("payload") or {})
        if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} and not payload.get("source"):
            payload["source"] = str(dest)
        elif ext in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"} and not payload.get("target"):
            payload["target"] = str(dest)
        elif ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            payload["target"] = str(dest)  # second image = target image
        else:
            return f"Saved {dest.name}, but face swap needs an image + a video.", task
        task = task_queue.update_task(self.actions.work_dir, task["id"], payload=payload) or task
        return self._faceswap_next(task), task

    def _resume_next(self) -> str:
        """yes/do it/proceed: continue the active task, never ask 'what?'."""
        work = self.actions.work_dir
        waiting = task_queue.find_waiting(work, "face_swap")
        if waiting:
            return self._faceswap_next(waiting)
        for task in task_queue.list_tasks(work, limit=20):
            if task.get("status") in ("pending", "running", "waiting"):
                return (f"Already on it: {task.get('prompt', '')[:80]} is "
                        f"{task['status'].upper()} (task {task['id']}, "
                        f"{task.get('stage', '')}). Watch ALL TASKS on the left.")
        last = self._recent_instruction()
        if last and not is_followup(last):
            pending = self._pending_uploads()
            prompt = last + (("\nUploaded file(s) to use: " + ", ".join(pending)) if pending else "")
            self._save_pending([])
            task = task_queue.enqueue(work, prompt, kind="agent", source="zen")
            return queued_reply(task, last)
        return ("Nothing waiting, Sir. Give me the task and I plan it, ask only "
                "for what is missing, execute it, and report - e.g. 'do face swap video'.")

    def offline_reply(self, text: str, agent_available: bool = False) -> tuple[str, bool]:
        """Exact local commands only.

        When the agent loop is configured it must get real tasks: the regex
        handlers below used to hijack "open Blender and make...", "find a
        better...", "schedule..." before the model ever saw them. And every
        message was saved as "memory", drowning real facts in chat noise.
        """
        lowered = text.lower().strip().rstrip(".!")
        if is_followup(text):
            return self._resume_next(), True
        screen_match = re.match(r"^(?:screen agent|control my pc(?: and)?|on my screen)[:\s]+(.+)$", text, re.I)
        if screen_match:
            task = task_queue.enqueue(self.actions.work_dir, screen_match.group(1).strip(),
                                      kind="screen_agent", source="zen")
            return queued_reply(task, "screenshot -> plan -> act -> verify on your screen: "
                                + screen_match.group(1).strip()), True
        pending = self._pending_uploads()
        if pending and is_action(text) and "face" not in lowered:
            self._save_pending([])
            task = task_queue.enqueue(
                self.actions.work_dir,
                text + "\nUploaded file(s) to use: " + ", ".join(pending),
                kind="agent", source="zen")
            return queued_reply(task, f"use {Path(pending[-1]).name} and do: {text}"), True
        fs_reply, fs_handled = self.faceswap_reply(text)
        if fs_handled:
            return fs_reply, True
        if lowered in {"upgrade yourself", "update yourself", "upgrade jarvis",
                       "update jarvis", "self upgrade"}:
            return self_upgrade(), True
        if lowered == "install face swap":
            return ("Face swap install downloads FaceFusion (large) into the Jarvis "
                    "Work folder and installs it for your GPU. It runs as a background "
                    "task. Say 'install face swap confirm' to start it."), True
        if lowered == "install face swap confirm":
            task = task_queue.enqueue(self.actions.work_dir, "Install FaceFusion",
                                      kind="install_face_swap", source="zen")
            return (f"Installing face swap in the background (task {task['id']}). "
                    "Ask 'task status' later, or check the Jarvis Work folder."), True
        if lowered in {"task status", "tasks", "show tasks"}:
            tasks = task_queue.list_tasks(self.actions.work_dir, limit=8)
            if not tasks:
                return "No queued tasks.", True
            return "\n".join(
                f"- {t['id']} {t.get('status')} {t.get('kind')}: "
                f"{str(t.get('prompt', ''))[:60]}"
                + (f" | {str(t.get('result') or t.get('error'))[:100]}"
                   if t.get("status") in ("done", "failed") else "")
                for t in tasks), True

        # Instant PC actions, BEFORE the model: simple open/move/click/type
        # used to wait on the free-model chain (minutes, or no reply at
        # all when every model timed out) and the job queue stayed empty
        # because chat never enqueues. Complex asks still go to the agent.
        target = parse_open_target(text)
        if target:
            if target == "work folder":
                return self.actions.run_command("work folder"), True
            if target == "jarvis folder":
                return open_target(str(Path(__file__).resolve().parent)), True
            return open_target(target), True
        action = parse_mouse(text)
        if action:
            kind = action[0]
            if kind == "move":
                return desktop_control.mouse_move(action[1], action[2]), True
            if kind == "click":
                return desktop_control.mouse_click(action[1], action[2], action[3], action[4]), True
            if kind == "scroll":
                return desktop_control.mouse_scroll(action[1]), True
            if kind == "key":
                return desktop_control.press_key(action[1]), True
            if kind == "type":
                return desktop_control.type_text(action[1]), True
            if kind == "screenshot":
                return desktop_control.screenshot(self.actions.work_dir), True
        if lowered in {"list skills", "show skills", "skills"}:
            try:
                from skills_loader import list_skills
                return "Bundled skills: " + ", ".join(list_skills()), True
            except Exception:
                return "No bundled skills found.", True

        if not agent_available and any(phrase in lowered for phrase in ["find skill", "install skill", "add skill", "get skill", "find tool", "install tool", "add tool"]):
            skill = self.brain.add_missing_skill(text, "User asked JARVIS to find or add a capability.")
            return (
                "I logged this as a missing skill to add next.\n"
                f"Request: {skill['request']}\n"
                f"GitHub search: {skill['search']}"
            ), True

        if not agent_available:
            mark_reply, mark_handled = handle_mark_tool(text)
            if mark_handled:
                return mark_reply, True

        if lowered in {"hi", "hello", "hey", "jarvis"}:
            return "Yes Sir. I am here, listening from your PC.", True
        if lowered in {"time", "what time is it", "what is the time"}:
            return f"It is {datetime.now().strftime('%I:%M %p')}.", True
        if lowered in {"date", "today", "what date is it", "what is today"}:
            return f"Today is {datetime.now().strftime('%A, %B %d, %Y')}.", True

        if not agent_available and re.match(r"^(open|launch|start)\s+", lowered):
            return self.actions.run_command(text), True
        if any(phrase in lowered for phrase in ["open work folder", "show work folder", "where is my work folder"]):
            return self.actions.run_command("work folder"), True
        if not agent_available and re.match(r"^(save note|take note|note)\s+", lowered):
            note_text = re.sub(r"^(save note|take note|note)\s+", "note ", text, flags=re.I)
            result = self.actions.run_command(note_text)
            self.brain.remember(text, "note")
            return f"Saved the note here: {result}", True
        if any(phrase in lowered for phrase in ["show reminders", "list reminders", "what reminders", "my reminders"]):
            reminders = self.brain.reminders()
            if not reminders:
                return "You have no local reminders yet.", True
            lines = [
                f"- {item['title']} at {datetime.fromisoformat(item['due_at']).strftime('%A, %B %d at %I:%M %p')}"
                for item in reminders[-10:]
            ]
            return "Your local reminders:\n" + "\n".join(lines), True
        if re.match(r"^(jarvis[,\s]+)?(please\s+)?(remind me|set (a )?reminder|add (a )?reminder|schedule)\b", lowered):
            title = text.strip()
            title = re.sub(r"^(jarvis\s+)?(please\s+)?", "", title, flags=re.I).strip()
            title = re.sub(r"^(remind\s+me\s+to|remind\s+me|remind|set\s+a\s+reminder\s+to|set\s+reminder\s+to|set\s+a\s+reminder|set\s+reminder|schedule\s+a\s+meeting|schedule|add\s+a\s+reminder|add\s+reminder)\b", "", title, flags=re.I).strip()
            title = re.sub(r"^(to|for|about)\b", "", title, flags=re.I).strip()
            title = re.sub(r"\b(today|tomorrow|day after tomorrow|next week|next monday|next tuesday|next wednesday|next thursday|next friday|next saturday|next sunday)\b", "", title, flags=re.I)
            title = re.sub(r"\b(at|on)?\s*\d{1,2}(:\d{2})?\s*(am|pm)?\b", "", title, flags=re.I)
            title = title.strip()
            title = re.sub(r"^(to|for|about)\b", "", title, flags=re.I)
            title = re.sub(r"\s+", " ", title).strip(" ,.-") or text
            due = parse_due_datetime(text)
            reminder = self.brain.add_reminder(title, due)
            try:
                self.api.create_task(title, "scheduler")
            except Exception:
                pass
            return f"Reminder set for {due.strftime('%A, %B %d at %I:%M %p')}: {reminder['title']}", True
        remember_match = re.match(r"^(remember|remember that)\s+(.+)$", text, flags=re.I)
        if remember_match:
            memory = remember_match.group(2).strip()
            self.brain.remember(memory, "explicit")
            return f"I will remember: {memory}", True
        if any(phrase in lowered for phrase in ["what do you remember", "search memory", "find memory", "what did i ask"]):
            query = re.sub(r"(what do you remember about|what do you remember|search memory|find memory|what did i ask)", "", text, flags=re.I).strip()
            matches = self.brain.search(query or text) if query else self.brain.recent()
            if not matches:
                return "I do not have matching local memory yet.", True
            lines = [f"- {item['text']} ({item.get('updated_at', '')})" for item in matches]
            return "Here is what I found in my local brain:\n" + "\n".join(lines), True
        return "", False

    def dashboard(self) -> dict[str, Any]:
        remote = self.api.request("GET", "/api/dashboard", timeout=3)
        if not isinstance(remote, dict) or remote.get("error"):
            remote = {"agents": [], "tasks": [], "memory": [], "logs": [], "connectors": [], "counts": {}}
        reminders = self.brain.reminders()
        missing_skills = self.brain.missing_skills()
        local_tasks = [{
            "id": t.get("id"), "title": str(t.get("prompt", ""))[:90] or t.get("kind", "Task"),
            "description": str(t.get("result") or t.get("error") or ""),
            "agent_id": t.get("kind", "local"), "status": t.get("status", ""),
            "created_at": t.get("created_at", ""), "updated_at": t.get("updated_at", t.get("created_at", "")),
            "due_at": t.get("created_at", ""), "source": "pc-queue",
            "progress": t.get("progress", 0), "stage": t.get("stage", ""),
            "elapsed_seconds": t.get("elapsed_seconds", 0),
            "eta_seconds": t.get("eta_seconds", 0),
            "remaining_seconds": t.get("remaining_seconds", 0),
            "started_at": t.get("started_at", ""), "finished_at": t.get("finished_at", ""),
        } for t in task_queue.list_tasks(self.actions.work_dir, limit=200)]
        tasks = list(remote.get("tasks", [])) + local_tasks + reminders + [
            {
                "id": item["id"],
                "title": f"Install skill: {item['request'][:70]}",
                "description": item["reason"],
                "agent_id": "coder",
                "status": item["status"],
                "created_at": item["created_at"],
                "updated_at": item["created_at"],
                "due_at": item["created_at"],
                "source": "desktop-local",
            }
            for item in missing_skills
        ]
        remote["tasks"] = tasks
        remote["local_reminders"] = reminders
        remote["missing_skills"] = missing_skills
        remote["counts"] = {
            "pending": sum(1 for task in tasks if task.get("status") in {"pending", "needed"}),
            "running": sum(1 for task in tasks if task.get("status") == "running"),
            "done": sum(1 for task in tasks if task.get("status") == "done"),
            "error": sum(1 for task in tasks if task.get("status") == "error"),
        }
        return remote

    def briefing(self) -> dict[str, Any]:
        """Startup briefing for the activity panel + voice (see
        startup_briefing.py). Parallel + timed out, so opening Jarvis
        never waits on weather/email/Railway. Email = headers only."""
        st = self.settings

        def email() -> Any:
            if not (st.get("gmail_refresh_token") or
                    (st.get("imap_host") and st.get("imap_user")
                     and st.get("imap_password"))):
                return None  # not set up yet
            if st.get("gmail_refresh_token"):
                return integrations.fetch_unread_oauth(
                    st.get("imap_user"), oauth_login.gmail_access_token(st, timeout=5),
                    limit=5, timeout=5)
            return integrations.fetch_unread(
                st.get("imap_host"), int(st.get("imap_port", "993") or 993),
                st.get("imap_user"), st.get("imap_password"), limit=5, timeout=5)

        result = startup_briefing.build_briefing(
            weather_fn=lambda: weather_service.get_weather(
                lat=1.13, lon=104.05, place="Batam"),
            email_fn=email,
            jobs_fn=lambda: task_queue.list_tasks(self.actions.work_dir, limit=50))
        result["voice_on"] = st.get("voice", "on").lower() not in (
            "off", "0", "false", "no")
        return result

    def execute_queued_task(self, task: dict[str, Any]) -> tuple[bool, str, str]:
        """Run one queued task. Returns (ok, result, error)."""
        kind = task.get("kind", "agent")
        payload = task.get("payload") or {}
        if kind == "face_swap":
            from face_swap import run_face_swap
            result = run_face_swap(str(payload.get("source", "")),
                                   str(payload.get("target", "")),
                                   str(payload.get("output", "")),
                                   self.actions.work_dir)
            return result.startswith("Face swap done"), result, "" if result.startswith("Face swap done") else result
        if kind == "install_face_swap":
            result = install_face_swap(self.actions.work_dir)
            return ("installed" in result.lower()), result, ""
        if kind == "screen_agent":
            from screen_agent import run_screen_agent
            ok, msg = run_screen_agent(str(task.get("prompt", "")), self.actions.work_dir)
            return ok, msg if ok else "", "" if ok else msg
        if kind == "self_upgrade":
            result = self_upgrade()
            return ("failed" not in result.lower() and "stopped" not in result.lower()), result, ""
        agent = run_agent(str(task.get("prompt", "")), self.actions.work_dir,
                          history=self.brain.recent_chat())
        if agent["ok"]:
            return True, agent["reply"], ""
        return False, "", agent.get("error") or "agent failed"

    def start_task_worker(self, interval: int = 5) -> None:
        """Background worker for the Muse/Zen task queue (file + API)."""
        if getattr(self, "_task_worker_on", False):
            return
        self._task_worker_on = True
        recovered = task_queue.recover_stale_running(self.actions.work_dir)
        if recovered:
            self.brain.log_chat("[jarvis restart]",
                                f"Re-queued {recovered} interrupted task(s).", "task")

        def loop() -> None:
            import time
            while self._task_worker_on:
                try:
                    task = task_queue.claim_next(self.actions.work_dir)
                except Exception:
                    task = None
                if task is None:
                    time.sleep(interval)
                    continue
                stop = threading.Event()
                def heartbeat() -> None:
                    import time as _t
                    started = _t.monotonic(); eta = max(30, int(task.get("eta_seconds") or 180))
                    while not stop.wait(3):
                        pct = min(92, 5 + int(87 * (_t.monotonic() - started) / eta))
                        task_queue.update_progress(self.actions.work_dir, task["id"], pct,
                                                   f"In process ({task.get('kind', 'task')})")
                threading.Thread(target=heartbeat, daemon=True).start()
                try:
                    ok, result, error = self.execute_queued_task(task)
                except Exception as exc:
                    ok, result, error = False, "", str(exc)
                finally:
                    stop.set()
                if not ok and not error:
                    error = result or "Task failed without a reason."
                task_queue.finish(self.actions.work_dir, task, ok, result, error)
                self.brain.remember(
                    f"Task {task['id']} ({task.get('kind')}): {task.get('prompt', '')} -> "
                    f"{'Complete' if ok else 'Failed'}: {(result or error)[:300]}", "task")
                self.brain.log_chat(f"[task {task['id']}] {task.get('prompt', '')}",
                                    result or error, "task")

        threading.Thread(target=loop, daemon=True).start()

    def start_polling(self, interval: int = 20) -> None:
        if self.polling:
            return
        self.polling = True

        def loop() -> None:
            import time

            while self.polling:
                poll_once(self.api, self.actions, self.worker_id, "")
                time.sleep(interval)

        self.poll_thread = threading.Thread(target=loop, daemon=True)
        self.poll_thread.start()

    def stop_polling(self) -> None:
        self.polling = False


def response(handler: BaseHTTPRequestHandler, status: int, body: Any, content_type: str = "application/json") -> None:
    if isinstance(body, (dict, list)):
        raw = json.dumps(body).encode("utf-8")
    elif isinstance(body, str):
        raw = body.encode("utf-8")
    else:
        raw = bytes(body)
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
    handler.end_headers()
    handler.wfile.write(raw)


class DesktopHandler(BaseHTTPRequestHandler):
    state: DesktopState

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_OPTIONS(self) -> None:
        response(self, 204, b"")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path in {"/", "/desktop"}:
                if not DESKTOP_HTML.is_file():
                    response(self, 500, {"error": f"desktop.html missing next to desktop_jarvis.py ({DESKTOP_HTML})"})
                    return
                response(self, 200, DESKTOP_HTML.read_text(encoding="utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/dashboard":
                response(self, 200, self.state.dashboard())
                return
            if parsed.path == "/api/agent-status":
                response(self, 200, {**agent_status(),
                                     "env_file": str(ENV_FILE) if ENV_FILE else None,
                                     "work_dir": str(self.state.actions.work_dir)})
                return
            if parsed.path == "/api/tasks":
                response(self, 200, {"tasks": task_queue.list_tasks(
                    self.state.actions.work_dir)})
                return
            if parsed.path.startswith("/api/tasks/"):
                task = task_queue.get_task(self.state.actions.work_dir,
                                           parsed.path.rsplit("/", 1)[-1])
                response(self, 200 if task else 404, task or {"error": "No such task"})
                return
            if parsed.path == "/api/bridge/pairing":
                try:
                    import bridge_worker as _bw
                    response(self, 200, _bw.pairing_state())
                except Exception as exc:
                    response(self, 200, {"status": "error", "error": str(exc)[:160]})
                return
            if parsed.path == "/api/connectors":
                # Instant: cached status only. Real checks run behind it.
                connector_status.refresh_async(self.state.settings)
                response(self, 200, {"connectors": connector_status.status_list(self.state.settings),
                                     "cached": True})
                return
            if parsed.path == "/api/settings":
                response(self, 200, {"settings": self.state.settings.public()})
                return
            if parsed.path == "/api/whatsapp/link":
                wa = self.state.whatsapp
                response(self, 200, wa.public() if wa else
                         {"state": "unavailable", "detail": "WhatsApp QR not started.",
                          "qr": "", "number": "", "unavailable": "not started"})
                return
            if parsed.path in ("/api/oauth/github/status", "/api/oauth/gmail/status"):
                response(self, 200, oauth_login.status(parsed.path.split("/")[3])); return
            if parsed.path == "/oauth/gmail/callback":
                qs = urllib.parse.parse_qs(parsed.query)
                port = self.server.server_address[1]
                result = oauth_login.gmail_callback(
                    self.state.settings, (qs.get("code") or [""])[0],
                    f"http://127.0.0.1:{port}/oauth/gmail/callback")
                response(self, 200, "<h2>" + result.get("detail", "Done") +
                         "</h2><p>Close this tab, go back to Jarvis Connectors.</p>",
                         "text/html; charset=utf-8"); return
            if parsed.path == "/api/email":
                st = self.state.settings
                if not (st.get("gmail_refresh_token") or
                        (st.get("imap_host") and st.get("imap_user") and st.get("imap_password"))):
                    response(self, 200, {"configured": False, "emails": []})
                    return
                try:
                    items = (integrations.fetch_unread_oauth(
                        st.get("imap_user"), oauth_login.gmail_access_token(st, timeout=5),
                        timeout=5)
                        if st.get("gmail_refresh_token") else
                        integrations.fetch_unread(
                        st.get("imap_host"), int(st.get("imap_port", "993") or 993),
                        st.get("imap_user"), st.get("imap_password"), timeout=5))
                    response(self, 200, {"configured": True, "emails": items})
                except Exception as exc:
                    response(self, 200, {"configured": True, "emails": [],
                                         "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
                return
            if parsed.path == "/api/briefing":
                response(self, 200, self.state.briefing())
                return
            if parsed.path == "/api/update/status":
                import auto_update
                response(self, 200, auto_update.check(
                    Path(__file__).resolve().parent))
                return
            if parsed.path == "/api/system":
                response(self, 200, system_stats())
                return
            if parsed.path == "/api/heartbeat":
                response(self, 200, {"ok": True}); return
            if parsed.path == "/api/health":
                remote = self.state.api.request("GET", "/health", timeout=3)
                if not isinstance(remote, dict):
                    remote = {}
                status = agent_status()
                remote.setdefault("status", "local")
                remote["agent"] = status
                if status["providers"]:
                    remote["model"] = status["providers"][0]["models"][0]
                response(self, 200, remote)
                return
        except Exception as exc:
            response(self, 500, {"error": f"Desktop JARVIS error: {exc}"})
            return
        response(self, 404, {"error": "Not found"})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON object expected")
        except Exception:
            response(self, 400, {"error": "Bad request body"})
            return
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/tasks":
            # Muse -> JARVIS bridge. Localhost only; if JARVIS_TASK_TOKEN is
            # set in .env, callers must send it as X-Jarvis-Token.
            expected = os.getenv("JARVIS_TASK_TOKEN", "").strip()
            if expected and self.headers.get("X-Jarvis-Token", "") != expected:
                response(self, 401, {"error": "Bad or missing X-Jarvis-Token"})
                return
            try:
                task = task_queue.enqueue(
                    self.state.actions.work_dir,
                    str(payload.get("prompt", "")),
                    kind=str(payload.get("kind", "agent")),
                    source=str(payload.get("source", "muse")),
                    payload=payload.get("payload") if isinstance(payload.get("payload"), dict) else {})
            except ValueError as exc:
                response(self, 400, {"error": str(exc)})
                return
            response(self, 202, task)
            return

        if parsed.path == "/api/upload":
            try:
                reply, task = self.state.receive_upload(
                    str(payload.get("name", "")), str(payload.get("data", "")))
            except Exception as exc:
                response(self, 400, {"error": f"Upload failed: {exc}"}); return
            self.state.brain.log_chat(f"[upload] {payload.get('name', '')}", reply, "upload")
            response(self, 200, {"response": reply, "task": task}); return

        if parsed.path == "/api/chat":
            text = str(payload.get("text", "")).strip()
            if not text:
                response(self, 400, {"error": "No text"})
                return

            status = agent_status()
            # Remember EVERY instruction, so close/reopen keeps context.
            self.state.brain.remember(f"Zen asked: {text}", "instruction")
            local_reply, handled = self.state.offline_reply(text, agent_available=status["configured"])
            if handled:
                self.state.brain.log_chat(text, local_reply, "offline")
                try:
                    self.state.api.activity(self.state.worker_id, "offline_reply", local_reply, {"text": text})
                except Exception:
                    pass
                response(self, 200, {"response": local_reply, "local": True, "mode": "offline"})
                return

            # Agent loop on this PC: free models call PC tools, see results,
            # verify, then answer. History + memory go with it, and a
            # failure is shown to Zen (with the real reason) instead of
            # silently falling through to a generic Railway reply.
            agent_error = ""
            if status["configured"]:
                history = self.state.brain.recent_chat()
                matches = self.state.brain.search(text, limit=3)
                if matches:
                    history.insert(0, {"role": "system", "content": "Local memory:\n" +
                                       "\n".join(f"- {item['text']}" for item in matches)})
                try:
                    agent = run_agent(text, self.state.actions.work_dir, history=history)
                except Exception as exc:
                    agent = {"ok": False, "reply": "", "steps": [], "error": str(exc)}
                if agent["ok"] and agent["reply"]:
                    self.state.brain.log_chat(text, agent["reply"], "agent")
                    response(self, 200, {"response": agent["reply"], "local": True,
                                         "mode": "agent", "steps": agent["steps"]})
                    return
                agent_error = agent.get("error") or "agent gave no reply"
                if agent.get("steps"):
                    done = "; ".join(f"{step['tool']}: {step['result'][:120]}"
                                     for step in agent["steps"])
                    reply = f"I did part of it, then stopped. {agent_error}\nSteps: {done}"
                    self.state.brain.log_chat(text, reply, "agent-partial")
                    response(self, 200, {"response": reply, "local": True,
                                         "mode": "agent", "steps": agent["steps"],
                                         "error": agent_error})
                    return

            if is_action(text):
                # No dead reply / dead queue: worker really runs this task
                # and reports Complete/Failed on the left, even after reopen.
                task = task_queue.enqueue(self.state.actions.work_dir, text,
                                          kind="agent", source="zen")
                reply = queued_reply(task, text)
                if agent_error:
                    reply = f"Direct run hit: {agent_error}\n" + reply
                self.state.brain.log_chat(text, reply, "queued")
                response(self, 200, {"response": reply, "local": True,
                                     "mode": "queued", "task": task})
                return

            memory_matches = self.state.brain.search(text, limit=3)
            memory_context = ""
            if memory_matches:
                memory_context = "\n\nLocal memory context:\n" + "\n".join(f"- {item['text']}" for item in memory_matches)

            data = self.state.api.chat(text + memory_context)
            ai_text = data.get("response") or data.get("error") or ""
            if not ai_text or "are unavailable" in ai_text or "connectivity issues" in ai_text:
                matches = self.state.brain.search(text) or self.state.brain.recent(5)
                if matches:
                    ai_text = "I am offline from the online model, but my local brain found:\n" + "\n".join(
                        f"- {item['text']}" for item in matches
                    )
                else:
                    ai_text = "The online model is unavailable. I saved this to my local brain and can still handle PC actions, notes, memory, files, and reminders."
            if agent_error:
                ai_text = f"[PC agent failed: {agent_error}]\n{ai_text}"
            elif not status["configured"] and status["hint"]:
                ai_text = f"[PC agent off: {status['hint']}]\n{ai_text}"
            self.state.brain.log_chat(text, ai_text, "online")
            response(self, 200, {"response": ai_text, "local": False, "mode": "online", "dashboard": data.get("dashboard")})
            return

        if parsed.path in ("/api/oauth/github/start", "/api/oauth/gmail/start"):
            svc = parsed.path.split("/")[3]
            port = self.server.server_address[1]
            result = (oauth_login.github_start(self.state.settings) if svc == "github"
                      else oauth_login.gmail_start(
                          self.state.settings, f"http://127.0.0.1:{port}/oauth/gmail/callback"))
            response(self, 200, result); return
        if parsed.path == "/api/update/apply":
            # Download only changed files from GitHub main, then Zen
            # restarts JARVIS (close + JARVIS.bat) to run the new code.
            import auto_update
            try:
                result = auto_update.apply(Path(__file__).resolve().parent)
                result["restart_required"] = not result["already_latest"]
                response(self, 200, result)
            except Exception as exc:
                response(self, 200, {"ok": False, "error": str(exc)[:200]})
            return
        if parsed.path == "/api/settings":
            response(self, 200, {"saved": self.state.settings.update(payload)})
            return
        if parsed.path == "/internal/whatsapp/event":
            wa = self.state.whatsapp
            if wa is None or not wa.check_secret(self.headers.get("x-internal-secret", "")):
                response(self, 403, {"error": "Forbidden"}); return
            wa.handle_event(payload); response(self, 200, {"ok": True}); return
        if parsed.path in ("/api/whatsapp/link/start", "/api/whatsapp/link/stop"):
            wa = self.state.whatsapp
            if wa is None:
                response(self, 200, {"state": "unavailable", "detail": "WhatsApp QR not started.",
                                     "qr": "", "number": "", "unavailable": "not started"}); return
            if parsed.path.endswith("/start"):
                self.state.settings.update({"whatsapp_qr": "on"}); wa.start()
            else:
                self.state.settings.update({"whatsapp_qr": "off"})
                wa.stop(unlink=bool(payload.get("unlink")))
            response(self, 200, wa.public()); return
        if parsed.path == "/api/connectors/refresh":
            started = connector_status.refresh_async(self.state.settings, force=True)
            response(self, 202, {"refreshing": started,
                                 "connectors": connector_status.status_list(self.state.settings)})
            return
        if parsed.path.startswith("/api/connectors/") and parsed.path.endswith("/test"):
            cid = parsed.path.split("/")[3]
            try:
                response(self, 200, connector_status.test(self.state.settings, cid))
            except KeyError:
                response(self, 404, {"error": "Unknown connector"})
            return
        if parsed.path == "/api/speak":
            # Async: TTS spawns PowerShell; never hold the request (or
            # the UI thread behind it) while it starts.
            threading.Thread(target=self.state.actions.say,
                             args=(str(payload.get("text", "")),),
                             daemon=True).start()
            response(self, 202, {"ok": True, "queued": True})
            return

        if parsed.path == "/api/poll/start":
            self.state.start_polling()
            response(self, 200, {"polling": True})
            return

        if parsed.path == "/api/poll/stop":
            self.state.stop_polling()
            response(self, 200, {"polling": False})
            return

        if parsed.path == "/api/poll/once":
            count = poll_once(self.state.api, self.state.actions, self.state.worker_id, "")
            response(self, 200, {"processed": count})
            return

        response(self, 404, {"error": "Not found"})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the JARVIS desktop UI.")
    parser.add_argument("--server", default=os.getenv("JARVIS_SERVER_URL", DEFAULT_SERVER))
    parser.add_argument("--token", default=os.getenv("JARVIS_WORKER_TOKEN", ""))
    parser.add_argument("--work-dir", default=os.getenv("JARVIS_WORK_DIR", str(DEFAULT_WORK_DIR)))
    try:
        default_port = int(os.getenv("JARVIS_DESKTOP_PORT", "8765"))
    except ValueError:
        default_port = 8765
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--no-open", action="store_true",
                        help="server only, no window (testing)")
    parser.add_argument("--browser", action="store_true",
                        help="old mode: open in browser tab instead of PC app window")
    parser.add_argument("--speak", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    # ONE desktop app only, even if launched directly (not via JARVIS.bat):
    # a duplicate would double the task worker, WhatsApp and bridge pollers.
    global _instance_guard
    _instance_guard = SingleInstance("JARVIS-desktop")
    if not _instance_guard.acquired:
        focus_existing_window()
        print("JARVIS is already open - bringing that window to front.")
        return 0
    start_heartbeat()  # before any slow startup work: watchdog food

    # Expand %USERPROFILE% / ~ that env.example-style values may contain.
    work_dir = Path(os.path.expandvars(os.path.expanduser(args.work_dir)))
    DesktopHandler.state = DesktopState(args.server, args.token, work_dir, args.speak)
    # Railway ping in the background: it used to block startup for up to
    # 60s when Railway was slow/down, so JARVIS looked dead on launch.
    threading.Thread(
        target=DesktopHandler.state.api.activity,
        args=(DesktopHandler.state.worker_id, "desktop_online",
              f"Desktop JARVIS online. Work folder: {work_dir}"),
        daemon=True,
    ).start()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DesktopHandler)
    except OSError as exc:
        print(f"Cannot start on port {args.port}: {exc}")
        print("JARVIS may already be running. Close the old window, or run:")
        print("  python desktop_jarvis.py --port 8766")
        return 1
    DesktopHandler.state.start_task_worker()
    def _update_watch() -> None:
        import time as _time
        import auto_update as _au
        while True:
            _time.sleep(_au.CHECK_EVERY_SECONDS)
            st = _au.check(Path(__file__).resolve().parent)
            if st.get("update_available"):
                print(f"JARVIS update available: {st['latest'][:7]} "
                      "(banner in window, or restart JARVIS).", flush=True)
    threading.Thread(target=_update_watch, daemon=True).start()
    DesktopHandler.state.attach_whatsapp(args.port)
    connector_status.refresh_async(DesktopHandler.state.settings, force=True)  # warm cache off UI path
    # Muse bridge: poll Railway for Muse tasks, run them here on the PC.
    try:
        import bridge_worker as _bw
        _st = DesktopHandler.state
        def _bridge_execute(task):
            return _st.execute_queued_task({
                "kind": task.get("kind", "agent"),
                "prompt": task.get("description", ""),
                "payload": task.get("payload") or {}})
        def _on_paired(token, server):
            _st.api.token = token
            _st.api.server_url = server
        _bw.start_bridge_thread(
            _bridge_execute, _st.actions.work_dir,
            env_path=ENV_FILE or Path(__file__).resolve().parent / ".env",
            on_paired=_on_paired)
        if _bw.bridge_token():
            print("Muse bridge ON: polling Railway for Muse tasks.")
        else:
            print("Muse bridge pairing: scan the QR code in the JARVIS "
                  "window (or approve the code shown there) to connect.")
    except Exception as _exc:
        print(f"Muse bridge not started: {_exc}")
    if os.getenv("JARVIS_PC_POLL", "1") != "0":
        # Muse tasks JARVIS remotely via Railway: poll, run agent on PC,
        # complete with the result. JARVIS_PC_POLL=0 turns this off.
        DesktopHandler.state.start_polling()
    url = f"http://127.0.0.1:{args.port}/desktop"
    status = agent_status()
    print(f"Desktop JARVIS running at {url}", flush=True)
    print(f"Work folder: {work_dir}", flush=True)
    print(f".env: {ENV_FILE if ENV_FILE else 'not found (copy env.example to .env next to desktop_jarvis.py)'}")
    if status["configured"]:
        chain = " -> ".join(f"{p['name']} ({p['models'][0]})" for p in status["providers"])
        print(f"PC agent: ON, free models: {chain}")
    else:
        print(f"PC agent: OFF. {status['hint']}")
    print("JARVIS PC app window opening (no browser). Close it to stop.", flush=True)
    if args.no_open:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if args.browser:
        import webbrowser
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    return run_native_window(server, url)


class _WindowApi:
    """JS bridge for the native window (Float button resizes the app)."""
    def __init__(self):
        self.window = None
        self.small = False

    def toggle_float(self):
        self.small = not self.small
        if self.window is not None:
            if self.small:
                self.window.resize(520, 760)
                self.window.on_top = True
            else:
                self.window.resize(1400, 900)
                self.window.on_top = False
        return self.small


_heartbeat_on = False
_instance_guard: SingleInstance | None = None  # held for process lifetime


def start_heartbeat() -> None:
    """Write .jarvis-heartbeat from PROCESS START, not window-open.

    The watchdog in jarvis_setup.py used to kill/restart Jarvis when
    the file was >45s stale — but the heartbeat only started inside
    run_native_window, after imports, server, bridge and connector
    warm-up, so a slow start (or a busy drag) looked like a hang and
    the window closed and reopened by itself.
    """
    global _heartbeat_on
    if _heartbeat_on:
        return
    _heartbeat_on = True

    def _beat() -> None:
        import time as _t
        f = Path(__file__).resolve().parent / ".jarvis-heartbeat"
        while True:
            try:
                f.write_text(str(_t.time()))
            except OSError:
                pass
            _t.sleep(5)

    threading.Thread(target=_beat, daemon=True).start()


def run_native_window(server, url: str) -> int:
    """Native PC app window (WebView2 on Windows), like before.

    The local server still runs behind it for the UI APIs, WhatsApp QR,
    OAuth callback and the Muse bridge - but Zen sees a real desktop
    app window, no browser tab, no address bar.
    """
    try:
        import webview
    except ImportError:
        print("Native window needs pywebview. Installing it once...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "--user",
                        "pywebview"], timeout=600)
        try:
            import webview
        except ImportError:
            print("Could not install pywebview. Run: pip install pywebview")
            print("Or old browser mode: python desktop_jarvis.py --browser")
            server.shutdown()
            return 1
    threading.Thread(target=server.serve_forever, daemon=True).start()
    start_heartbeat()  # already running since main(); idempotent
    api = _WindowApi()
    api.window = webview.create_window(
        "J.A.R.V.I.S - MARK XXXIX", url, js_api=api,
        width=1400, height=900, min_size=(1024, 640), resizable=True,
        background_color="#020812")
    try:
        webview.start()
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
