"""Proactive next-step planning: plan -> ask missing -> execute -> report.

Zen regression (2026-12-31): Jarvis used to know what to do next, then
started dead-ending ("Tell me what to do with it", queue-and-forget).
Every message/upload/follow-up must end in an executed action, a real
queued task the worker runs, or one specific missing-input question.
"""
from __future__ import annotations

import re

FOLLOWUPS = {"yes", "yeah", "ok", "okay", "do it", "proceed", "continue",
             "go ahead", "go", "start", "run it", "please do", "yes please",
             "do", "next", "and then", "then"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
ACTION_VERBS = ("make", "create", "edit", "fix", "build", "do", "run",
                "open", "send", "write", "generate", "swap", "convert",
                "download", "install", "check", "find", "search", "update",
                "upgrade", "post", "upload", "play", "move", "delete",
                "rename", "copy", "summarize", "analyse", "analyze")


def is_followup(text: str) -> bool:
    return text.lower().strip().rstrip(".!") in FOLLOWUPS


def is_action(text: str) -> bool:
    lowered = text.lower().strip()
    if lowered.endswith("?") and not any(v in lowered for v in ("can you", "could you", "please")):
        return False
    return any(re.search(rf"\b{v}\b", lowered) for v in ACTION_VERBS)


def upload_options(ext: str) -> str:
    if ext in IMAGE_EXTS:
        return ("Next I can: 1) face-swap it into a video (send the video), "
                "2) edit/enhance it, 3) use it in a poster/video. "
                "Say which, or just send the video and I start the face swap.")
    if ext in VIDEO_EXTS:
        return ("Next I can: 1) face-swap a face into it (send the face photo), "
                "2) cut/caption it, 3) check its hook/quality. "
                "Say which, or just send the face photo and I start the face swap.")
    return ("Next I can: 1) read/summarize it, 2) edit/fix it, 3) use it in "
            "the task you asked before. Say which and I do it - the file is "
            "saved and attached to your next instruction automatically.")


def queued_reply(task: dict, plan: str) -> str:
    return (f"Plan: {plan}\nQueued and starting by itself (task {task['id']}). "
            "Watch ALL TASKS on the left: Queued -> In process (timing bar) "
            "-> Complete/Failed with result. I will not forget it after reopen.")
