"""Autonomous screen agent: screenshot -> plan -> act -> verify, repeat.

Freefall/OpenUltron upstream were NOT installed (installers, unsigned
binaries, cloud keys). This is Jarvis's own free/local equivalent:
vision model = FreeLLM gateway / Gemini free / local Ollama vision
(JARVIS_VISION_MODEL, default llava). Every step screenshots again so
the model sees the result of its last action before deciding next.
Sensitive actions (send/pay/delete/login...) stop for Zen confirm.
Esc / JARVIS_DESKTOP_CONTROL=0 kills control (desktop_control gate).
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import desktop_control
from action_guard import needs_approval

Planner = Callable[[str, Path, list[dict]], dict]
Actor = Callable[[dict], str]
Shooter = Callable[[], Path | None]

SYSTEM = """You control Zen's Windows PC to finish the task on screen.
Look at the screenshot. Reply ONE JSON object only, no prose:
{"action":"click","x":500,"y":400,"reason":"..."}
Actions: click(x,y,double?), move(x,y), type(text), key(keys e.g. enter/ctrl+s),
scroll(amount), open(target app/folder/url), wait(seconds), done(result), fail(reason).
One action per reply. After it, you get a fresh screenshot to verify.
Coordinates are screen pixels. Never type passwords. If the task needs
sending/paying/deleting/logging in, reply fail with that reason so Zen confirms."""


def _vision_providers() -> list[tuple[str, str, str]]:
    """(url, key, model) free routes, best first."""
    out: list[tuple[str, str, str]] = []
    model = os.getenv("JARVIS_VISION_MODEL", "").strip()
    if os.getenv("FREELLM_API_KEY"):
        out.append((os.getenv("FREELLM_URL", "http://localhost:3001/v1").rstrip("/"),
                    os.environ["FREELLM_API_KEY"], model or "auto"))
    if os.getenv("GEMINI_API_KEY"):
        out.append(("https://generativelanguage.googleapis.com/v1beta/openai",
                    os.environ["GEMINI_API_KEY"], model or "gemini-2.5-flash"))
    ollama = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    out.append(((ollama if ollama.endswith("/v1") else ollama + "/v1"),
                "ollama", model or "llava"))
    return out


def plan_with_vision(task: str, shot: Path, history: list[dict]) -> dict:
    img = base64.b64encode(shot.read_bytes()).decode()
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]
    for step in history[-6:]:
        messages.append({"role": "user", "content": f"Did: {json.dumps(step)}"})
    messages.append({"role": "user", "content": [
        {"type": "text", "text": f"Task: {task}\nScreen {desktop_control.screen_size()}. Next ONE action JSON."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}}]})
    errors = []
    for url, key, model in _vision_providers():
        try:
            req = urllib.request.Request(
                url + "/chat/completions",
                data=json.dumps({"model": model, "messages": messages,
                                 "temperature": 0}).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            text = data["choices"][0]["message"]["content"]
            match = re.search(r"\{.*\}", text, re.S)
            if match:
                return json.loads(match.group(0))
            errors.append(f"{model}: no JSON action")
        except Exception as exc:
            errors.append(f"{model}: {exc}")
    return {"action": "fail", "reason": "No free vision model reachable ("
            + "; ".join(errors)[:300] + "). Install local vision: ollama pull llava, "
            "or set GEMINI_API_KEY / FREELLM_API_KEY in .env."}


def act(action: dict, work_dir: Path) -> str:
    kind = str(action.get("action", "")).lower()
    if kind == "click":
        return desktop_control.mouse_click(int(action.get("x", 0)), int(action.get("y", 0)),
                                           "left", bool(action.get("double")))
    if kind == "move":
        return desktop_control.mouse_move(int(action.get("x", 0)), int(action.get("y", 0)))
    if kind == "type":
        return desktop_control.type_text(str(action.get("text", "")))
    if kind == "key":
        return desktop_control.press_key(str(action.get("keys", "enter")))
    if kind == "scroll":
        return desktop_control.mouse_scroll(int(action.get("amount", -5)))
    if kind == "open":
        from mark_tools import open_target
        return open_target(str(action.get("target", "")))
    if kind == "wait":
        time.sleep(max(0, min(int(action.get("seconds", 2)), 15)))
        return "Waited."
    return f"Unknown action {kind!r}."


def take_shot(work_dir: Path, step: int) -> Path | None:
    result = desktop_control.screenshot(work_dir, f"screen-agent-{step}.png")
    path = Path(work_dir) / "screenshots" / f"screen-agent-{step}.png"
    return path if path.is_file() else None


def run_screen_agent(task: str, work_dir: Path,
                     planner: Planner | None = None,
                     actor: Actor | None = None,
                     shooter: Shooter | None = None,
                     progress: Callable[[int, str], None] | None = None) -> tuple[bool, str]:
    max_steps = max(1, min(int(os.getenv("JARVIS_SCREEN_MAX_STEPS", "15")), 40))
    history: list[dict] = []
    step = 0
    for step in range(1, max_steps + 1):
        shot = shooter() if shooter else take_shot(work_dir, step)
        if shot is None:
            return False, "Screenshot failed - desktop control off or not Windows."
        action = (planner or plan_with_vision)(task, shot, history)
        kind = str(action.get("action", "")).lower()
        reason = str(action.get("reason") or action.get("result") or "")
        if progress:
            progress(int(step / max_steps * 90), f"Step {step}: {kind} {reason[:60]}")
        if kind == "done":
            return True, f"Done in {step - 1} action(s): {reason or task}"
        if kind == "fail":
            return False, reason or "Screen agent stopped."
        if needs_approval(f"{kind} {action.get('text', '')} {reason}"):
            return False, (f"Stopped before sensitive step ({kind}: {reason}). "
                           "Zen confirm, then say 'screen agent: " + task + "' again.")
        result = actor(action) if actor else act(action, work_dir)
        history.append({**action, "result": result})
        time.sleep(0.6)  # let UI settle before verify screenshot
    return False, f"Stopped after {max_steps} steps without finishing. Last: {history[-1] if history else 'none'}"
