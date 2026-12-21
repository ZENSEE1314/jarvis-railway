"""Agent loop: the model calls tools, sees results, and keeps going.

Works with the free OpenAI-compatible gateway already configured
(FREELLM_URL / FREELLM_API_KEY). Two tool-call styles are supported because
free models vary:

1. Native tool_calls in the chat-completions response.
2. JSON in plain text: {"tool": "read_file", "args": {"path": "..."}}
   or {"final": "answer"} — parsed when native calls are absent.

The loop verifies before finishing: after a write/edit/shell action the
model is told to check the result with a read/list/run before answering.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Callable

import model_rotation
from pc_tools import make_tools

MAX_TURNS = int(os.getenv("JARVIS_AGENT_MAX_TURNS", "12"))
TIMEOUT_SECONDS = 90

SYSTEM = """You are JARVIS, Zen's personal assistant running on his PC.
You do the work, not just describe it. Use tools to read, edit, search, run,
and check. After any write/edit/shell action, verify the result (read the
file back, list the folder, or run the test) before saying it is done.
Ask only before deleting, sending messages for Zen, or spending money.
Never invent facts, prices, or file contents: read or fetch them.
Reply in the language Zen used. Keep the final answer short and concrete.
If you cannot use native tool calls, reply with ONE JSON object only:
{"tool": "<name>", "args": {...}} to act, or {"final": "<answer>"} to finish."""


def _gateway() -> tuple[str, str, str]:
    url = os.getenv("FREELLM_URL", "http://localhost:3001/v1").rstrip("/")
    key = os.getenv("FREELLM_API_KEY", "")
    model = os.getenv("FREELLM_MODEL", "auto")
    return url, key, model


def _call_model(messages: list[dict], tools: dict) -> dict | None:
    """One chat-completions call. Returns the assistant message dict or None."""
    url, key, model = _gateway()
    if not key:
        return None
    fallbacks = model_rotation.parse_models(os.getenv("FREELLM_FALLBACK_MODELS", ""), [])
    candidates = model_rotation.order([model] + [m for m in fallbacks if m != model])
    tool_specs = [
        {"type": "function", "function": {"name": name, "description": spec["description"],
                                          "parameters": spec["parameters"]}}
        for name, spec in tools.items()
    ]
    for name in candidates:
        body = {"model": name, "messages": messages, "tools": tool_specs, "max_tokens": 2048}
        req = urllib.request.Request(
            f"{url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                data = json.loads(resp.read().decode())
        except Exception as exc:
            if model_rotation.is_rate_limited(str(exc)):
                model_rotation.mark_limited(name)
                continue
            # Some free models reject the tools field; retry once without it
            # and rely on the JSON-in-text protocol.
            try:
                body.pop("tools")
                req = urllib.request.Request(
                    f"{url}/chat/completions", data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                )
                with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                    data = json.loads(resp.read().decode())
            except Exception:
                continue
        choices = data.get("choices") or []
        if choices:
            return choices[0].get("message") or {}
    return None


def _parse_json_action(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) and ("tool" in obj or "final" in obj) else None


def run_agent(
    user_text: str,
    work_dir: Path,
    history: list[dict] | None = None,
    approve: Callable[[str], bool] | None = None,
    call_model: Callable[[list[dict], dict], dict | None] | None = None,
) -> dict[str, Any]:
    """Run the loop. Returns {reply, steps:[{tool,args,result}], ok}."""
    tools = make_tools(work_dir, approve=approve)
    call = call_model or _call_model
    messages: list[dict] = [{"role": "system", "content": SYSTEM}]
    messages += history or []
    messages.append({"role": "user", "content": user_text})
    steps: list[dict] = []

    for _ in range(MAX_TURNS):
        message = call(messages, tools)
        if message is None:
            return {"reply": "", "steps": steps, "ok": False,
                    "error": "No model answered (check FREELLM_URL / FREELLM_API_KEY)."}
        calls = message.get("tool_calls") or []
        content = message.get("content") or ""

        if not calls:
            action = _parse_json_action(content)
            if action and "final" in action:
                return {"reply": str(action["final"]), "steps": steps, "ok": True}
            if action and action.get("tool") in tools:
                calls = [{"id": "json", "function": {"name": action["tool"],
                          "arguments": json.dumps(action.get("args") or {})}}]
            else:
                return {"reply": content.strip(), "steps": steps, "ok": bool(content.strip())}

        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for call_item in calls:
            fn = call_item.get("function") or {}
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            spec = tools.get(name)
            result = spec["run"](args) if spec else f"Unknown tool: {name}"
            steps.append({"tool": name, "args": args, "result": result[:500]})
            messages.append({"role": "tool", "tool_call_id": call_item.get("id", name),
                             "name": name, "content": result})

    return {"reply": "I hit my step limit before finishing. Steps so far are in the log.",
            "steps": steps, "ok": False}
