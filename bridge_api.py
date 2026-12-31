"""Secure Muse <-> JARVIS PC bridge (server side, Railway).

Muse sends a task -> stored pending -> JARVIS on Zen's PC polls, claims,
executes, reports progress/result/screenshot -> Muse reads it back.

Auth fails CLOSED: no token configured = bridge off (503), wrong token = 401.
Tokens (Railway env, never in code/chat/GitHub):
  JARVIS_BRIDGE_TOKEN  Muse side (create/read tasks)
  JARVIS_WORKER_TOKEN  PC side (poll/claim/complete); falls back to bridge token
"""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
import re
from pathlib import Path
from typing import Any

KINDS = ("agent", "screen_agent", "face_swap", "install_face_swap",
         "self_upgrade", "instant", "screenshot")
MAX_SCREENSHOT_BYTES = 3_000_000
_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")


def _token(env_name: str) -> str:
    return os.getenv(env_name, "").strip()


def auth_ok(header: str, role: str) -> tuple[bool, int]:
    """(ok, http_status). Fail closed when the role token is not set."""
    expected = _token("JARVIS_BRIDGE_TOKEN" if role == "muse" else "JARVIS_WORKER_TOKEN")
    if role == "worker" and not expected:
        expected = _token("JARVIS_BRIDGE_TOKEN")
    if not expected:
        return False, 503
    given = header[7:] if header.lower().startswith("bearer ") else ""
    return hmac.compare_digest(given, expected), 401


def pack_context(kind: str, payload: dict[str, Any], confirmed: bool) -> str:
    return json.dumps({"bridge": True, "kind": kind, "payload": payload,
                       "confirmed_by_zen": bool(confirmed)})[:4000]


def unpack_context(task: dict[str, Any]) -> dict[str, Any]:
    try:
        data = json.loads(task.get("context") or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) and data.get("bridge") else {}


def public_task(task: dict[str, Any]) -> dict[str, Any]:
    ctx = unpack_context(task)
    return {**task, "kind": ctx.get("kind", "agent"),
            "payload": ctx.get("payload", {}),
            "confirmed_by_zen": bool(ctx.get("confirmed_by_zen"))}


def save_screenshot(media_dir: Path, task_id: str, b64: str) -> str:
    """Save a base64 PNG/JPEG screenshot; returns /media/... path or ''."""
    if not b64:
        return ""
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        return ""
    if not raw or len(raw) > MAX_SCREENSHOT_BYTES:
        return ""
    ext = ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if raw[:2] == b"\xff\xd8" else ""
    if not ext:
        return ""
    media_dir.mkdir(parents=True, exist_ok=True)
    name = f"bridge-{_SAFE_ID.sub('', task_id)[:40]}{ext}"
    (media_dir / name).write_bytes(raw)
    return f"/media/{name}"


def make_router(brain: Any, media_dir: Path) -> Any:
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    router = APIRouter(prefix="/api/bridge", tags=["bridge"])

    class BridgeTask(BaseModel):
        prompt: str
        kind: str = "agent"
        payload: dict[str, Any] = {}
        confirmed_by_zen: bool = False

    class BridgeComplete(BaseModel):
        status: str = "done"          # done | failed | waiting_confirm
        result: str = ""
        error: str = ""
        screenshot_b64: str = ""
        worker_id: str = "pc-jarvis"

    class BridgeProgress(BaseModel):
        stage: str = "In process"
        progress: int = 50
        worker_id: str = "pc-jarvis"

    def guard(request: Request, role: str) -> Any:
        ok, code = auth_ok(request.headers.get("authorization", ""), role)
        if ok:
            return None
        msg = ("Bridge off: set JARVIS_BRIDGE_TOKEN on the server."
               if code == 503 else "Unauthorized")
        return JSONResponse({"error": msg}, status_code=code)

    @router.get("/health")
    async def health(request: Request) -> Any:
        if (err := guard(request, "muse")) is not None:
            return err
        pending = [t for t in brain.tasks()
                   if t["status"] == "pending" and unpack_context(t)]
        return {"ok": True, "bridge": "on", "pending": len(pending)}

    @router.post("/tasks")
    async def create(request: Request, body: BridgeTask) -> Any:
        if (err := guard(request, "muse")) is not None:
            return err
        if body.kind not in KINDS:
            return JSONResponse({"error": f"kind must be one of {KINDS}"}, status_code=400)
        if not body.prompt.strip():
            return JSONResponse({"error": "No prompt"}, status_code=400)
        task = brain.create_task(
            title=body.prompt.strip()[:120], description=body.prompt.strip(),
            agent_id="supervisor", source="muse-bridge",
            context=pack_context(body.kind, body.payload, body.confirmed_by_zen))
        return {"task": public_task(task)}

    @router.get("/tasks/{task_id}")
    async def show(request: Request, task_id: str) -> Any:
        if (err := guard(request, "muse")) is not None:
            return err
        task = brain.get_task(task_id)
        if not task or not unpack_context(task):
            return JSONResponse({"error": "Task not found"}, status_code=404)
        return {"task": public_task(task)}

    @router.get("/worker/tasks")
    async def worker_tasks(request: Request, limit: int = 3) -> Any:
        if (err := guard(request, "worker")) is not None:
            return err
        tasks = [public_task(t) for t in brain.tasks()
                 if t["status"] == "pending" and unpack_context(t)]
        return {"tasks": tasks[:max(1, min(limit, 10))]}

    @router.post("/worker/tasks/{task_id}/claim")
    async def claim(request: Request, task_id: str) -> Any:
        if (err := guard(request, "worker")) is not None:
            return err
        task = brain.claim_task(task_id, worker="pc-jarvis-bridge")
        if not task:
            return JSONResponse({"error": "Already claimed or not pending"}, status_code=409)
        return {"task": public_task(task)}

    @router.post("/worker/tasks/{task_id}/progress")
    async def progress(request: Request, task_id: str, body: BridgeProgress) -> Any:
        if (err := guard(request, "worker")) is not None:
            return err
        pct = max(0, min(100, body.progress))
        task = brain.update_task(task_id, "running", f"{body.stage} ({pct}%)")
        return {"task": public_task(task)} if task else JSONResponse(
            {"error": "Task not found"}, status_code=404)

    @router.post("/worker/tasks/{task_id}/complete")
    async def complete(request: Request, task_id: str, body: BridgeComplete) -> Any:
        if (err := guard(request, "worker")) is not None:
            return err
        status = body.status if body.status in ("done", "failed", "waiting_confirm") else "failed"
        shot = save_screenshot(media_dir, task_id, body.screenshot_b64)
        task = brain.finish_task(task_id, status, result=body.result[:8000],
                                 media=[shot] if shot else [], error=body.error[:2000])
        if not task:
            return JSONResponse({"error": "Task not found"}, status_code=404)
        return {"task": public_task(task)}

    return router
