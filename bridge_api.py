"""Secure Muse <-> JARVIS PC bridge (server side, Railway).

Muse sends a task -> stored pending -> JARVIS on Zen's PC polls, claims,
executes, reports progress/result/screenshot -> Muse reads it back.

Auth fails CLOSED: no token configured = bridge off (503), wrong token = 401.
Tokens (Railway env, never in code/chat/GitHub):
  JARVIS_BRIDGE_TOKEN  Muse side only (create/read tasks). NEVER sent to
                       the PC, never in a QR code, never accepted as worker.
  JARVIS_WORKER_TOKEN  Optional manual PC token. Normally the PC pairs via
                       device code (bridge_pairing.py) and gets its own
                       token, stored server-side as a hash in JARVIS_DATA_DIR.
  JARVIS_ADMIN_TOKEN   Approves pairing on the /pair page.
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


def _bearer(header: str) -> str:
    return header[7:].strip() if header.lower().startswith("bearer ") else ""


def auth_ok(header: str, role: str,
            data_dir: Path | None = None) -> tuple[bool, int]:
    """(ok, http_status). Fail closed when nothing is configured.

    Worker auth accepts the manual JARVIS_WORKER_TOKEN or a pairing-minted
    token (hash in JARVIS_DATA_DIR). It NEVER accepts JARVIS_BRIDGE_TOKEN:
    Muse's token must not work from the PC.
    """
    given = _bearer(header)
    if role == "muse":
        expected = _token("JARVIS_BRIDGE_TOKEN")
        if not expected:
            return False, 503
        return bool(given) and hmac.compare_digest(given, expected), 401
    manual = _token("JARVIS_WORKER_TOKEN")
    if manual and given and hmac.compare_digest(given, manual):
        return True, 401
    if data_dir is not None:
        from bridge_pairing import PairingStore
        store = PairingStore(Path(data_dir))
        if store.worker_token_ok(given):
            return True, 401
        if manual or store.has_workers():
            return False, 401
        return False, 503
    return (False, 401) if manual else (False, 503)


def worker_auth_ok(header: str, data_dir: Path) -> bool:
    """Legacy /api/worker/* + powerful PC endpoints: same worker auth."""
    return auth_ok(header, "worker", Path(data_dir))[0]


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


def make_router(brain: Any, media_dir: Path,
                data_dir: Path | None = None) -> Any:
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    from bridge_pairing import PairingStore, RateLimiter

    pair_dir = Path(data_dir) if data_dir is not None else Path(
        os.getenv("JARVIS_DATA_DIR", str(Path(media_dir).parent)))
    store = PairingStore(pair_dir)
    start_limiter = RateLimiter(limit=5)     # 5 starts / 10 min / IP
    approve_limiter = RateLimiter(limit=10)  # 10 approvals / 10 min / IP
    poll_limiter = RateLimiter(limit=120, window=60.0)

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
        ok, code = auth_ok(request.headers.get("authorization", ""), role, pair_dir)
        if ok:
            return None
        msg = ("Bridge off: set JARVIS_BRIDGE_TOKEN on the server."
               if code == 503 and role == "muse" else
               "PC not paired yet: open JARVIS on the PC and scan its QR code."
               if code == 503 else "Unauthorized")
        return JSONResponse({"error": msg}, status_code=code)

    def client_ip(request: Request) -> str:
        # Railway sits behind a proxy; first X-Forwarded-For hop is the client.
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        return forwarded or (request.client.host if request.client else "?")

    class PairStart(BaseModel):
        label: str = "pc-jarvis"

    class PairPoll(BaseModel):
        device_code: str

    class PairApprove(BaseModel):
        user_code: str

    @router.post("/pair/start")
    async def pair_start(request: Request, body: PairStart) -> Any:
        if not start_limiter.allow(client_ip(request)):
            return JSONResponse({"error": "Too many pairing attempts. Wait 10 minutes."},
                                status_code=429)
        started = store.start(body.label)
        if started is None:
            return JSONResponse({"error": "Too many pending pairings. Try again soon."},
                                status_code=429)
        base = str(request.base_url).rstrip("/")
        return {**started,
                "verification_url": f"{base}/pair?code={started['user_code']}",
                "poll_interval": 5}

    @router.post("/pair/poll")
    async def pair_poll(request: Request, body: PairPoll) -> Any:
        if not poll_limiter.allow(client_ip(request)):
            return JSONResponse({"error": "Polling too fast."}, status_code=429)
        result = store.poll(body.device_code)
        if result["status"] == "approved":
            # The one and only delivery of the plaintext worker token.
            return {**result, "server_url": str(request.base_url).rstrip("/")}
        if result["status"] == "pending":
            return result
        return JSONResponse({"status": result["status"],
                             "error": "Pairing expired or already delivered. Pair again."},
                            status_code=410)

    @router.post("/pair/approve")
    async def pair_approve(request: Request, body: PairApprove) -> Any:
        if not approve_limiter.allow(client_ip(request)):
            return JSONResponse({"error": "Too many attempts. Wait 10 minutes."},
                                status_code=429)
        admin = _token("JARVIS_ADMIN_TOKEN")
        if not admin:
            return JSONResponse(
                {"error": "Set JARVIS_ADMIN_TOKEN on the server to approve pairing."},
                status_code=503)
        given = _bearer(request.headers.get("authorization", ""))
        if not given or not hmac.compare_digest(given, admin):
            return JSONResponse({"error": "Wrong admin token."}, status_code=401)
        if not store.approve(body.user_code):
            return JSONResponse(
                {"error": "Code not found, expired, or already approved. "
                          "Check the code on the PC screen."},
                status_code=404)
        return {"ok": True, "detail": "PC paired. JARVIS on the PC starts "
                                      "polling within a few seconds."}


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
        existing = brain.get_task(task_id)
        if not existing or not unpack_context(existing):
            return JSONResponse({"error": "Task not found"}, status_code=404)
        task = brain.claim_task(task_id, worker="pc-jarvis-bridge")
        if not task:
            return JSONResponse({"error": "Already claimed or not pending"}, status_code=409)
        return {"task": public_task(task)}

    @router.post("/worker/tasks/{task_id}/progress")
    async def progress(request: Request, task_id: str, body: BridgeProgress) -> Any:
        if (err := guard(request, "worker")) is not None:
            return err
        existing = brain.get_task(task_id)
        if not existing or not unpack_context(existing):
            return JSONResponse({"error": "Task not found"}, status_code=404)
        pct = max(0, min(100, body.progress))
        task = brain.update_task(task_id, "running", f"{body.stage} ({pct}%)")
        return {"task": public_task(task)} if task else JSONResponse(
            {"error": "Task not found"}, status_code=404)

    @router.post("/worker/tasks/{task_id}/complete")
    async def complete(request: Request, task_id: str, body: BridgeComplete) -> Any:
        if (err := guard(request, "worker")) is not None:
            return err
        existing = brain.get_task(task_id)
        if not existing or not unpack_context(existing):
            return JSONResponse({"error": "Task not found"}, status_code=404)
        status = body.status if body.status in ("done", "failed", "waiting_confirm") else "failed"
        shot = save_screenshot(media_dir, task_id, body.screenshot_b64)
        task = brain.finish_task(task_id, status, result=body.result[:8000],
                                 media=[shot] if shot else [], error=body.error[:2000])
        if not task:
            return JSONResponse({"error": "Task not found"}, status_code=404)
        return {"task": public_task(task)}

    return router


def make_pair_page_router() -> Any:
    """GET /pair approval page (top-level, outside /api/bridge)."""
    from fastapi import APIRouter
    from fastapi.responses import HTMLResponse
    router = APIRouter(tags=["bridge-pair-page"])

    @router.get("/pair", response_class=HTMLResponse)
    async def pair_page() -> Any:
        return HTMLResponse(PAIR_PAGE_HTML)

    return router


PAIR_PAGE_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pair JARVIS PC</title>
<style>
 body{margin:0;min-height:100vh;display:grid;place-items:center;background:#070b16;
      color:#e8f2ff;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
 .card{width:min(92vw,420px);background:#0d1526;border:1px solid #1e3a5f;
       border-radius:18px;padding:28px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
 h1{font-size:22px;margin:0 0 6px} p{color:#9db8d8;line-height:1.5;margin:0 0 18px}
 label{display:block;font-size:13px;color:#9db8d8;margin:14px 0 6px}
 input{width:100%;box-sizing:border-box;padding:14px;border-radius:12px;
       border:1px solid #2a4a73;background:#081020;color:#fff;font-size:18px}
 #code{text-transform:uppercase;letter-spacing:3px;text-align:center;font-weight:700}
 button{width:100%;margin-top:20px;padding:15px;border:0;border-radius:12px;
        background:#ff9a1f;color:#161006;font-size:17px;font-weight:800;cursor:pointer}
 button:disabled{opacity:.5} #msg{margin-top:16px;min-height:24px;line-height:1.45}
 .ok{color:#5eeaa0}.err{color:#ff8a8a}
</style></head><body><main class="card">
<h1>Pair JARVIS on your PC</h1>
<p>Check the code matches the JARVIS window on your PC, then approve with
your admin token. The PC gets its own token automatically &mdash; nothing
to type or copy on the PC.</p>
<label for="code">Code on PC screen</label>
<input id="code" autocomplete="off" autocapitalize="characters" placeholder="XXXX-XXXX">
<label for="admin">Admin token (JARVIS_ADMIN_TOKEN)</label>
<input id="admin" type="password" autocomplete="current-password" placeholder="Admin token">
<button id="go">Approve pairing</button>
<div id="msg" role="status"></div>
</main><script>
const q=new URLSearchParams(location.search);
if(q.get('code'))document.getElementById('code').value=q.get('code').toUpperCase();
const msg=document.getElementById('msg'),go=document.getElementById('go');
go.onclick=async()=>{go.disabled=true;msg.className='';msg.textContent='Approving...';
 try{const r=await fetch('/api/bridge/pair/approve',{method:'POST',
   headers:{'Content-Type':'application/json',
            'Authorization':'Bearer '+document.getElementById('admin').value.trim()},
   body:JSON.stringify({user_code:document.getElementById('code').value.trim()})});
  const d=await r.json().catch(()=>({}));
  if(r.ok){msg.className='ok';msg.textContent='Paired. JARVIS on your PC is now connected to Muse.';}
  else{msg.className='err';msg.textContent=d.error||('Failed (HTTP '+r.status+')');go.disabled=false;}
 }catch(e){msg.className='err';msg.textContent='Cannot reach server: '+e.message;go.disabled=false;}};
</script></body></html>"""
