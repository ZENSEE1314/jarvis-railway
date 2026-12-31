"""JARVIS PC side of the Muse bridge: poll Railway, execute, report back.

Runs inside desktop_jarvis (background thread) or standalone:
    python bridge_worker.py            # poll forever
    python bridge_worker.py --once     # one poll (test)

Token: JARVIS_WORKER_TOKEN (or JARVIS_BRIDGE_TOKEN) in the PC .env — the
same value set on Railway. No token = bridge off, nothing polls.
Sensitive tasks (send/pay/delete/install/...) stop as waiting_confirm
unless Muse marked confirmed_by_zen (Zen said yes in chat first).
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_SERVER = "https://jarvis-railway-production-42ff.up.railway.app"
Executor = Callable[[dict[str, Any]], tuple[bool, str, str]]


def bridge_token() -> str:
    return (os.getenv("JARVIS_WORKER_TOKEN", "").strip()
            or os.getenv("JARVIS_BRIDGE_TOKEN", "").strip())


def server_url() -> str:
    return os.getenv("JARVIS_SERVER_URL", DEFAULT_SERVER).rstrip("/")


class BridgeClient:
    def __init__(self, base: str, token: str) -> None:
        self.base, self.token = base.rstrip("/"), token

    def request(self, method: str, path: str,
                body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.token}"}
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return {"error": f"HTTP {exc.code}"}
        except Exception as exc:  # offline / server down: retry next poll
            return {"error": str(exc)}

    def pending(self) -> list[dict[str, Any]]:
        return self.request("GET", "/api/bridge/worker/tasks?limit=3").get("tasks", [])

    def claim(self, task_id: str) -> bool:
        return "task" in self.request("POST", f"/api/bridge/worker/tasks/{task_id}/claim", {})

    def progress(self, task_id: str, stage: str, pct: int) -> None:
        self.request("POST", f"/api/bridge/worker/tasks/{task_id}/progress",
                     {"stage": stage, "progress": pct})

    def complete(self, task_id: str, status: str, result: str = "",
                 error: str = "", screenshot_b64: str = "") -> None:
        self.request("POST", f"/api/bridge/worker/tasks/{task_id}/complete",
                     {"status": status, "result": result[:8000], "error": error[:2000],
                      "screenshot_b64": screenshot_b64})


def needs_confirm(task: dict[str, Any]) -> bool:
    if task.get("confirmed_by_zen"):
        return False
    try:
        from action_guard import needs_approval
        return bool(needs_approval(str(task.get("description", ""))))
    except Exception:
        return False


def screenshot_b64(work_dir: Path) -> str:
    try:
        import desktop_control
        path = Path(desktop_control.screenshot(work_dir))
        raw = path.read_bytes()
        return base64.b64encode(raw).decode() if len(raw) <= 3_000_000 else ""
    except Exception:
        return ""


def poll_once(client: BridgeClient, execute: Executor, work_dir: Path) -> int:
    """Claim and run pending bridge tasks. Returns how many finished."""
    done = 0
    for task in client.pending():
        task_id = str(task.get("id", ""))
        if not task_id or not client.claim(task_id):
            continue
        if needs_confirm(task):
            client.complete(task_id, "waiting_confirm",
                            result="Sensitive task held. Zen: confirm in Muse, "
                                   "then Muse re-sends with confirmation.")
            done += 1
            continue
        client.progress(task_id, f"In process ({task.get('kind', 'agent')})", 10)
        try:
            ok, result, error = execute(task)
        except Exception as exc:
            ok, result, error = False, "", str(exc)
        client.complete(task_id, "done" if ok else "failed",
                        result=result, error=error,
                        screenshot_b64=screenshot_b64(work_dir))
        done += 1
    return done


def start_bridge_thread(execute: Executor, work_dir: Path, interval: int = 10) -> bool:
    """Start polling in a daemon thread. False when no token (bridge off)."""
    token = bridge_token()
    if not token:
        return False
    client = BridgeClient(server_url(), token)

    def loop() -> None:
        while True:
            try:
                poll_once(client, execute, work_dir)
            except Exception:
                pass
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True, name="muse-bridge").start()
    return True


if __name__ == "__main__":
    import sys
    from jarvis_env import load_env
    load_env()
    if not bridge_token():
        print("Bridge off: set JARVIS_WORKER_TOKEN in .env (same value as Railway).")
        raise SystemExit(1)
    work = Path(os.getenv("JARVIS_WORK_DIR", str(Path.home() / "Documents" / "Jarvis Work")))
    work.mkdir(parents=True, exist_ok=True)

    def _execute(task: dict[str, Any]) -> tuple[bool, str, str]:
        # Standalone mode: hand to the local file queue; desktop worker runs it.
        import task_queue
        kind = str(task.get("kind", "agent"))
        if kind not in task_queue.KINDS:
            kind = "agent"
        queued = task_queue.enqueue(work, str(task.get("description", "")),
                                    kind=kind, source="muse-bridge",
                                    payload=task.get("payload") or {})
        finished = task_queue.wait_task(work, queued["id"], timeout=1800)
        if finished and finished.get("status") == "done":
            return True, str(finished.get("result", "")), ""
        return False, "", str((finished or {}).get("error", "timed out / desktop JARVIS not running"))

    client = BridgeClient(server_url(), bridge_token())
    if "--once" in sys.argv:
        print(f"Processed {poll_once(client, _execute, work)} bridge task(s).")
    else:
        print(f"Muse bridge polling {server_url()} — Ctrl+C to stop.")
        while True:
            poll_once(client, _execute, work)
            time.sleep(10)
