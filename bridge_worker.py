"""JARVIS PC side of the Muse bridge: poll Railway, execute, report back.

Runs inside desktop_jarvis (background thread) or standalone:
    python bridge_worker.py            # poll forever
    python bridge_worker.py --once     # one poll (test)

No token typed by hand: when unpaired, JARVIS shows a QR code + XXXX-XXXX
code; Zen approves on the server /pair page with the admin token and this
worker receives its own JARVIS_WORKER_TOKEN once, writes it to .env, and
starts polling. Muse's JARVIS_BRIDGE_TOKEN is never used on the PC.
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
    # Worker token only. JARVIS_BRIDGE_TOKEN is Muse's and must never be
    # used (or needed) on this PC.
    return os.getenv("JARVIS_WORKER_TOKEN", "").strip()


def server_url() -> str:
    return os.getenv("JARVIS_SERVER_URL", DEFAULT_SERVER).rstrip("/")


class BridgeClient:
    def __init__(self, base: str, token: str = "") -> None:
        self.base, self.token = base.rstrip("/"), token
        self.last_status = 0

    def request(self, method: str, path: str,
                body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data,
                                     headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                self.last_status = resp.status
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            self.last_status = exc.code
            try:
                payload = json.loads(exc.read().decode(errors="replace"))
                if isinstance(payload, dict):
                    return payload
            except Exception:
                pass
            return {"error": f"HTTP {exc.code}"}
        except Exception as exc:  # offline / server down: retry next poll
            self.last_status = 0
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


# ---- Device-code pairing (unpaired PC shows QR/code, Zen approves) ----
_pairing_state: dict[str, Any] = {"status": "paired" if bridge_token() else "unpaired"}
_pairing_lock = threading.Lock()


def pairing_state() -> dict[str, Any]:
    """What the desktop UI shows: QR + code while unpaired, else paired."""
    with _pairing_lock:
        state = dict(_pairing_state)
    if bridge_token() and state.get("status") not in ("pairing", "waiting"):
        state["status"] = "paired"
    return state


def _set_pairing_state(**values: Any) -> None:
    with _pairing_lock:
        _pairing_state.clear()
        _pairing_state.update(values)


def qr_data_uri(text: str) -> str:
    """QR as an SVG data URI via segno (already a dependency); '' if absent.

    Encodes only the /pair URL with the short user code -- never any token.
    """
    try:
        import io
        import segno
        buffer = io.BytesIO()
        segno.make(text, error="m").save(buffer, kind="svg", scale=6, border=2)
        return "data:image/svg+xml;base64," + base64.b64encode(buffer.getvalue()).decode()
    except Exception:
        return ""


def write_env_values(env_path: Path, values: dict[str, str]) -> Path:
    """Set KEY=VALUE lines in .env, preserving everything else. Atomic-ish."""
    env_path = Path(env_path)
    lines = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    remaining = dict(values)
    out: list[str] = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key in remaining:
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    for key, value in remaining.items():
        out.append(f"{key}={value}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = env_path.with_suffix(env_path.suffix + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    tmp.replace(env_path)
    return env_path


def default_env_path() -> Path:
    explicit = os.getenv("JARVIS_ENV_FILE", "").strip()
    if explicit:
        return Path(os.path.expandvars(os.path.expanduser(explicit)))
    return Path(__file__).resolve().parent / ".env"


def pair_once(base: str, env_path: Path, poll_seconds: int = 5,
              max_rounds: int = 0) -> str:
    """Run pairing until approved; write .env; return the worker token.

    max_rounds=0 keeps refreshing the 10-minute code forever (desktop use).
    Returns '' only when max_rounds is exhausted (tests / standalone).
    """
    client = BridgeClient(base)
    rounds = 0
    while max_rounds == 0 or rounds < max_rounds:
        rounds += 1
        started = client.request("POST", "/api/bridge/pair/start",
                                 {"label": os.getenv("JARVIS_WORKER_ID", "pc-jarvis")})
        if not started.get("device_code"):
            _set_pairing_state(status="error", server_url=base,
                               error=str(started.get("error", "pairing start failed"))[:200])
            time.sleep(15)
            continue
        url = str(started.get("verification_url") or f"{base}/pair")
        _set_pairing_state(
            status="waiting", server_url=base,
            user_code=str(started.get("user_code", "")),
            verification_url=url, qr=qr_data_uri(url),
            expires_at=time.time() + int(started.get("expires_in", 600)))
        print(f"Muse bridge pairing: scan the QR in JARVIS or open {url} "
              f"and approve code {started.get('user_code')}", flush=True)
        deadline = time.time() + int(started.get("expires_in", 600))
        while time.time() < deadline:
            time.sleep(poll_seconds)
            result = client.request("POST", "/api/bridge/pair/poll",
                                    {"device_code": started["device_code"]})
            if result.get("status") == "approved" and result.get("worker_token"):
                token = str(result["worker_token"])
                server = str(result.get("server_url") or base).rstrip("/")
                write_env_values(env_path, {"JARVIS_WORKER_TOKEN": token,
                                            "JARVIS_SERVER_URL": server})
                os.environ["JARVIS_WORKER_TOKEN"] = token
                os.environ["JARVIS_SERVER_URL"] = server
                _set_pairing_state(status="paired", server_url=server)
                print("Muse bridge paired: token saved to .env, polling started.",
                      flush=True)
                return token
            if client.last_status == 410:
                break  # expired/delivered: fresh code
    return ""


def start_bridge_thread(execute: Executor, work_dir: Path, interval: int = 10,
                        env_path: Path | None = None,
                        on_paired: Callable[[str, str], None] | None = None) -> bool:
    """Poll bridge tasks; pair first when unpaired (or token rejected).

    Always starts a thread: unpaired is no longer "bridge off", it shows
    the QR/code pairing state for the desktop UI.
    """
    env_file = Path(env_path) if env_path else default_env_path()

    def loop() -> None:
        token = bridge_token()
        while True:
            if not token:
                token = pair_once(server_url(), env_file)
                if token and on_paired:
                    try:
                        on_paired(token, server_url())
                    except Exception:
                        pass
                if not token:
                    time.sleep(interval)
                    continue
            client = BridgeClient(server_url(), token)
            while True:
                try:
                    poll_once(client, execute, work_dir)
                except Exception:
                    pass
                if client.last_status in (401, 403):
                    # Token revoked/wrong (e.g. old manual token): re-pair.
                    print("Muse bridge token rejected; showing pairing QR again.",
                          flush=True)
                    token = ""
                    _set_pairing_state(status="unpaired", server_url=server_url())
                    break
                time.sleep(interval)

    threading.Thread(target=loop, daemon=True, name="muse-bridge").start()
    return True

if __name__ == "__main__":
    import sys
    from jarvis_env import load_env
    load_env()
    if not bridge_token():
        pair_once(server_url(), default_env_path())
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
