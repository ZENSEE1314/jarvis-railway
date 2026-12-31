"""File task queue: how Muse (Pika) and Zen hand work to JARVIS on the PC.

Layout under <work_dir>/jarvis_tasks/:
    pending/<id>.json    waiting
    running/<id>.json    claimed by the desktop worker
    done/<id>.json       finished, with result
    failed/<id>.json     finished, with error

Anyone who can write a file there can queue a task (muse_bridge.py does
exactly that); the desktop app also exposes the same queue over its local
HTTP API (POST/GET /api/tasks). Claiming is an atomic rename, so two
workers cannot run the same task.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from datetime import datetime
from pathlib import Path
from typing import Any

STATES = ("waiting", "pending", "running", "done", "failed")
ETA_SECONDS = {"agent": 180, "face_swap": 600, "install_face_swap": 900, "self_upgrade": 300, "screen_agent": 300}
KINDS = ("agent", "face_swap", "install_face_swap", "self_upgrade", "screen_agent")


def queue_root(work_dir: Path) -> Path:
    root = Path(os.path.expandvars(os.path.expanduser(
        os.getenv("JARVIS_TASK_DIR", "") or str(work_dir / "jarvis_tasks"))))
    for state in STATES:
        (root / state).mkdir(parents=True, exist_ok=True)
    return root


def _write(path: Path, task: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def enqueue(work_dir: Path, prompt: str, kind: str = "agent",
            source: str = "muse", payload: dict[str, Any] | None = None,
            status: str = "pending") -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"Unknown task kind {kind!r}; use one of {KINDS}")
    task_id = datetime.now().strftime("%Y%m%d%H%M%S") + "-" + secrets.token_hex(3)
    task = {
        "id": task_id, "kind": kind, "source": source,
        "prompt": str(prompt).strip(), "payload": payload or {},
        "status": status if status in STATES else "pending",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "progress": 0, "stage": "Waiting for files" if status == "waiting" else "Queued",
        "eta_seconds": ETA_SECONDS.get(kind, 180), "attempts": 0,
        "result": "", "error": "",
    }
    _write(queue_root(work_dir) / task["status"] / f"{task_id}.json", task)
    return task


def claim_next(work_dir: Path) -> dict[str, Any] | None:
    root = queue_root(work_dir)
    for path in sorted((root / "pending").glob("*.json")):
        claimed = root / "running" / path.name
        try:
            path.rename(claimed)  # atomic: only one worker wins
        except OSError:
            continue
        try:
            task = json.loads(claimed.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            task = {"id": path.stem, "kind": "agent", "prompt": "", "payload": {}}
        task["status"] = "running"
        task["started_at"] = datetime.now().isoformat(timespec="seconds")
        task["updated_at"] = task["started_at"]
        task["progress"] = max(1, int(task.get("progress") or 0))
        task["stage"] = "In process"
        task["attempts"] = int(task.get("attempts") or 0) + 1
        _write(claimed, task)
        return task
    return None


def finish(work_dir: Path, task: dict[str, Any], ok: bool,
           result: str = "", error: str = "") -> dict[str, Any]:
    root = queue_root(work_dir)
    task = {**task, "status": "done" if ok else "failed",
            "result": result[:8000], "error": error[:2000],
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "progress": 100 if ok else int(task.get("progress") or 0),
            "stage": "Complete" if ok else "Failed"}
    _write(root / task["status"] / f"{task['id']}.json", task)
    running = root / "running" / f"{task['id']}.json"
    if running.exists():
        running.unlink()
    return task


def get_task(work_dir: Path, task_id: str) -> dict[str, Any] | None:
    safe = Path(task_id).name  # no path traversal through an id
    root = queue_root(work_dir)
    for state in STATES:
        path = root / state / f"{safe}.json"
        if path.is_file():
            try:
                return _decorate(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                return {"id": safe, "status": state, "error": "unreadable task file"}
    return None


def list_tasks(work_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    root = queue_root(work_dir)
    tasks: list[dict[str, Any]] = []
    for state in STATES:
        for path in sorted((root / state).glob("*.json"), reverse=True):
            try:
                tasks.append(_decorate(json.loads(path.read_text(encoding="utf-8"))))
            except (json.JSONDecodeError, OSError):
                continue
    tasks.sort(key=lambda t: t.get("created_at", ""), reverse=True)
    return tasks[:limit]


def _decorate(task: dict[str, Any]) -> dict[str, Any]:
    """Add elapsed/remaining seconds for the UI timing bar (never stored)."""
    task = dict(task)
    def parse(v: Any) -> datetime | None:
        try: return datetime.fromisoformat(str(v))
        except Exception: return None
    start = parse(task.get("started_at")) or parse(task.get("created_at"))
    end = parse(task.get("finished_at")) or datetime.now()
    task["elapsed_seconds"] = max(0, int((end - start).total_seconds())) if start else 0
    eta = int(task.get("eta_seconds") or ETA_SECONDS.get(str(task.get("kind")), 180))
    task["eta_seconds"] = eta
    task["remaining_seconds"] = 0 if task.get("status") in ("done", "failed") else max(0, eta - task["elapsed_seconds"])
    return task

def update_task(work_dir: Path, task_id: str, **fields: Any) -> dict[str, Any] | None:
    safe = Path(task_id).name; root = queue_root(work_dir)
    for state in STATES:
        path = root / state / f"{safe}.json"
        if not path.is_file(): continue
        try: task = json.loads(path.read_text(encoding="utf-8"))
        except Exception: return None
        task.update(fields); task["updated_at"] = datetime.now().isoformat(timespec="seconds")
        new_state = str(task.get("status") or state)
        if new_state not in STATES: new_state = state; task["status"] = state
        _write(root / new_state / path.name, task)
        if new_state != state and path.exists(): path.unlink()
        return _decorate(task)
    return None

def update_progress(work_dir: Path, task_id: str, progress: int, stage: str) -> None:
    update_task(work_dir, task_id, progress=max(0, min(99, int(progress))), stage=stage)

def recover_stale_running(work_dir: Path) -> int:
    """Close/reopen: a task left in running/ has no worker -> queue it again."""
    root = queue_root(work_dir); moved = 0
    for path in sorted((root / "running").glob("*.json")):
        try: task = json.loads(path.read_text(encoding="utf-8"))
        except Exception: continue
        task.update(status="pending", progress=0, stage="Queued again after restart",
                    updated_at=datetime.now().isoformat(timespec="seconds"))
        task.pop("started_at", None)
        _write(root / "pending" / path.name, task); path.unlink(); moved += 1
    return moved

def find_waiting(work_dir: Path, kind: str) -> dict[str, Any] | None:
    for task in list_tasks(work_dir, limit=200):
        if task.get("kind") == kind and task.get("status") == "waiting":
            return task
    return None


def wait_task(work_dir: Path, task_id: str, timeout: int = 600,
              poll_seconds: float = 2.0) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = get_task(work_dir, task_id)
        if task and task.get("status") in ("done", "failed"):
            return task
        time.sleep(poll_seconds)
    return get_task(work_dir, task_id)
