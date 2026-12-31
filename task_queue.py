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

STATES = ("pending", "running", "done", "failed")
KINDS = ("agent", "face_swap", "install_face_swap", "self_upgrade")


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
            source: str = "muse", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"Unknown task kind {kind!r}; use one of {KINDS}")
    task_id = datetime.now().strftime("%Y%m%d%H%M%S") + "-" + secrets.token_hex(3)
    task = {
        "id": task_id, "kind": kind, "source": source,
        "prompt": str(prompt).strip(), "payload": payload or {},
        "status": "pending",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "result": "", "error": "",
    }
    _write(queue_root(work_dir) / "pending" / f"{task_id}.json", task)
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
        _write(claimed, task)
        return task
    return None


def finish(work_dir: Path, task: dict[str, Any], ok: bool,
           result: str = "", error: str = "") -> dict[str, Any]:
    root = queue_root(work_dir)
    task = {**task, "status": "done" if ok else "failed",
            "result": result[:8000], "error": error[:2000],
            "finished_at": datetime.now().isoformat(timespec="seconds")}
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
                return json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {"id": safe, "status": state, "error": "unreadable task file"}
    return None


def list_tasks(work_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    root = queue_root(work_dir)
    tasks: list[dict[str, Any]] = []
    for state in STATES:
        for path in sorted((root / state).glob("*.json"), reverse=True):
            try:
                tasks.append(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
    tasks.sort(key=lambda t: t.get("created_at", ""), reverse=True)
    return tasks[:limit]


def wait_task(work_dir: Path, task_id: str, timeout: int = 600,
              poll_seconds: float = 2.0) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = get_task(work_dir, task_id)
        if task and task.get("status") in ("done", "failed"):
            return task
        time.sleep(poll_seconds)
    return get_task(work_dir, task_id)
