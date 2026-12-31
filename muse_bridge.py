"""Muse <-> JARVIS bridge CLI. Muse queues work, JARVIS on the PC does it.

Remote (Muse anywhere -> Railway -> Zen's PC):
    JARVIS_BRIDGE_TOKEN=... python muse_bridge.py send "open video folder"
    python muse_bridge.py send --kind screen_agent "open Blender, screenshot"
    python muse_bridge.py send --kind face_swap --source face.jpg --target clip.mp4 "swap"
    python muse_bridge.py send --confirmed "send the email"   # only after Zen says yes
    python muse_bridge.py status <task-id>
    python muse_bridge.py wait <task-id>
    python muse_bridge.py health

Local (same PC, file queue):
    python muse_bridge.py add "create hello.txt and read it back"
    python muse_bridge.py list | show <task-id>

Token comes from env only, never printed. Server: JARVIS_SERVER_URL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_SERVER = "https://jarvis-railway-production-42ff.up.railway.app"
KINDS = ("agent", "screen_agent", "face_swap", "install_face_swap",
         "self_upgrade", "instant", "screenshot")


def _remote(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    token = os.getenv("JARVIS_BRIDGE_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set JARVIS_BRIDGE_TOKEN (same value as Railway; never on the PC).")
    base = os.getenv("JARVIS_SERVER_URL", DEFAULT_SERVER).rstrip("/")
    req = urllib.request.Request(
        base + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Bridge HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}")
    except Exception as exc:
        raise SystemExit(f"Bridge unreachable: {exc}")


def _show(task: dict[str, Any]) -> None:
    print(json.dumps({k: task.get(k) for k in
                      ("id", "kind", "status", "title", "result", "error", "media",
                       "created_at", "started_at", "finished_at")}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Queue work for JARVIS on Zen's PC.")
    sub = parser.add_subparsers(dest="command", required=True)
    send = sub.add_parser("send")
    send.add_argument("prompt")
    send.add_argument("--kind", default="agent", choices=KINDS)
    send.add_argument("--source", default="")
    send.add_argument("--target", default="")
    send.add_argument("--output", default="")
    send.add_argument("--confirmed", action="store_true",
                      help="Zen already confirmed this sensitive task")
    add = sub.add_parser("add")
    add.add_argument("prompt")
    add.add_argument("--kind", default="agent")
    add.add_argument("--source", default="")
    add.add_argument("--target", default="")
    add.add_argument("--output", default="")
    sub.add_parser("list")
    sub.add_parser("health")
    for name in ("show", "status", "wait"):
        cmd = sub.add_parser(name)
        cmd.add_argument("task_id")
        if name == "wait":
            cmd.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    if args.command == "health":
        print(json.dumps(_remote("GET", "/api/bridge/health"), indent=2))
        return 0
    if args.command == "send":
        payload = {k: v for k, v in (("source", args.source), ("target", args.target),
                                     ("output", args.output)) if v}
        task = _remote("POST", "/api/bridge/tasks",
                       {"prompt": args.prompt, "kind": args.kind, "payload": payload,
                        "confirmed_by_zen": args.confirmed})["task"]
        _show(task)
        print(f"Sent to PC queue. Watch: python muse_bridge.py wait {task['id']}")
        return 0
    if args.command == "status":
        _show(_remote("GET", f"/api/bridge/tasks/{args.task_id}")["task"])
        return 0
    if args.command == "wait":
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            task = _remote("GET", f"/api/bridge/tasks/{args.task_id}")["task"]
            if task["status"] in ("done", "failed", "waiting_confirm"):
                _show(task)
                return 0 if task["status"] == "done" else 1
            time.sleep(5)
        print("Timed out waiting; task still queued/running on PC.")
        return 1

    # Local file queue (same PC).
    import task_queue
    from jarvis_env import load_env
    load_env()
    root = Path(os.path.expandvars(os.path.expanduser(
        os.getenv("JARVIS_WORK_DIR", str(Path.home() / "Documents" / "Jarvis Work")))))
    if args.command == "add":
        payload = {k: v for k, v in (("source", args.source), ("target", args.target),
                                     ("output", args.output)) if v}
        task = task_queue.enqueue(root, args.prompt, kind=args.kind,
                                  source="muse", payload=payload)
        print(json.dumps(task, indent=2))
    elif args.command == "list":
        for task in task_queue.list_tasks(root):
            print(f"{task['id']}  {task.get('status', '?'):8} {task.get('kind', '')}  "
                  f"{str(task.get('prompt', ''))[:80]}")
    elif args.command == "show":
        print(json.dumps(task_queue.get_task(root, args.task_id), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
