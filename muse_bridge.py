"""Muse <-> JARVIS bridge CLI. Muse queues work, JARVIS on the PC does it.

    python muse_bridge.py add "create hello.txt with hello zen and read it back"
    python muse_bridge.py add --kind face_swap --source face.jpg --target clip.mp4 "swap"
    python muse_bridge.py list
    python muse_bridge.py show <task-id>
    python muse_bridge.py wait <task-id>

Tasks are JSON files in <JARVIS_WORK_DIR>/jarvis_tasks/ (see task_queue.py).
The desktop app's worker picks them up automatically. The same queue is on
the local HTTP API: POST/GET http://127.0.0.1:8765/api/tasks
Remote route: Muse creates a task on the Railway server (POST /api/tasks);
the desktop app polls it, runs the agent loop on the PC, and completes it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import task_queue
from jarvis_env import load_env


def work_dir() -> Path:
    load_env()
    return Path(os.path.expandvars(os.path.expanduser(
        os.getenv("JARVIS_WORK_DIR", str(Path.home() / "Documents" / "Jarvis Work")))))


def main() -> int:
    parser = argparse.ArgumentParser(description="Queue work for JARVIS on this PC.")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("prompt")
    add.add_argument("--kind", default="agent", choices=task_queue.KINDS)
    add.add_argument("--source", default="")
    add.add_argument("--target", default="")
    add.add_argument("--output", default="")
    sub.add_parser("list")
    for name in ("show", "wait"):
        cmd = sub.add_parser(name)
        cmd.add_argument("task_id")
    args = parser.parse_args()
    root = work_dir()

    if args.command == "add":
        payload = {k: v for k, v in (("source", args.source), ("target", args.target),
                                     ("output", args.output)) if v}
        task = task_queue.enqueue(root, args.prompt, kind=args.kind,
                                  source="muse", payload=payload)
        print(json.dumps(task, indent=2))
        print(f"Queued. Watch it with: python muse_bridge.py wait {task['id']}")
    elif args.command == "list":
        for task in task_queue.list_tasks(root):
            print(f"{task['id']}  {task.get('status', '?'):8} {task.get('kind', '')}  "
                  f"{str(task.get('prompt', ''))[:80]}")
    elif args.command == "show":
        print(json.dumps(task_queue.get_task(root, args.task_id), indent=2))
    elif args.command == "wait":
        task = task_queue.wait_task(root, args.task_id)
        print(json.dumps(task, indent=2))
        return 0 if task and task.get("status") == "done" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
