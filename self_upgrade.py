"""Self-upgrade: JARVIS updates itself and installs its face-swap tool.

Chat commands (handled locally, before the model):
    upgrade yourself        git pull --ff-only + compile + unit tests
    install face swap       explains, then asks for confirmation
    install face swap confirm   queues the FaceFusion install as a task

Nothing here runs without Zen's exact command. A dirty git tree stops the
upgrade instead of overwriting local changes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
FACEFUSION_REPO = "https://github.com/facefusion/facefusion.git"


def _run(command: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str]:
    try:
        result = subprocess.run(command, cwd=str(cwd), capture_output=True,
                                text=True, encoding="utf-8", errors="replace",
                                timeout=timeout)
        out = ((result.stdout or "") + (result.stderr or "")).strip()
        return result.returncode, out[-1500:]
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s: {' '.join(command)}"
    except Exception as exc:
        return 1, str(exc)


def self_upgrade(repo_dir: Path = REPO_DIR) -> str:
    if not (repo_dir / ".git").exists():
        return ("I cannot upgrade myself: this copy is not a git checkout. "
                "Clone the repo and run JARVIS from there, then say 'upgrade yourself'.")
    code, status = _run(["git", "status", "--porcelain", "--untracked-files=no"], repo_dir)
    if code != 0:
        return f"Upgrade stopped, git status failed: {status}"
    if status.strip():
        return ("Upgrade stopped: local files were changed, I will not overwrite them:\n"
                + status[:800] + "\nCommit or undo those, then say 'upgrade yourself' again.")
    code, pull = _run(["git", "pull", "--ff-only"], repo_dir)
    if code != 0:
        return f"Upgrade failed at git pull (nothing changed): {pull}"
    if "Already up to date" in pull:
        return "Already up to date. No restart needed."
    code, compile_out = _run(
        [sys.executable, "-m", "py_compile", "desktop_jarvis.py", "agent_loop.py",
         "pc_tools.py", "face_swap.py", "task_queue.py"], repo_dir)
    if code != 0:
        return f"Updated, but the new code does not compile. Send this to Pika:\n{compile_out}"
    code, tests = _run(
        [sys.executable, "-m", "unittest", "tests.test_agent_loop",
         "tests.test_desktop_agent"], repo_dir, timeout=180)
    if code != 0:
        return f"Updated, but tests failed. Send this to Pika:\n{tests[-1000:]}"
    return (f"Upgraded: {pull.splitlines()[-1] if pull else 'done'}. Tests pass. "
            "Restart JARVIS (close this window, double-click run_desktop_jarvis.bat) "
            "to use the new version.")


def install_face_swap(work_dir: Path) -> str:
    """Clone + install FaceFusion into the Jarvis Work folder. Long-running:
    the desktop worker runs this as a queued task, not inside a chat reply."""
    from face_swap import face_swap_status, gpu_info

    status = face_swap_status(work_dir)
    if status["installed"]:
        return f"FaceFusion already installed at {status['facefusion_dir']}."
    target = work_dir / "facefusion"
    if not (target / ".git").exists():
        code, out = _run(["git", "clone", "--depth", "1", FACEFUSION_REPO, str(target)],
                         work_dir, timeout=900)
        if code != 0:
            return f"FaceFusion download failed: {out}"
    provider = "cuda" if gpu_info()["nvidia"] else "default"
    install_script = target / "install.py"
    if install_script.is_file():
        code, out = _run([sys.executable, "install.py", "--onnxruntime", provider],
                         target, timeout=3600)
        if code != 0:
            return (f"FaceFusion downloaded to {target} but install failed "
                    f"(--onnxruntime {provider}): {out}")
    return (f"FaceFusion installed at {target} ({provider}). The inswapper model "
            "downloads on first face-swap run. Ask JARVIS to swap a face to test.")
