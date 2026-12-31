"""One-command JARVIS check for the PC. Prints yes/no only, never key values.

Run:  python check_jarvis.py
Screenshot the output and send it to Pika if anything says FAIL.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from jarvis_env import load_env


def probe(url: str, key: str = "", timeout: int = 8) -> str:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return f"OK (HTTP {resp.status})"
    except Exception as exc:
        return f"FAIL ({exc})"


def gpu() -> str:
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except Exception:
            pass
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_VideoController | "
                 "Select-Object -ExpandProperty Name"],
                capture_output=True, text=True, timeout=20)
            if out.stdout.strip():
                return out.stdout.strip().replace("\n", "; ")
        except Exception:
            pass
    return "not detected"


def main() -> int:
    env_file = load_env()
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"OS: {platform.platform()}")
    print(f"GPU: {gpu()}")
    print(f".env file: {env_file if env_file else 'NOT FOUND - copy env.example to .env next to desktop_jarvis.py'}")
    for name in ("FREELLM_API_KEY", "GEMINI_API_KEY", "JARVIS_WORKER_TOKEN"):
        print(f"{name}: {'set' if os.getenv(name) else 'not set'}")

    gateway = os.getenv("FREELLM_URL", "http://localhost:3001/v1").rstrip("/")
    print(f"Gateway URL: {gateway}")
    print(f"Gateway /models: {probe(gateway + '/models', os.getenv('FREELLM_API_KEY', ''))}")
    print(f"Gateway model: {os.getenv('FREELLM_MODEL', 'auto')}")

    ollama = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    print(f"Ollama {ollama}: {probe(ollama + '/api/tags')}")
    print(f"Ollama model: {os.getenv('OLLAMA_MODEL', 'qwen2.5:0.5b')}")

    work = Path(os.path.expandvars(os.path.expanduser(
        os.getenv("JARVIS_WORK_DIR", str(Path.home() / "Documents" / "Jarvis Work")))))
    print(f"Work folder: {work} ({'exists' if work.exists() else 'will be created'})")
    try:
        from face_swap import face_swap_status
        fs = face_swap_status(work)
        print(f"Face swap: {'installed at ' + str(fs['facefusion_dir']) if fs['installed'] else 'not installed'}"
              f" | GPU: {fs['gpu']['detail']} | provider: {fs['provider']}")
        if not fs["installed"]:
            print("  Install: start JARVIS and say 'install face swap', then 'install face swap confirm'")
    except Exception as exc:
        print(f"Face swap check failed: {exc}")
    print(f"Task queue: {work / 'jarvis_tasks'} (Muse: python muse_bridge.py add \"...\")")
    print("Next: python desktop_jarvis.py   then ask JARVIS: create hello.txt with hello zen, then read it back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
