"""Local face-swap route for JARVIS (FaceFusion + inswapper, on Zen's GPU).

The model used to refuse face-swap requests outright. This is a tool, not a
refusal: for Zen's own / consented media it runs FaceFusion headless if it
is installed, and if not, it says exactly what is missing and how to
install it (the "install face swap" command queues that install).

Nothing is downloaded or installed by this module. Installing is a
separate, explicitly confirmed step (see self_upgrade.install_face_swap).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def _expand(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(raw).strip().strip('"'))))


def gpu_info() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=name,memory.total,utilization.gpu",
                 "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=15)
            if out.returncode == 0 and out.stdout.strip():
                return {"nvidia": True, "detail": out.stdout.strip().splitlines()[0]}
        except Exception:
            pass
    return {"nvidia": False, "detail": "no NVIDIA GPU detected (CPU mode)"}


def facefusion_dir(work_dir: Path) -> Path | None:
    candidates = [
        os.getenv("FACEFUSION_DIR", ""), os.getenv("JARVIS_FACEFUSION_DIR", ""),
        str(work_dir / "facefusion"), str(Path.home() / "facefusion"),
        str(Path.home() / "FaceFusion"),
        str(Path.home() / "Documents" / "facefusion"),
        str(Path.home() / "Documents" / "FaceFusion"),
    ]
    for raw in candidates:
        if not raw:
            continue
        path = _expand(raw)
        if (path / "facefusion.py").is_file() or (path / "run.py").is_file():
            return path
    return None


def inswapper_model(folder: Path | None, work_dir: Path) -> Path | None:
    raw = os.getenv("INSWAPPER_MODEL", "")
    candidates = [_expand(raw)] if raw else []
    for base in [folder, work_dir, Path.home()]:
        if base:
            candidates += [base / ".assets" / "models" / "inswapper_128.onnx",
                           base / "models" / "inswapper_128.onnx",
                           base / "inswapper_128.onnx"]
    for path in candidates:
        if path.is_file():
            return path
    return None


def face_swap_status(work_dir: Path) -> dict[str, Any]:
    folder = facefusion_dir(work_dir)
    gpu = gpu_info()
    return {
        "installed": folder is not None,
        "facefusion_dir": str(folder) if folder else None,
        "inswapper_model": str(inswapper_model(folder, work_dir) or "") or None,
        "gpu": gpu,
        "provider": _provider(gpu),
        "install_hint": "" if folder else
            "Say 'install face swap' to JARVIS (it asks you to confirm), or set "
            "FACEFUSION_DIR in .env to your existing FaceFusion folder.",
    }


def _provider(gpu: dict[str, Any]) -> str:
    choice = os.getenv("JARVIS_FACE_SWAP_PROVIDER", "auto").strip().lower()
    if choice in ("cuda", "cpu"):
        return choice
    return "cuda" if gpu.get("nvidia") else "cpu"


def _command(folder: Path, source: Path, target: Path, output: Path,
             provider: str) -> list[str]:
    model = os.getenv("JARVIS_FACE_SWAPPER_MODEL", "inswapper_128").strip() or "inswapper_128"
    python = os.getenv("FACEFUSION_PYTHON", "").strip() or sys.executable
    if (folder / "facefusion.py").is_file():
        # FaceFusion 3.x
        return [python, str(folder / "facefusion.py"), "headless-run",
                "--source-paths", str(source), "--target-path", str(target),
                "--output-path", str(output),
                "--processors", "face_swapper",
                "--face-swapper-model", model,
                "--execution-providers", provider]
    # FaceFusion 2.x
    return [python, str(folder / "run.py"), "--headless",
            "-s", str(source), "-t", str(target), "-o", str(output),
            "--frame-processors", "face_swapper",
            "--face-swapper-model", model,
            "--execution-providers", provider]


def run_face_swap(source_raw: str, target_raw: str, output_raw: str,
                  work_dir: Path) -> str:
    """Swap the face from source image onto target image/video. Returns text."""
    source, target = _expand(source_raw), _expand(target_raw)
    if not source.is_absolute():
        source = work_dir / source
    if not target.is_absolute():
        target = work_dir / target
    for label, path in (("source", source), ("target", target)):
        if not path.is_file():
            return (f"Face swap cannot start: {label} file not found: {path}. "
                    f"Put it in the Jarvis Work folder or give the full path.")
    if source.suffix.lower() not in IMAGE_EXTS:
        return f"Face swap source must be an image ({', '.join(sorted(IMAGE_EXTS))}): {source}"
    if target.suffix.lower() not in IMAGE_EXTS | VIDEO_EXTS:
        return f"Face swap target must be an image or video: {target}"

    status = face_swap_status(work_dir)
    if not status["installed"]:
        return ("Face swap tool is not installed on this PC yet, so I cannot run it. "
                f"GPU: {status['gpu']['detail']}. {status['install_hint']} "
                "After install, ask again with the source and target files.")

    output = _expand(output_raw) if output_raw else \
        work_dir / "face_swap" / f"{target.stem}_swapped{target.suffix}"
    if not output.is_absolute():
        output = work_dir / output
    output.parent.mkdir(parents=True, exist_ok=True)

    folder = Path(status["facefusion_dir"])
    try:
        timeout = max(60, int(os.getenv("JARVIS_FACE_SWAP_TIMEOUT", "1800")))
    except ValueError:
        timeout = 1800

    providers = [status["provider"]]
    if providers[0] == "cuda":
        providers.append("cpu")  # fast CUDA failure falls back to CPU once
    errors: list[str] = []
    for provider in providers:
        started = time.monotonic()
        try:
            result = subprocess.run(
                _command(folder, source, target, output, provider),
                cwd=str(folder), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return (f"Face swap timed out after {timeout}s ({provider}). "
                    f"Try a shorter clip, or raise JARVIS_FACE_SWAP_TIMEOUT in .env.")
        except Exception as exc:
            return f"Face swap could not start: {exc}"
        if output.is_file() and output.stat().st_size > 0:
            return (f"Face swap done ({provider}): {output} "
                    f"({output.stat().st_size} bytes). Verify it looks right before posting.")
        tail = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()[-800:]
        errors.append(f"{provider} exit={result.returncode}: {tail}")
        if time.monotonic() - started > 120:
            break  # do not redo a long render on CPU
    return "Face swap failed. " + " | ".join(errors)
