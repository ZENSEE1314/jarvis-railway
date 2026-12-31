"""Stdlib .env loader for Desktop JARVIS (no pip install needed on the PC).

Desktop JARVIS previously never loaded .env at all (only server.py did, via
python-dotenv), so FREELLM_API_KEY set in a .env file next to the code was
invisible to the agent loop and chat silently fell back to Railway.
"""
from __future__ import annotations

import os
from pathlib import Path


def parse_env_text(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines. Quotes, `export `, comments and blanks handled."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not all(c.isalnum() or c == "_" for c in key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            # Drop an unquoted trailing comment: KEY=value  # note
            value = value.split(" #", 1)[0].strip()
        values[key] = os.path.expandvars(os.path.expanduser(value))
    return values


def env_candidates() -> list[Path]:
    """Where .env is looked for, in order. JARVIS_ENV_FILE wins."""
    explicit = os.getenv("JARVIS_ENV_FILE", "").strip()
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd() / ".env", here / ".env", Path.home() / ".jarvis" / ".env"]
    if explicit:
        candidates.insert(0, Path(os.path.expandvars(os.path.expanduser(explicit))))
    seen: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.append(path)
    return seen


def load_env() -> Path | None:
    """Load the first .env found. Real environment variables always win.

    Returns the file loaded, or None. Never raises: a broken .env must not
    stop JARVIS from starting.
    """
    for path in env_candidates():
        try:
            if not path.is_file():
                continue
            for key, value in parse_env_text(path.read_text(encoding="utf-8", errors="replace")).items():
                os.environ.setdefault(key, value)
            return path
        except OSError:
            continue
    return None
