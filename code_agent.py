"""Run Claude Code against the FreeLLMAPI gateway to do real coding work in a sandbox folder."""
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

CODE_TIMEOUT_SECONDS = 600
MAX_OUTPUT_CHARS = 6000
MAX_TURNS = 20
# NOTE: "auto" can route to Gemini, which rejects Claude Code's tool schemas; gpt-oss-120b accepts them.
CODE_MODEL = os.getenv("JARVIS_CODE_MODEL", "gpt-oss-120b")


def code_agent_available() -> bool:
    return shutil.which("claude") is not None


def run_code_task(task: str, gateway_url: str, key: str, work_dir: Path) -> str:
    """Run `claude -p` inside work_dir only; the gateway serves the model."""
    work_dir.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(gateway_url)
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": f"{parsed.scheme}://{parsed.netloc}",
        "ANTHROPIC_AUTH_TOKEN": key,
        "ANTHROPIC_MODEL": CODE_MODEL,
        "ANTHROPIC_SMALL_FAST_MODEL": CODE_MODEL,
    }
    env.pop("ANTHROPIC_API_KEY", None)
    result = subprocess.run(
        ["claude", "-p", task, "--permission-mode", "acceptEdits",
         "--max-turns", str(MAX_TURNS)],
        cwd=work_dir, env=env, capture_output=True, text=True,
        timeout=CODE_TIMEOUT_SECONDS,
    )
    output = (result.stdout or result.stderr or "").strip()
    return output[-MAX_OUTPUT_CHARS:] or "The coding agent finished without output."
