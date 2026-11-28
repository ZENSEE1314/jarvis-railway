"""Run Claude Code against the FreeLLMAPI gateway to do real coding work in a sandbox folder."""
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import model_rotation

GEMINI_PATTERN = re.compile(r"gemini|gemma", re.IGNORECASE)  # rejects Claude Code's tool schemas
CODE_TIMEOUT_SECONDS = 600
MAX_OUTPUT_CHARS = 6000
MAX_TURNS = 20
BUILD_INSTRUCTIONS = (
    "Build this fully now in the current folder. Nobody can answer questions, so do not ask any: "
    "choose sensible defaults (for a web app, a simple self-contained index.html with CSS and JS, no build step), "
    "write all the files, and finish with a short summary of what you made and how to run it.\n\nTask: "
)
# NOTE: "auto" can route to Gemini, which rejects Claude Code's tool schemas; gpt-oss-120b accepts them.
CODE_MODEL = os.getenv("JARVIS_CODE_MODEL", "claude-sonnet-4-5")
# Tried in order when a model is rate limited. JARVIS_CODE_MODELS="a,b,c" overrides.
# Verified to build files through the gateway: claude-sonnet-4-5 (auto-routed slot), glm-4.7-flash.
CODE_MODELS = model_rotation.parse_models(
    os.getenv("JARVIS_CODE_MODELS", ""), [CODE_MODEL, "glm-4.7-flash", "gpt-oss-120b"])
PER_MODEL_TIMEOUT_SECONDS = 240


def code_agent_available() -> bool:
    return shutil.which("claude") is not None


def run_code_task(task: str, gateway_url: str, key: str, work_dir: Path) -> str:
    """Run `claude -p` inside work_dir only; the gateway serves the model.

    If a model is rate limited, the same task is retried on the next model.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(gateway_url)
    output = ""
    models = CODE_MODELS
    if os.getenv("JARVIS_AUTO_MODELS", "1") != "0":
        models = model_rotation.with_discovered(CODE_MODELS, gateway_url, key, exclude=GEMINI_PATTERN)
    for model in model_rotation.order(models):
        # Drop CLAUDE_* vars so a Claude Code started from inside another session doesn't inherit its setup.
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE", "CLAUDECODE"))},
            "ANTHROPIC_BASE_URL": f"{parsed.scheme}://{parsed.netloc}",
            "ANTHROPIC_AUTH_TOKEN": key,
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_SMALL_FAST_MODEL": model,
        }
        env.pop("ANTHROPIC_API_KEY", None)
        try:
            result = subprocess.run(
                ["claude", "-p", BUILD_INSTRUCTIONS + task, "--permission-mode", "acceptEdits",
                 "--max-turns", str(MAX_TURNS)],
                cwd=work_dir, env=env, capture_output=True, text=True,
                timeout=PER_MODEL_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            model_rotation.mark_limited(model)  # too slow right now; try the next model
            output = f"{model} timed out."
            continue
        output = (result.stdout or result.stderr or "").strip()
        failed = result.returncode != 0 or not result.stdout.strip()
        if failed and model_rotation.is_rate_limited(output):
            model_rotation.mark_limited(model)
            continue
        break
    return output[-MAX_OUTPUT_CHARS:] or "The coding agent finished without output."
