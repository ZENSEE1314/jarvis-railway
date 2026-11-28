"""Project sandbox: each build task gets its own folder, and finished work is committed and pushed to git."""
import re
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Callable

GIT_TIMEOUT_SECONDS = 120
MAX_SLUG_LENGTH = 40
MAX_LISTED_FILES = 50
BLOCKED_FILE_NAMES = re.compile(r"(^|/)(\.env(\..*)?|id_rsa.*|.*\.pem|.*\.key|credentials\.json)$", re.IGNORECASE)
SECRET_PATTERNS = re.compile(
    r"(AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|freellmapi-[0-9a-f]{20,}|rlwy_(?:proj|acct)_\w{20,}"
    r"|ghp_[0-9A-Za-z]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
DEFAULT_GITIGNORE = ".env\n.env.*\n*.pem\n*.key\nnode_modules/\n__pycache__/\n.venv/\n"

jobs: dict[str, dict] = {}


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:MAX_SLUG_LENGTH].strip("-")
    return slug or "project"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                          timeout=GIT_TIMEOUT_SECONDS)


def ensure_repo(repo: Path, remote: str) -> None:
    """Make sure the projects repo exists with a .gitignore and the configured remote."""
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        _git(repo, "init", "-q", "-b", "main")
    gitignore = repo / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text(DEFAULT_GITIGNORE, encoding="utf-8")
    if remote:
        if _git(repo, "remote", "get-url", "origin").returncode != 0:
            _git(repo, "remote", "add", "origin", remote)
        else:
            _git(repo, "remote", "set-url", "origin", remote)


def find_secrets(repo: Path, folder: str) -> list[str]:
    """Files in the project that look like they hold secrets."""
    flagged = []
    for path in (repo / folder).rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        rel = path.relative_to(repo).as_posix()
        if BLOCKED_FILE_NAMES.search(rel):
            flagged.append(rel)
            continue
        try:
            if SECRET_PATTERNS.search(path.read_text(encoding="utf-8", errors="ignore")):
                flagged.append(rel)
        except OSError:
            continue
    return flagged


def publish(repo: Path, folder: str, message: str, remote: str) -> str:
    """Commit the project folder and push it. Returns a short status line."""
    flagged = find_secrets(repo, folder)
    if flagged:
        return "Not uploaded: possible secrets in " + ", ".join(flagged[:5])
    _git(repo, "add", "--", folder)
    if _git(repo, "diff", "--cached", "--quiet").returncode == 0:
        return "Nothing new to upload."
    commit = _git(repo, "commit", "-q", "-m", message)
    if commit.returncode != 0:
        return f"Commit failed: {commit.stderr.strip()[:200]}"
    if not remote:
        return "Saved to git locally (no remote configured)."
    _git(repo, "pull", "--rebase", "-q", "origin", "main")
    push = _git(repo, "push", "-q", "-u", "origin", "HEAD:main")
    if push.returncode != 0:
        return f"Committed, but push failed: {push.stderr.strip()[:200]}"
    return "Uploaded to git."


def run_project(task: str, name: str, repo: Path, remote: str,
                runner: Callable[[str, Path], str]) -> dict:
    """Run one build task in its own folder, then publish it. runner(task, folder) does the work."""
    ensure_repo(repo, remote)
    slug = slugify(name or task)
    folder = repo / slug
    folder.mkdir(parents=True, exist_ok=True)
    output = runner(task, folder)
    git_status = publish(repo, slug, f"Jarvis: {slug}", remote)
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    return {"project": slug, "files": files[:MAX_LISTED_FILES], "agent_output": output, "git": git_status}


def start_job(task: str, name: str, repo: Path, remote: str,
              runner: Callable[[str, Path], str],
              on_done: Callable[[dict], None] | None = None) -> str:
    """Run a project in the background and return a job id to poll."""
    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = {"status": "running"}

    def work() -> None:
        try:
            jobs[job_id] = {"status": "done", **run_project(task, name, repo, remote, runner)}
        except Exception as e:
            jobs[job_id] = {"status": "error", "error": str(e)[:300]}
        if on_done:
            try:
                on_done({"task": task, **jobs[job_id]})
            except Exception:
                pass

    threading.Thread(target=work, daemon=True).start()
    return job_id
