"""Obsidian-style memory: markdown notes linked with [[wiki links]], searchable, optionally synced to a private git repo.

Open the vault folder in Obsidian to browse it. Everything written here is scrubbed of anything that looks like a secret.
"""
import base64
import re
import threading
from datetime import datetime
from pathlib import Path

import project_sandbox

LINKABLE_FOLDERS = ("Projects", "Facts", "People", "Topics")
MIN_LINK_TITLE = 4
MAX_SNIPPET = 400
MAX_REPLY_LOGGED = 600
STOPWORDS = set(
    "the and for you your that this with have from what when where which will would could should about "
    "there their them then than into just like make made please jarvis tell show give want need can how "
    "does did are was were been being not but all any some more most also very".split()
)
HOME_NOTE = (
    "# Jarvis memory\n\nThis vault is Jarvis's long-term memory. Open it in Obsidian.\n\n"
    "- `Conversations/` one note per day\n- `Projects/` one note per build\n- `Facts/` things you asked Jarvis to remember\n"
    "- `Lessons.md` what worked and what failed\n"
)


def safe_title(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|#^\[\]]+', " ", title)
    return re.sub(r"\s+", " ", cleaned).strip()[:80] or "Untitled"


def scrub(text: str) -> str:
    return project_sandbox.SECRET_PATTERNS.sub("[redacted]", text or "")


class Vault:
    def __init__(self, root: Path, remote: str = ""):
        self.root = Path(root)
        self.remote = remote
        self.token = ""  # git access token for pushing; sent as a request header, never stored in the repo URL
        self.lock = threading.Lock()
        self.dirty = False
        self.root.mkdir(parents=True, exist_ok=True)
        home = self.root / "Home.md"
        if not home.exists():
            home.write_text(HOME_NOTE, encoding="utf-8")

    # ---- writing ----
    def _note(self, folder: str, title: str) -> Path:
        directory = self.root / folder if folder else self.root
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{safe_title(title)}.md"

    def linkable_titles(self) -> list[str]:
        titles = []
        for folder in LINKABLE_FOLDERS:
            directory = self.root / folder
            if directory.exists():
                titles += [p.stem for p in directory.glob("*.md") if len(p.stem) >= MIN_LINK_TITLE]
        return sorted(titles, key=len, reverse=True)

    def link(self, text: str, skip: str = "") -> str:
        """Turn the first mention of each known note title into a [[link]]."""
        for title in self.linkable_titles():
            if title.lower() == skip.lower():
                continue
            pattern = re.compile(rf"(?<![\[\w]){re.escape(title)}(?![\]\w])", re.IGNORECASE)
            text = pattern.sub(lambda m: f"[[{title}]]" if m.group(0) == title else f"[[{title}|{m.group(0)}]]", text, count=1)
        return text

    def write(self, folder: str, title: str, body: str, append: bool = False) -> Path:
        path = self._note(folder, title)
        body = self.link(scrub(body), skip=safe_title(title))
        with self.lock:
            if append and path.exists():
                with path.open("a", encoding="utf-8") as f:
                    f.write("\n" + body.rstrip() + "\n")
            else:
                path.write_text(f"# {safe_title(title)}\n\n{body.rstrip()}\n", encoding="utf-8")
            self.dirty = True
        return path

    def log_turn(self, session_id: str, user: str, reply: str) -> None:
        now = datetime.now()
        line = f"- {now:%H:%M} ({session_id}) **You:** {user.strip()}\n  **Jarvis:** {reply.strip()[:MAX_REPLY_LOGGED]}"
        path = self._note("Conversations", now.strftime("%Y-%m-%d"))
        if path.exists():
            self.write("Conversations", now.strftime("%Y-%m-%d"), line, append=True)
        else:
            self.write("Conversations", now.strftime("%Y-%m-%d"), line)

    def remember_fact(self, text: str) -> str:
        words = [w for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS][:5]
        title = " ".join(words) or "Note"
        self.write("Facts", title, f"{text.strip()}\n\n_Saved {datetime.now():%Y-%m-%d %H:%M}_", append=self._note("Facts", title).exists())
        return safe_title(title)

    def record_project(self, name: str, task: str, outcome: str) -> None:
        self.write("Projects", name, f"**Task:** {task}\n\n**Result ({datetime.now():%Y-%m-%d %H:%M}):** {outcome}",
                   append=self._note("Projects", name).exists())

    def record_lesson(self, text: str) -> None:
        path = self.root / "Lessons.md"
        line = f"- {datetime.now():%Y-%m-%d} {scrub(text)}"
        with self.lock:
            if path.exists():
                with path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            else:
                path.write_text("# Lessons\n\n" + line + "\n", encoding="utf-8")
            self.dirty = True

    # ---- reading ----
    def recall(self, query: str, limit: int = 3) -> list[str]:
        """Best-matching notes for a question, as short 'Title: snippet' strings (newest conversations count less)."""
        words = {w for w in re.findall(r"[a-z0-9']+", query.lower()) if len(w) >= 4 and w not in STOPWORDS}
        if not words:
            return []
        scored = []
        for path in self.root.rglob("*.md"):
            if path.name == "Home.md" or ".git" in path.parts:
                continue
            try:
                body = path.read_text(encoding="utf-8")
            except OSError:
                continue
            lower = body.lower()
            score = sum(lower.count(w) for w in words) + 3 * sum(w in path.stem.lower() for w in words)
            if path.parent.name == "Conversations":
                score *= 0.5
            if score > 0:
                scored.append((score, path, body))
        scored.sort(key=lambda s: s[0], reverse=True)
        results = []
        for _, path, body in scored[:limit]:
            first = next((body.lower().find(w) for w in words if w in body.lower()), 0)
            start = max(0, first - 80)
            results.append(f"{path.stem}: {body[start:start + MAX_SNIPPET].strip()}")
        return results

    # ---- git sync ----
    def sync(self) -> str:
        """Commit and push the vault. Safe to call often; does nothing when clean or no remote is set."""
        if not self.remote:
            return "No vault remote set."
        with self.lock:
            if not self.dirty:
                return "Nothing new."
            self.dirty = False
        try:
            return self._sync_locked()
        except FileNotFoundError:
            self.dirty = True
            return "Git isn't installed on this server, so the backup can't run."

    def _sync_locked(self) -> str:
        project_sandbox.ensure_repo(self.root, self.remote)
        flagged = project_sandbox.find_secrets(self.root, ".")
        if flagged:
            self.dirty = True
            return "Not synced: possible secrets in " + ", ".join(flagged[:5])
        project_sandbox._git(self.root, "add", "-A")
        staged = project_sandbox._git(self.root, "diff", "--cached", "--quiet").returncode != 0
        if staged:
            commit = project_sandbox._git(self.root, "-c", "user.name=Jarvis", "-c", "user.email=jarvis@localhost",
                                          "commit", "-q", "-m", "Jarvis memory update")
            if commit.returncode != 0:
                self.dirty = True
                return f"Commit failed: {commit.stderr.strip()[:200]}"
        elif not self._unpushed():
            return "Nothing new."
        auth = self._auth_args()
        project_sandbox._git(self.root, *auth, "pull", "--rebase", "-q", "origin", "main")
        push = project_sandbox._git(self.root, *auth, "push", "-q", "-u", "origin", "HEAD:main")
        if push.returncode != 0:
            self.dirty = True
            hint = "" if self.token else " Add a git access token on the Settings page."
            return f"Saved here, but the push to git failed: {self._clean(push.stderr)[:260]}{hint}"
        return "Memory synced to git."

    def _unpushed(self) -> bool:
        """True when this vault has commits that never reached the remote (for example after a failed push)."""
        if project_sandbox._git(self.root, "rev-parse", "--verify", "-q", "HEAD").returncode != 0:
            return False  # nothing committed at all
        ahead = project_sandbox._git(self.root, "rev-list", "--count", "origin/main..HEAD")
        return ahead.returncode != 0 or ahead.stdout.strip() not in ("0", "")

    def _encoded_token(self) -> str:
        return base64.b64encode(f"x-access-token:{self.token}".encode()).decode()

    def _auth_args(self) -> tuple:
        if not self.token:
            return ()
        return ("-c", f"http.extraheader=Authorization: Basic {self._encoded_token()}")

    def _clean(self, text: str) -> str:
        """Error text with the token (plain or encoded) removed."""
        text = text.strip()
        if self.token:
            text = text.replace(self.token, "[token]").replace(self._encoded_token(), "[token]")
        return text
