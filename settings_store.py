"""Settings entered on the web settings page, saved in the data folder (file mode 600). Environment variables are the fallback."""
import json
import os
import threading

import connector_setup
from pathlib import Path

# key -> (environment variable fallback, is secret)
FIELDS = {
    "whatsapp_owner": ("WHATSAPP_OWNER_NUMBER", False),
    "whatsapp_token": ("WHATSAPP_TOKEN", True),
    "whatsapp_phone_id": ("WHATSAPP_PHONE_NUMBER_ID", False),
    "whatsapp_verify_token": ("WHATSAPP_VERIFY_TOKEN", True),
    "whatsapp_app_secret": ("WHATSAPP_APP_SECRET", True),
    "imap_host": ("JARVIS_IMAP_HOST", False),
    "imap_port": ("JARVIS_IMAP_PORT", False),
    "imap_user": ("JARVIS_IMAP_USER", False),
    "imap_password": ("JARVIS_IMAP_PASSWORD", True),
    "ics_url": ("JARVIS_ICS_URL", True),
    "timezone": ("JARVIS_TIMEZONE", False),
    "voice": ("JARVIS_VOICE", False),  # on/off: spoken replies + startup briefing
    "proactive": ("JARVIS_PROACTIVE", False),
    "vault_remote": ("JARVIS_VAULT_REMOTE", False),
    "vault_token": ("JARVIS_VAULT_TOKEN", True),
    "whatsapp_qr": ("JARVIS_WHATSAPP_QR", False),
    "github_token": ("JARVIS_GITHUB_TOKEN", True),
    "mcp_name": ("JARVIS_MCP_NAME", False),
    "mcp_url": ("JARVIS_MCP_URL", False),
    "mcp_token": ("JARVIS_MCP_TOKEN", True),
    "mcp_servers": ("JARVIS_MCP_SERVERS", False),
    "github_client_id": ("JARVIS_GITHUB_CLIENT_ID", False),
    "github_login": ("JARVIS_GITHUB_LOGIN", False),
    "google_client_id": ("JARVIS_GOOGLE_CLIENT_ID", False),
    "google_client_secret": ("JARVIS_GOOGLE_CLIENT_SECRET", True),
    "gmail_refresh_token": ("JARVIS_GMAIL_REFRESH_TOKEN", True),
}


class Settings:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self._cache: tuple[float, dict] | None = None

    def _load(self) -> dict:
        # Cache by mtime: status_list() calls get() dozens of times per
        # Connectors click; re-reading+parsing the file each time (disk
        # near-full on Zen's PC) stalled the panel. External edits are
        # still picked up via mtime.
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            mtime = -1.0
        if self._cache and self._cache[0] == mtime:
            return dict(self._cache[1])
        data = self._load_uncached()
        self._cache = (mtime, dict(data))
        return data

    def _load_uncached(self) -> dict:
        for candidate in (self.path, self.path.with_suffix(".json.bak")):
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                continue
        return {}

    def migrate(self, legacy_paths=()) -> list[str]:
        """Merge old settings files + legacy .env names + free defaults.

        Existing saved values always win; anything Zen set before is kept.
        Returns keys filled in. Safe to call on every start.
        """
        with self.lock:
            data = self._load()
            for legacy in legacy_paths:
                try:
                    old = json.loads(Path(legacy).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(old, dict):
                    for k, v in old.items():
                        if v not in (None, "") and data.get(k) in (None, ""):
                            data[k] = v
            migrated = connector_setup.migrate(data)
            changed = [k for k, v in migrated.items() if data.get(k) != v]
            if changed or not self.path.exists():
                self._save(migrated)
            return changed

    def _save(self, data: dict) -> None:
        """Atomic save with backup, so a crash never wipes saved settings."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                self.path.with_suffix(".json.bak").write_bytes(self.path.read_bytes())
            except OSError:
                pass
        tmp = self.path.with_suffix(".json.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        self._cache = None

    def get(self, key: str, default: str = "") -> str:
        value = self._load().get(key)
        if value in (None, ""):
            value = os.getenv(FIELDS[key][0], "")
        return str(value).strip() if value not in (None, "") else default

    def update(self, values: dict) -> list[str]:
        """Save known keys. An empty value for a secret keeps the old one; use clear:<key> style via explicit None to delete."""
        changed = []
        with self.lock:
            data = self._load()
            for key, value in values.items():
                if key not in FIELDS:
                    continue
                if value is None:
                    if data.pop(key, None) is not None:
                        changed.append(key)
                    continue
                value = str(value).strip()
                if value == "" and FIELDS[key][1]:
                    continue
                if data.get(key) != value:
                    data[key] = value
                    changed.append(key)
            self._save(data)
        return changed

    def public(self) -> dict:
        """Settings for the web page: secrets are reported as set/not set, never returned."""
        out = {}
        for key, (_, secret) in FIELDS.items():
            value = self.get(key)
            out[key] = {"secret": True, "set": bool(value)} if secret else {"secret": False, "value": value}
        return out
