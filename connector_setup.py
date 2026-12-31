"""Connector defaults + migration. Free presets, existing values always win.

Zen set things up before, then panels said "not configured": config lived in
.env / old settings.json under different key names, and MCP had one blank slot.
This module maps legacy names, fills free defaults, and lists MCP presets.
Secrets are only carried through, never returned by public helpers.
"""
import json
import os

# Free remote MCP presets (no key). GitHub MCP reuses the saved GitHub token.
MCP_PRESETS = [
    {"id": "context7", "name": "Context7 MCP (current docs)",
     "url": "https://mcp.context7.com/mcp", "token_key": "", "enabled": True},
    {"id": "deepwiki", "name": "DeepWiki MCP (repo docs)",
     "url": "https://mcp.deepwiki.com/mcp", "token_key": "", "enabled": True},
    {"id": "github", "name": "GitHub MCP",
     "url": "https://api.githubcopilot.com/mcp/", "token_key": "github_token",
     "enabled": True},
]

DEFAULTS = {
    "timezone": "Asia/Jakarta",
    "imap_host": "imap.gmail.com",
    "imap_port": "993",
    "whatsapp_qr": "on",
    "mcp_name": "Context7 MCP (current docs)",
    "mcp_url": "https://mcp.context7.com/mcp",
}

# settings key -> legacy env names Zen may already have set
LEGACY_ENV = {
    "github_token": ("JARVIS_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"),
    "mcp_url": ("JARVIS_MCP_URL", "MCP_URL"),
    "mcp_token": ("JARVIS_MCP_TOKEN", "MCP_TOKEN"),
    "mcp_name": ("JARVIS_MCP_NAME", "MCP_NAME"),
    "imap_host": ("JARVIS_IMAP_HOST", "IMAP_HOST", "GMAIL_IMAP_HOST"),
    "imap_port": ("JARVIS_IMAP_PORT", "IMAP_PORT"),
    "imap_user": ("JARVIS_IMAP_USER", "IMAP_USER", "GMAIL_USER", "EMAIL_USER"),
    "imap_password": ("JARVIS_IMAP_PASSWORD", "IMAP_PASSWORD", "GMAIL_APP_PASSWORD"),
    "ics_url": ("JARVIS_ICS_URL", "ICS_URL", "CALENDAR_ICS_URL"),
    "timezone": ("JARVIS_TIMEZONE", "TZ"),
    "whatsapp_owner": ("WHATSAPP_OWNER_NUMBER", "WHATSAPP_OWNER", "OWNER_WHATSAPP"),
    "whatsapp_qr": ("JARVIS_WHATSAPP_QR", "WHATSAPP_QR"),
}


def migrate(data: dict, env=None) -> dict:
    """Return data with legacy env + free defaults filled. Never overwrites."""
    env = os.environ if env is None else env
    out = dict(data or {})
    for key, names in LEGACY_ENV.items():
        if not str(out.get(key) or "").strip():
            for name in names:
                if str(env.get(name) or "").strip():
                    out[key] = str(env[name]).strip()
                    break
    for key, value in DEFAULTS.items():
        if not str(out.get(key) or "").strip():
            out[key] = value
    if not str(out.get("mcp_servers") or "").strip():
        out["mcp_servers"] = json.dumps(MCP_PRESETS)
    return out


def mcp_servers(settings) -> list[dict]:
    """Enabled MCP servers: saved list, else presets; legacy single URL kept."""
    raw = settings.get("mcp_servers") if hasattr(settings, "get") else ""
    try:
        servers = json.loads(raw) if raw else list(MCP_PRESETS)
    except ValueError:
        servers = list(MCP_PRESETS)
    if not isinstance(servers, list):
        servers = list(MCP_PRESETS)
    out, seen = [], set()
    legacy = settings.get("mcp_url") if hasattr(settings, "get") else ""
    if legacy and all(s.get("url") != legacy for s in servers if isinstance(s, dict)):
        servers = [{"id": "custom", "name": settings.get("mcp_name") or "Custom MCP",
                    "url": legacy, "token_key": "mcp_token", "enabled": True}] + servers
    for s in servers:
        if not isinstance(s, dict) or not s.get("url") or s.get("enabled") is False:
            continue
        sid = str(s.get("id") or s["url"])
        if sid in seen:
            continue
        seen.add(sid)
        token = ""
        if s.get("token_key") and hasattr(settings, "get"):
            token = settings.get(s["token_key"])
        out.append({"id": sid, "name": str(s.get("name") or sid),
                    "url": str(s["url"]), "token": token,
                    "needs_token": bool(s.get("token_key"))})
    return out
