"""Live status for every connector (email, calendar, GitHub, WhatsApp, MCP, memory). Status comes from real checks."""
import threading
import time
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import github_tools
import integrations
import mcp_client

RECHECK_SECONDS = 600

# id -> (display name, settings keys that must all be set, what it does)
DEFINITIONS = {
    "email": ("Email (IMAP)", ["imap_host", "imap_user", "imap_password"],
              "Read-only inbox. Works with Gmail (app password), Outlook and any IMAP mailbox."),
    "calendar": ("Calendar (iCal link)", ["ics_url"], "Read-only schedule from your calendar's private iCal link."),
    "google": ("Google Workspace", [], "Gmail through an app password and Google Calendar through its iCal link. "
               "Drive and Docs aren't supported yet."),
    "github": ("GitHub", ["github_token"], "Read-only: your repositories, open pull requests and issues."),
    "whatsapp": ("WhatsApp", ["whatsapp_owner", "whatsapp_token", "whatsapp_phone_id", "whatsapp_app_secret",
                              "whatsapp_verify_token"], "Command Jarvis and get updates from your WhatsApp number."),
    "mcp": ("Remote MCP server", ["mcp_url"], "Any MCP server: Jarvis lists its tools and can call them."),
    "memory": ("Memory vault", [], "Linked notes you can open in Obsidian, optionally backed up to a private git repo."),
}

whatsapp_qr = None  # set by the server: the QR-linked WhatsApp (wa_link.WhatsAppLink)
_results: dict[str, dict] = {}
_lock = threading.Lock()


def _configured(settings, cid: str) -> bool:
    if cid == "google":
        return bool(settings.get("ics_url") or "gmail" in settings.get("imap_host").lower() and settings.get("imap_password"))
    if cid == "memory":
        return True
    if cid == "whatsapp" and whatsapp_qr is not None and whatsapp_qr.state not in ("off", "unavailable"):
        return True
    return all(settings.get(k) for k in DEFINITIONS[cid][1])


def status_list(settings) -> list[dict]:
    out = []
    for cid, (name, _, notes) in DEFINITIONS.items():
        if cid == "mcp" and settings.get("mcp_name"):
            name = settings.get("mcp_name")
        result = _results.get(cid)
        if not _configured(settings, cid):
            state, detail = "not_configured", "Add the details on the Settings page."
        elif result:
            state, detail = ("connected" if result["ok"] else "error"), result["detail"]
        else:
            state, detail = "configured", "Saved. Press Test to check it."
        out.append({"id": cid, "name": name, "status": state, "notes": notes, "detail": detail,
                    "checked_at": result["at"] if result else None})
    return out


def _check(settings, cid: str, vault=None) -> str:
    """Run the real check; returns a detail line or raises."""
    if cid == "email":
        items = integrations.fetch_unread(settings.get("imap_host"), int(settings.get("imap_port", "993") or 993),
                                          settings.get("imap_user"), settings.get("imap_password"))
        return f"Signed in. {len(items)} unread message(s)."
    if cid == "calendar":
        tz = ZoneInfo(settings.get("timezone", "UTC") or "UTC")
        start, end, _ = integrations.window_for("week", tz)
        events = integrations.events_between(integrations.fetch_ics(settings.get("ics_url")), start, end, tz)
        return f"Calendar read. {len(events)} event(s) in the next 7 days."
    if cid == "google":
        parts = []
        if settings.get("imap_password") and "gmail" in settings.get("imap_host").lower():
            parts.append("Gmail: " + _check(settings, "email"))
        if settings.get("ics_url"):
            parts.append("Calendar: " + _check(settings, "calendar"))
        if not parts:
            raise RuntimeError("Set the Gmail host (imap.gmail.com) with an app password, or a calendar link.")
        return " ".join(parts)
    if cid == "github":
        return f"Signed in as {github_tools.whoami(settings.get('github_token'))}."
    if cid == "whatsapp" and whatsapp_qr is not None and whatsapp_qr.state not in ("off", "unavailable"):
        if not whatsapp_qr.connected:
            raise RuntimeError("Not linked yet. Scan the QR code on the Settings page.")
        return f"Linked by QR as +{whatsapp_qr.number}."
    if cid == "whatsapp":
        req = urllib.request.Request(
            f"https://graph.facebook.com/v21.0/{settings.get('whatsapp_phone_id')}?fields=display_phone_number",
            headers={"Authorization": f"Bearer {settings.get('whatsapp_token')}"})
        import json
        with urllib.request.urlopen(req, timeout=20) as resp:
            number = json.loads(resp.read()).get("display_phone_number", "?")
        return f"Token valid. Business number {number}."
    if cid == "mcp":
        tools = mcp_client.McpClient(settings.get("mcp_url"), settings.get("mcp_token")).list_tools()
        return f"Connected. {len(tools)} tool(s): " + ", ".join(t["name"] for t in tools[:6])
    if cid == "memory":
        if vault is None:
            return "Local notes ready."
        remote = settings.get("vault_remote")
        return f"Local notes ready. {'Backup repo set.' if remote else 'No backup repo set.'}"
    raise KeyError(cid)


def test(settings, cid: str, vault=None) -> dict:
    """Check one connector for real and remember the result."""
    if cid not in DEFINITIONS:
        raise KeyError(cid)
    if not _configured(settings, cid):
        return next(s for s in status_list(settings) if s["id"] == cid)
    try:
        result = {"ok": True, "detail": _check(settings, cid, vault)}
    except Exception as e:
        result = {"ok": False, "detail": f"{type(e).__name__}: {str(e)[:160]}"}
    result["at"] = datetime.now(timezone.utc).isoformat()
    with _lock:
        _results[cid] = result
    return next(s for s in status_list(settings) if s["id"] == cid)


def recheck_loop(settings, vault=None) -> None:
    time.sleep(20)
    while True:
        for cid in DEFINITIONS:
            if _configured(settings, cid):
                try:
                    test(settings, cid, vault)
                except Exception:
                    pass
        time.sleep(RECHECK_SECONDS)
