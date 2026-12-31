"""Live status for every connector (email, calendar, GitHub, WhatsApp, MCP, memory).

Performance contract (Zen: "a little late, click Connector stuck"):
- status_list() is cache-only: no network, returns instantly.
- Real checks run in parallel in the background, each capped at
  CHECK_TIMEOUT_SECONDS, and only update the cache.
- refresh_async() is debounced, so clicking Connectors repeatedly (or the
  dashboard poll) can never stack up duplicate network checks.
"""
from __future__ import annotations

import concurrent.futures
import threading
import time
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import github_tools
import integrations
import connector_setup
import mcp_client
import oauth_login

RECHECK_SECONDS = 600
CHECK_TIMEOUT_SECONDS = 2.5     # per-connector cap: a slow service never stalls the panel
CACHE_TTL_SECONDS = 60          # cached result shown instantly; older = stale, refreshed behind
REFRESH_DEBOUNCE_SECONDS = 15   # min gap between background refresh rounds

# id -> (display name, settings keys that must all be set, what it does)
DEFINITIONS = {
    "email": ("Email (Gmail/IMAP)", [],
              "Read-only inbox. Click Link Gmail in Connectors; saved login is reused."),
    "calendar": ("Calendar (iCal link)", ["ics_url"], "Read-only schedule from your calendar's private iCal link."),
    "google": ("Google Workspace", [], "Gmail through an app password and Google Calendar through its iCal link. "
               "Drive and Docs aren't supported yet."),
    "github": ("GitHub", ["github_token"], "Read-only: your repositories, open pull requests and issues."),
    "whatsapp": ("WhatsApp (QR link)", [], "Scan the QR in Connectors with your phone. No token needed."),
    "mcp": ("MCP servers", [], "Free presets set up for you: Context7, DeepWiki, GitHub (saved token)."),
    "memory": ("Memory vault", [], "Linked notes you can open in Obsidian, optionally backed up to a private git repo."),
}

whatsapp_qr = None  # set by the server: the QR-linked WhatsApp (wa_link.WhatsAppLink)
_results: dict[str, dict] = {}
_checking: set[str] = set()
_lock = threading.Lock()
_refresh_lock = threading.Lock()
_last_refresh_at = 0.0
_refresh_running = False


def _configured(settings, cid: str) -> bool:
    if cid == "email":
        return bool(settings.get("gmail_refresh_token") or
                    (settings.get("imap_host") and settings.get("imap_user") and settings.get("imap_password")))
    if cid == "google":
        return bool(settings.get("ics_url") or "gmail" in settings.get("imap_host").lower() and settings.get("imap_password"))
    if cid == "memory":
        return True
    if cid == "whatsapp":
        return whatsapp_qr is not None or settings.get("whatsapp_qr").lower() in ("1", "true", "on", "yes")
    if cid == "mcp":
        return bool(connector_setup.mcp_servers(settings))
    return all(settings.get(k) for k in DEFINITIONS[cid][1])


def _is_stale(result: dict | None) -> bool:
    if not result:
        return True
    return time.time() - float(result.get("ts", 0)) > CACHE_TTL_SECONDS


def status_list(settings) -> list[dict]:
    """Cached status only — never touches the network, safe on every click."""
    out = []
    for cid, (name, _, notes) in DEFINITIONS.items():
        if cid == "mcp" and settings.get("mcp_name"):
            name = settings.get("mcp_name")
        with _lock:
            result = dict(_results[cid]) if cid in _results else None
            checking = cid in _checking
        if not _configured(settings, cid):
            state, detail = "not_configured", "Add the details on the Settings page."
        elif result:
            state, detail = ("connected" if result["ok"] else "error"), result["detail"]
        else:
            state, detail = "configured", "Saved. Checking in the background…" if checking else "Saved. Press Test to check it."
        if cid == "whatsapp" and whatsapp_qr is not None:
            detail = whatsapp_qr.detail or detail
            if whatsapp_qr.connected:
                state = "connected"
            elif whatsapp_qr.state == "qr":
                state, detail = "configured", "QR ready in Connectors - scan it with WhatsApp."
            elif whatsapp_qr.state == "unavailable":
                state, detail = "error", whatsapp_qr.detail
        out.append({"id": cid, "name": name, "status": state, "notes": notes, "detail": detail,
                    "checked_at": result["at"] if result else None,
                    "checking": checking, "stale": _is_stale(result) and state!="not_configured"})
    for server in connector_setup.mcp_servers(settings):
        cid = "mcp:" + server["id"]
        with _lock:
            result = dict(_results[cid]) if cid in _results else None
            checking = cid in _checking
        if server["needs_token"] and not server["token"]:
            state, detail = "not_configured", "Needs its token saved in Settings."
        elif result:
            state, detail = ("connected" if result["ok"] else "error"), result["detail"]
        else:
            state, detail = "configured", "Set up. Press Test to check it."
        out.append({"id": cid, "name": server["name"], "status": state,
                    "notes": server["url"], "detail": detail,
                    "checked_at": result["at"] if result else None,
                    "checking": checking, "stale": _is_stale(result) and state!="not_configured"})
    return out


def _check(settings, cid: str, vault=None) -> str:
    """Run the real check; returns a detail line or raises."""
    if cid == "email":
        if settings.get("gmail_refresh_token"):
            items = integrations.fetch_unread_oauth(
                settings.get("imap_user"),
                oauth_login.gmail_access_token(settings, timeout=CHECK_TIMEOUT_SECONDS),
                timeout=CHECK_TIMEOUT_SECONDS)
        else:
            items = integrations.fetch_unread(settings.get("imap_host"), int(settings.get("imap_port", "993") or 993),
                                              settings.get("imap_user"), settings.get("imap_password"),
                                              timeout=CHECK_TIMEOUT_SECONDS)
        return f"Signed in. {len(items)} unread message(s)."
    if cid == "calendar":
        tz = ZoneInfo(settings.get("timezone", "UTC") or "UTC")
        start, end, _ = integrations.window_for("week", tz)
        events = integrations.events_between(integrations.fetch_ics(settings.get("ics_url"), timeout=CHECK_TIMEOUT_SECONDS), start, end, tz)
        return f"Calendar read. {len(events)} event(s) in the next 7 days."
    if cid == "google":
        jobs = {}
        if settings.get("imap_password") and "gmail" in settings.get("imap_host").lower():
            jobs["Gmail"] = "email"
        if settings.get("ics_url"):
            jobs["Calendar"] = "calendar"
        if not jobs:
            raise RuntimeError("Set the Gmail host (imap.gmail.com) with an app password, or a calendar link.")
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {label: pool.submit(_check, settings, sub, vault)
                       for label, sub in jobs.items()}
            return " ".join(f"{label}: {fut.result(timeout=CHECK_TIMEOUT_SECONDS)}"
                            for label, fut in futures.items())
    if cid == "github":
        return f"Signed in as {github_tools.whoami(settings.get('github_token'), timeout=CHECK_TIMEOUT_SECONDS)}."
    if cid == "whatsapp" and whatsapp_qr is not None and whatsapp_qr.state not in ("off", "unavailable"):
        if not whatsapp_qr.connected:
            raise RuntimeError("Not linked yet. Scan the QR code on the Settings page.")
        return f"Linked by QR as +{whatsapp_qr.number}."
    if cid == "whatsapp":
        req = urllib.request.Request(
            f"https://graph.facebook.com/v21.0/{settings.get('whatsapp_phone_id')}?fields=display_phone_number",
            headers={"Authorization": f"Bearer {settings.get('whatsapp_token')}"})
        import json
        with urllib.request.urlopen(req, timeout=CHECK_TIMEOUT_SECONDS) as resp:
            number = json.loads(resp.read()).get("display_phone_number", "?")
        return f"Token valid. Business number {number}."
    if cid == "mcp" or cid.startswith("mcp:"):
        servers = connector_setup.mcp_servers(settings)
        if cid.startswith("mcp:"):
            servers = [x for x in servers if x["id"] == cid[4:]]
        if not servers:
            raise RuntimeError("No MCP server set up.")
        def one(server: dict) -> str:
            if server["needs_token"] and not server["token"]:
                return server["name"] + ": token not saved yet"
            tools = mcp_client.McpClient(server["url"], server["token"],
                                         timeout=CHECK_TIMEOUT_SECONDS).list_tools()
            return (f"{server['name']}: {len(tools)} tool(s): "
                    + ", ".join(t["name"] for t in tools[:6]))

        # All MCP servers at once, not one-after-another.
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(servers))) as pool:
            futures = {pool.submit(one, srv): srv for srv in servers}
            lines, failures = [], []
            for fut, srv in futures.items():
                try:
                    lines.append(fut.result(timeout=CHECK_TIMEOUT_SECONDS))
                except concurrent.futures.TimeoutError:
                    failures.append(f"{srv['name']}: timed out after {CHECK_TIMEOUT_SECONDS:g}s")
                except Exception as exc:
                    failures.append(f"{srv['name']}: {type(exc).__name__}: {str(exc)[:100]}")
        if failures and not lines:
            raise RuntimeError(" | ".join(failures))
        return " | ".join(lines + failures)
    if cid == "memory":
        if vault is None:
            return "Local notes ready."
        remote = settings.get("vault_remote")
        return f"Local notes ready. {'Backup repo set.' if remote else 'No backup repo set.'}"
    raise KeyError(cid)


def test(settings, cid: str, vault=None,
         timeout: float = CHECK_TIMEOUT_SECONDS) -> dict:
    """Check one connector for real (capped at `timeout`) and cache the result.

    The cap is enforced even if the underlying socket ignores its own
    timeout, so a Test click always answers within ~2.5s.
    """
    if cid not in DEFINITIONS and not cid.startswith("mcp:"):
        raise KeyError(cid)
    if not _configured(settings, cid):
        return next(s for s in status_list(settings) if s["id"] == cid)
    with _lock:
        _checking.add(cid)
    try:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            detail = pool.submit(_check, settings, cid, vault).result(timeout=timeout)
            result = {"ok": True, "detail": detail}
        except concurrent.futures.TimeoutError:
            result = {"ok": False, "timeout": True,
                      "detail": f"Timed out after {timeout:g}s — service slow or offline. "
                                "Cached status kept; it rechecks in the background."}
        except Exception as e:
            result = {"ok": False, "detail": f"{type(e).__name__}: {str(e)[:160]}"}
        finally:
            pool.shutdown(wait=False)
    finally:
        with _lock:
            _checking.discard(cid)
    result["at"] = datetime.now(timezone.utc).isoformat()
    result["ts"] = time.time()
    with _lock:
        # A timeout must not erase a previously good result; a real
        # error (auth failed etc.) always replaces it.
        previous = _results.get(cid)
        if result["ok"] or not result.get("timeout") or not (previous and previous.get("ok")):
            _results[cid] = result
        elif previous:
            previous["ts"] = time.time()  # keep good detail, stop re-hammering
    return next(s for s in status_list(settings) if s["id"] == cid)


def refresh_all(settings, vault=None) -> list[dict]:
    """Check every configured connector in parallel; returns cached list."""
    ids = [cid for cid in DEFINITIONS if _configured(settings, cid)]
    ids += ["mcp:" + srv["id"] for srv in connector_setup.mcp_servers(settings)
            if not (srv["needs_token"] and not srv["token"])]
    # "google"/"mcp" aggregates duplicate email/calendar/per-server checks;
    # the per-item rows are what the panel shows, so skip aggregates here.
    ids = [cid for cid in ids if cid not in ("google", "mcp")]
    if ids:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(ids))) as pool:
            list(pool.map(lambda cid: _safe_test(settings, cid, vault), ids))
    return status_list(settings)


def _safe_test(settings, cid: str, vault=None) -> None:
    try:
        test(settings, cid, vault)
    except Exception:
        pass


def refresh_async(settings, vault=None, force: bool = False) -> bool:
    """Kick a background refresh; debounced. Returns True if one started.

    Safe to call on every Connectors click / dashboard poll: at most one
    round runs at a time and rounds start at most every
    REFRESH_DEBOUNCE_SECONDS (unless force, still single-flight).
    """
    global _last_refresh_at, _refresh_running
    now = time.monotonic()
    with _refresh_lock:
        if _refresh_running:
            return False
        if not force and now - _last_refresh_at < REFRESH_DEBOUNCE_SECONDS:
            return False
        _refresh_running = True
        _last_refresh_at = now

    def run() -> None:
        global _refresh_running
        try:
            refresh_all(settings, vault)
        except Exception:
            pass
        finally:
            with _refresh_lock:
                _refresh_running = False

    threading.Thread(target=run, daemon=True, name="connector-refresh").start()
    return True


def cache_snapshot() -> dict:
    """Non-secret cache state for tests/diagnostics."""
    with _lock:
        return {"cached": sorted(_results), "checking": sorted(_checking)}


def recheck_loop(settings, vault=None) -> None:
    time.sleep(3)  # warm the cache soon after boot, in parallel, off the UI path
    while True:
        try:
            refresh_all(settings, vault)
        except Exception:
            pass
        time.sleep(RECHECK_SECONDS)
