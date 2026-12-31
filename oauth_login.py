"""One-click account linking for Jarvis (GitHub + Gmail).

Muse's connected credentials cannot be transferred to Jarvis, so Jarvis
links the same accounts itself, on Zen's PC only:
- Reuse first: a token already saved in Jarvis settings, or the GitHub CLI
  login already on this PC (`gh auth token`), is reused automatically.
- GitHub: OAuth device flow when JARVIS_GITHUB_CLIENT_ID is set (Zen clicks
  Link, types the short code at github.com/login/device, done). Without a
  client id, opens GitHub's token page prefilled; paste once in Settings.
- Gmail: Google OAuth (installed-app, localhost callback) when
  JARVIS_GOOGLE_CLIENT_ID/SECRET are set; refresh token saved locally,
  IMAP reads via XOAUTH2. Without them, opens Google App Passwords;
  paste once in Settings. Either way it is saved and reused forever.

Tokens are only ever saved into Jarvis settings (mode 600) on this PC and
never returned by any status call.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request

_state: dict[str, dict] = {"github": {"state": "idle"}, "gmail": {"state": "idle"}}
_lock = threading.Lock()


def _set(service: str, **kw) -> dict:
    with _lock:
        _state[service] = kw
        return dict(kw)


def status(service: str) -> dict:
    with _lock:
        return dict(_state.get(service, {"state": "idle"}))


def _post(url: str, data: dict, headers: dict | None = None, timeout: float = 20) -> dict:
    req = urllib.request.Request(
        url, data=urllib.parse.urlencode(data).encode(),
        headers={"Accept": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def _get_json(url: str, token: str, timeout: float = 20) -> dict:
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


# ---- GitHub ---------------------------------------------------------------

def _gh_cli_token() -> str:
    exe = shutil.which("gh")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "auth", "token"], capture_output=True,
                             text=True, timeout=3)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def github_start(settings) -> dict:
    """Link GitHub: reuse saved/gh token, else device flow, else token page."""
    token = settings.get("github_token") or _gh_cli_token()
    if token:
        if not settings.get("github_token"):
            settings.update({"github_token": token})
        try:
            login = _get_json("https://api.github.com/user", token, timeout=3).get("login", "")
        except Exception:
            login = settings.get("github_login")
        if login:
            settings.update({"github_login": login})
        return _set("github", state="connected", login=login,
                    detail=f"GitHub linked as {login or 'saved account'}. GitHub MCP uses it too.")
    client_id = settings.get("github_client_id")
    if client_id:
        try:
            d = _post("https://github.com/login/device/code",
                      {"client_id": client_id, "scope": "repo read:user"})
        except Exception as exc:
            return _set("github", state="error", detail=f"Device flow failed: {exc}")
        threading.Thread(target=_github_poll, args=(settings, client_id, d),
                         daemon=True).start()
        return _set("github", state="waiting", user_code=d.get("user_code", ""),
                    url=d.get("verification_uri", "https://github.com/login/device"),
                    detail="Open the link, type the code, approve. Jarvis finishes by itself.")
    return _set("github", state="needs_token",
                url="https://github.com/settings/tokens/new?scopes=repo,read:user&description=Jarvis",
                detail="No GitHub login saved on this PC yet. Open the link, "
                       "Generate token, paste it once in Settings > GitHub token. "
                       "Saved after that; GitHub MCP uses it too.")


def _github_poll(settings, client_id: str, device: dict) -> None:
    interval = int(device.get("interval", 5))
    deadline = time.time() + int(device.get("expires_in", 900))
    while time.time() < deadline:
        time.sleep(interval)
        try:
            d = _post("https://github.com/login/oauth/access_token", {
                "client_id": client_id, "device_code": device["device_code"],
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
        except Exception:
            continue
        if d.get("access_token"):
            settings.update({"github_token": d["access_token"]})
            github_start(settings)
            return
        if d.get("error") == "slow_down":
            interval += 5
        elif d.get("error") not in ("authorization_pending", None):
            _set("github", state="error", detail=f"GitHub said: {d.get('error')}")
            return
    _set("github", state="error", detail="Code expired. Click Link GitHub again.")


# ---- Gmail ----------------------------------------------------------------

GMAIL_SCOPE = "https://mail.google.com/ openid email"


def gmail_start(settings, redirect_uri: str) -> dict:
    if settings.get("gmail_refresh_token"):
        return _set("gmail", state="connected",
                    detail=f"Gmail linked as {settings.get('imap_user') or 'saved account'}.")
    if settings.get("imap_password") and settings.get("imap_user"):
        return _set("gmail", state="connected",
                    detail=f"Gmail linked as {settings.get('imap_user')} (saved app password).")
    client_id = settings.get("google_client_id")
    if client_id and settings.get("google_client_secret"):
        url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
            "client_id": client_id, "redirect_uri": redirect_uri,
            "response_type": "code", "scope": GMAIL_SCOPE,
            "access_type": "offline", "prompt": "consent"})
        return _set("gmail", state="waiting", url=url,
                    detail="Open the link, pick your Google account, Allow. "
                           "Jarvis saves the login and reads Gmail by itself.")
    return _set("gmail", state="needs_app_password",
                url="https://myaccount.google.com/apppasswords",
                detail="No Gmail login saved on this PC yet. Open the link, "
                       "create an app password named Jarvis, paste it once in "
                       "Settings (Email user = your Gmail). Saved after that.")


def gmail_callback(settings, code: str, redirect_uri: str) -> dict:
    try:
        d = _post("https://oauth2.googleapis.com/token", {
            "code": code, "client_id": settings.get("google_client_id"),
            "client_secret": settings.get("google_client_secret"),
            "redirect_uri": redirect_uri, "grant_type": "authorization_code"})
        if not d.get("refresh_token"):
            raise RuntimeError(d.get("error_description") or "no refresh token returned")
        email_addr = ""
        if d.get("access_token"):
            email_addr = _get_json(
                "https://openidconnect.googleapis.com/v1/userinfo",
                d["access_token"]).get("email", "")
        settings.update({"gmail_refresh_token": d["refresh_token"],
                         "imap_host": "imap.gmail.com", "imap_port": "993",
                         **({"imap_user": email_addr} if email_addr else {})})
        return _set("gmail", state="connected",
                    detail=f"Gmail linked as {email_addr or 'your account'}.")
    except Exception as exc:
        return _set("gmail", state="error", detail=f"Gmail link failed: {exc}")


def gmail_access_token(settings, timeout: float = 20) -> str:
    """Fresh Gmail access token from the saved refresh token ('' if none)."""
    refresh = settings.get("gmail_refresh_token")
    if not refresh:
        return ""
    d = _post("https://oauth2.googleapis.com/token", {
        "refresh_token": refresh, "client_id": settings.get("google_client_id"),
        "client_secret": settings.get("google_client_secret"),
        "grant_type": "refresh_token"}, timeout=timeout)
    return d.get("access_token", "")
