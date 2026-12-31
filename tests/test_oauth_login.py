import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import oauth_login
from settings_store import Settings

def make(tmp):
    s = Settings(tmp / "settings.json"); s.migrate(); return s

def test_github_reuses_saved_token(tmp_path, monkeypatch):
    s = make(tmp_path); s.update({"github_token": "tok123"})
    monkeypatch.setattr(oauth_login, "_get_json", lambda u, t, **kw: {"login": "zen"})
    r = oauth_login.github_start(s)
    assert r["state"] == "connected" and r["login"] == "zen"
    assert "tok123" not in str(r)

def test_github_reuses_gh_cli(tmp_path, monkeypatch):
    s = make(tmp_path)
    monkeypatch.setattr(oauth_login, "_gh_cli_token", lambda: "ghtok")
    monkeypatch.setattr(oauth_login, "_get_json", lambda u, t, **kw: {"login": "zen"})
    assert oauth_login.github_start(s)["state"] == "connected"
    assert s.get("github_token") == "ghtok"

def test_github_no_login_gives_token_page(tmp_path, monkeypatch):
    s = make(tmp_path)
    monkeypatch.setattr(oauth_login, "_gh_cli_token", lambda: "")
    r = oauth_login.github_start(s)
    assert r["state"] == "needs_token" and "github.com/settings/tokens" in r["url"]

def test_gmail_reuses_saved(tmp_path):
    s = make(tmp_path); s.update({"imap_user": "z@gmail.com", "imap_password": "apppw"})
    assert oauth_login.gmail_start(s, "http://127.0.0.1/cb")["state"] == "connected"

def test_gmail_oauth_url_and_callback(tmp_path, monkeypatch):
    s = make(tmp_path)
    s.update({"google_client_id": "cid", "google_client_secret": "sec"})
    r = oauth_login.gmail_start(s, "http://127.0.0.1:8765/oauth/gmail/callback")
    assert r["state"] == "waiting" and "accounts.google.com" in r["url"]
    monkeypatch.setattr(oauth_login, "_post", lambda u, d, h=None: {"refresh_token": "rt", "access_token": "at"})
    monkeypatch.setattr(oauth_login, "_get_json", lambda u, t: {"email": "z@gmail.com"})
    r = oauth_login.gmail_callback(s, "code", "http://127.0.0.1:8765/oauth/gmail/callback")
    assert r["state"] == "connected" and s.get("gmail_refresh_token") == "rt"
    assert s.get("imap_user") == "z@gmail.com" and "rt" not in str(r)
