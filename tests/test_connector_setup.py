"""WhatsApp QR + saved settings + MCP presets (Zen 2026-12-31)."""
import json
from pathlib import Path

import connector_setup
from settings_store import Settings

ROOT = Path(__file__).resolve().parent.parent


def test_migrate_keeps_existing_and_fills_free_defaults():
    out = connector_setup.migrate(
        {"github_token": "keep-me", "timezone": "UTC"},
        env={"GITHUB_TOKEN": "old", "IMAP_USER": "zen@example.com"})
    assert out["github_token"] == "keep-me"
    assert out["timezone"] == "UTC"
    assert out["imap_user"] == "zen@example.com"
    assert out["whatsapp_qr"] == "on"
    ids = [s["id"] for s in json.loads(out["mcp_servers"])]
    assert ids == ["context7", "deepwiki", "github"]


def test_settings_persist_migrate_and_backup(tmp_path):
    path = tmp_path / "settings.json"
    legacy = tmp_path / "old" / "settings.json"
    legacy.parent.mkdir()
    legacy.write_text(json.dumps({"github_token": "saved-before"}))
    st = Settings(path)
    st.migrate([legacy])
    assert st.get("github_token") == "saved-before"
    assert st.get("mcp_url").startswith("https://mcp.context7.com")
    st.update({"imap_user": "zen@example.com"})
    assert Settings(path).get("imap_user") == "zen@example.com"
    assert Settings(path).get("github_token") == "saved-before"
    assert path.with_suffix(".json.bak").exists()
    assert "saved-before" not in json.dumps(st.public())


def test_mcp_servers_presets_and_legacy_custom():
    class S:
        def get(self, k, d=""):
            return {"mcp_servers": "", "mcp_url": "https://example.com/mcp",
                    "mcp_name": "Mine", "mcp_token": "t",
                    "github_token": "g"}.get(k, d)
    servers = connector_setup.mcp_servers(S())
    assert [s["id"] for s in servers] == ["custom", "context7", "deepwiki", "github"]
    assert servers[-1]["token"] == "g"


def test_desktop_whatsapp_qr_wired_and_setup_preserves_bridge():
    desktop = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")
    html = (ROOT / "desktop.html").read_text(encoding="utf-8")
    setup = (ROOT / "jarvis_setup.py").read_text(encoding="utf-8")
    assert "attach_whatsapp" in desktop and "/api/whatsapp/link" in desktop
    assert "/internal/whatsapp/event" in desktop
    assert "loadWhatsApp" in html and "Link by QR" in html
    assert "whatsapp_token" not in html
    assert '"wa_auth"' in setup and "ensure_whatsapp_bridge" in setup
