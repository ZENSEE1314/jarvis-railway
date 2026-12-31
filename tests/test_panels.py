"""Toolbar buttons open panels to see/set things; they must never send a
chat command or read anything aloud (Zen, 2026-12-31)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "desktop.html").read_text(encoding="utf-8")
DESKTOP = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")


def test_every_toolbar_button_opens_a_panel():
    for name in ("connectors", "email", "dashboard", "settings", "float", "restart"):
        assert f"openPanel('{name}')" in HTML, name


def test_buttons_never_chat_or_speak():
    assert "quick(" not in HTML
    toolbar = HTML.split('<nav class="toolbar">')[1].split("</nav>")[0]
    assert "sendText" not in toolbar and "speak" not in toolbar
    panel_js = HTML.split("async function openPanel")[1].split("function speak")[0]
    assert "sendText" not in panel_js and "speak(" not in panel_js


def test_panels_have_real_data_and_settings_form():
    for route in ("/api/connectors", "/api/email", "/api/settings"):
        assert route in HTML and route in DESKTOP, route
    assert "saveSettings" in HTML and "testConnector" in HTML
    assert "settings.public()" in DESKTOP  # secrets never returned
