"""Zen: click Connectors jammed, panel never opened.

Static guards: fetches deferred past first paint, orb paused under the
drawer, poll only while checking, unchanged rows not re-rendered,
settings file cached by mtime, not_configured rows never stale-poll.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
HTML = (ROOT / "desktop.html").read_text(encoding="utf-8")
CONNECTORS = (ROOT / "connectors.py").read_text(encoding="utf-8")
SETTINGS = (ROOT / "settings_store.py").read_text(encoding="utf-8")


def test_connector_fetches_deferred_past_paint():
    assert "setTimeout(()=>{if(seq===panelSeq&&panelName==='connectors')" in HTML
    assert "refreshConnectors(seq,0);loadWhatsApp(seq);" not in HTML


def test_orb_pauses_while_drawer_open():
    assert "drawerOpen" in HTML
    assert "resizing||drawerOpen" in HTML


def test_poll_only_while_checking_and_no_unchanged_rerender():
    assert "const busy=next.some(c=>c.checking);" in HTML
    assert "c.checking||c.stale" not in HTML
    assert "json!==connectorJson" in HTML


def test_not_configured_never_stale():
    assert 'state!="not_configured"' in CONNECTORS


def test_settings_cached_by_mtime():
    assert "_load_uncached" in SETTINGS
    assert "self._cache = None" in SETTINGS
