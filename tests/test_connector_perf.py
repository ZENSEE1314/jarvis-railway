"""Connector panel performance (Zen: "a little late, click Connector stuck").

Contract: cached status is instant, every real check is capped at ~2.5s,
checks run in parallel, background refresh is debounced/single-flight,
and the panel renders before any network answer.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import connectors  # noqa: E402

HTML = (ROOT / "desktop.html").read_text(encoding="utf-8")
DESKTOP = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")


class FakeSettings:
    def __init__(self, **kw):
        self._d = {"timezone": "Asia/Jakarta", "imap_host": "imap.gmail.com",
                   "imap_port": "993", "whatsapp_qr": "off", **kw}

    def get(self, key, default=""):
        return self._d.get(key, default)


_saved = {}


def _reset() -> None:
    # Snapshot shared module state: other test files import server at
    # collection time and expect connectors.whatsapp_qr to stay wired.
    _saved["whatsapp_qr"] = connectors.whatsapp_qr
    with connectors._lock:
        _saved["results"] = dict(connectors._results)
        connectors._results.clear()
        connectors._checking.clear()
    with connectors._refresh_lock:
        connectors._refresh_running = False
        connectors._last_refresh_at = 0.0
    connectors.whatsapp_qr = None


def _restore() -> None:
    connectors.whatsapp_qr = _saved.get("whatsapp_qr")
    with connectors._lock:
        connectors._results.clear()
        connectors._results.update(_saved.get("results", {}))
        connectors._checking.clear()


def test_status_list_is_cache_only_and_instant(monkeypatch=None):
    _reset()
    st = FakeSettings(github_token="x", imap_user="me@x", imap_password="pw")
    started = time.monotonic()
    rows = connectors.status_list(st)
    assert time.monotonic() - started < 0.5
    assert {r["id"] for r in rows} >= {"email", "github", "whatsapp", "mcp", "memory"}
    assert all("checking" in r and "stale" in r for r in rows)

    _restore()

def test_slow_connector_is_capped_and_keeps_good_cache():
    _reset()
    st = FakeSettings(github_token="x")
    connectors._results["github"] = {"ok": True, "detail": "Signed in as zen.",
                                     "at": "t", "ts": time.time()}
    orig = connectors.github_tools.whoami
    connectors.github_tools.whoami = lambda token, timeout=0: time.sleep(10) or "late"
    try:
        started = time.monotonic()
        entry = connectors.test(st, "github", timeout=0.3)
        assert time.monotonic() - started < 2.0          # capped, not 10s
        assert entry["status"] == "connected"             # good cache kept
        assert entry["detail"] == "Signed in as zen."
    finally:
        connectors.github_tools.whoami = orig

    _restore()

def test_refresh_all_runs_checks_in_parallel():
    _reset()
    st = FakeSettings(github_token="x", imap_user="me@x", imap_password="pw",
                      ics_url="https://example.com/cal.ics", mcp_servers="[]")
    orig_check = connectors._check

    def slow(settings, cid, vault=None):
        time.sleep(0.6)
        return f"{cid} ok"

    connectors._check = slow
    try:
        started = time.monotonic()
        rows = connectors.refresh_all(st)
        elapsed = time.monotonic() - started
    finally:
        connectors._check = orig_check
    # email+calendar+github+memory in parallel: ~0.6s, not ~2.4s sequential
    assert elapsed < 1.5, elapsed
    by_id = {r["id"]: r for r in rows}
    assert by_id["github"]["status"] == "connected"
    assert by_id["email"]["status"] == "connected"

    _restore()

def test_refresh_async_is_debounced_single_flight():
    _reset()
    st = FakeSettings(github_token="x", mcp_servers="[]")
    gate = threading.Event()
    calls = []
    orig = connectors.refresh_all

    def blocking(settings, vault=None):
        calls.append(1)
        gate.wait(5)
        return []

    connectors.refresh_all = blocking
    try:
        assert connectors.refresh_async(st) is True
        assert connectors.refresh_async(st) is False       # already running
        assert connectors.refresh_async(st, force=True) is False
        gate.set()
        for _ in range(50):
            if not connectors._refresh_running:
                break
            time.sleep(0.05)
        assert connectors.refresh_async(st) is False       # debounce window
        assert len(calls) == 1
    finally:
        gate.set()
        connectors.refresh_all = orig

    _restore()

def test_panel_renders_instantly_and_never_reopens_after_test():
    # Drawer opens + skeleton/cached rows render before any fetch resolves.
    assert "$('drawer').classList.add('open');" in HTML
    assert "renderConnectors(connectorCache)" in HTML
    assert "skeleton(" in HTML
    assert "AbortController" in HTML                       # every panel fetch times out
    assert "dashBusy" in HTML                              # dashboard poll cannot pile up
    test_fn = HTML.split("async function testConnector")[1].split("async function saveSettings")[0]
    assert "openPanel" not in test_fn                      # row updates in place
    assert "row.outerHTML=connectorRow(d)" in test_fn
    # MARK XXXIX + tasks-left layout preserved, one JARVIS.bat only.
    assert "MARK XXXIX" in HTML and 'id="tasks"' in HTML
    assert HTML.index('id="tasks"') < HTML.index('class="center"')
    assert [p.name for p in ROOT.glob("*.bat")] == ["JARVIS.bat"]


def test_server_endpoints_are_cached_and_background():
    assert "refresh_async" in DESKTOP
    assert '"/api/connectors/refresh"' in DESKTOP
    assert 'timeout=3' in DESKTOP                          # Railway dashboard/health cap
    assert connectors.CHECK_TIMEOUT_SECONDS <= 3.0
