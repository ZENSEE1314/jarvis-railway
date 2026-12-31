"""Window freeze / false-restart / dead-Connectors regression tests.

Zen, 2026-12-31: open Jarvis, click/drag to a nice view -> stuck,
window closes and reopens by itself, Connectors click does not open,
no startup greeting. Root causes pinned here so they cannot return:
1. Bridge-pairing overlay was full-screen z-index 9999, no close:
   swallowed every click (Connectors) while unpaired.
2. Orb reset canvas size on every resize event during a drag.
3. Mic SpeechRecognition auto-started and restart-looped in WebView2.
4. Greeting waited 1.5s + up to 9s briefing fetch before speaking.
5. Watchdog killed Jarvis at heartbeat age >45s after 60s, but the
   heartbeat thread only started late in run_native_window.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
HTML = (ROOT / "desktop.html").read_text(encoding="utf-8")
DESKTOP = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")
SETUP = (ROOT / "jarvis_setup.py").read_text(encoding="utf-8")


def test_pairing_card_never_blocks_clicks() -> None:
    assert "position:fixed;inset:0;z-index:9999" not in HTML
    assert "pointer-events:none" in HTML          # wrapper ignores clicks
    assert "pointer-events:auto" in HTML          # only the card itself
    assert "bpClose" in HTML and "Later" in HTML  # dismissible
    assert "bpChip" in HTML                       # reopen chip
    assert "dismissed" in HTML
    # Connectors drawer always opens above the pairing card.
    assert "z-index:10001" in HTML
    assert HTML.index("z-index:10001") < HTML.index("z-index:9000")


def test_orb_pauses_and_debounces_on_resize() -> None:
    assert "addEventListener('resize',size)" not in HTML
    assert "resizing=true" in HTML
    assert "document.hidden||resizing||now-last<80" in HTML  # paused, ~12fps
    assert "},250);" in HTML                                 # debounced size


def test_mic_is_opt_in_with_backoff() -> None:
    assert "micOn=false" in HTML
    assert "\nsetTimeout(startMic" not in HTML    # no autostart at load
    assert "setTimeout(startMic,600)" not in HTML  # no 600ms restart loop
    assert "setTimeout(startMic,4000)" not in HTML
    assert "2000*Math.pow(2,micFails)" in HTML    # exponential backoff
    assert "micFails>=5" in HTML                  # gives up, turns off
    assert "MICROPHONE OFF" in HTML


def test_greeting_is_immediate_then_briefing_updates() -> None:
    assert "setTimeout(startupBriefing,1500)" not in HTML
    assert "startupBriefing();" in HTML
    greet = HTML.index("Loading your briefing")
    fetch = HTML.index("fetch('/api/briefing'")
    assert greet < fetch                          # voice+log before fetch
    assert "show('Jarvis online. '+bg+', sir." in HTML


def test_speak_endpoint_is_async() -> None:
    speak = DESKTOP[DESKTOP.index('"/api/speak"'):]
    assert "threading.Thread(target=self.state.actions.say" in speak[:600]
    assert "202" in speak[:600]


def test_heartbeat_starts_at_process_start() -> None:
    assert "def start_heartbeat()" in DESKTOP
    main = DESKTOP[DESKTOP.index("def main()"):]
    assert main.index("start_heartbeat()") < main.index("DesktopState(")
    # run_native_window no longer owns the only heartbeat thread.
    native = DESKTOP[DESKTOP.index("def run_native_window"):]
    assert "def _heartbeat" not in native


def test_native_window_resizable_with_min_size() -> None:
    assert "resizable=True" in DESKTOP
    assert "min_size=(1024, 640)" in DESKTOP


def test_watchdog_needs_sustained_stale_heartbeat() -> None:
    import jarvis_setup as js

    assert js.WATCHDOG_GRACE_SECONDS >= 300
    assert js.WATCHDOG_STALE_SECONDS >= 180
    # Old false-restart case: 70s in, heartbeat 50s old -> keep running.
    assert js.watchdog_decision(0, 70, 50, None) == (False, None)
    # Dragging for minutes with a live heartbeat -> keep running.
    assert js.watchdog_decision(0, 3600, 5, None) == (False, None)
    # Stale, but only just noticed -> wait for sustained stale.
    restart, since = js.watchdog_decision(0, 1000, 999, None)
    assert restart is False and since == 1000
    restart, _ = js.watchdog_decision(0, 1030, 999, since)
    assert restart is False
    restart, _ = js.watchdog_decision(0, 1061, 999, since)
    assert restart is True
    # Heartbeat recovers -> stale clock resets.
    assert js.watchdog_decision(0, 1100, 2, since) == (False, None)
    assert "age > 45" not in SETUP


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("window freeze fix tests OK")
