"""Zen 2026-12-31: 'Jarvis when open it open many'.

One launcher/watchdog and one desktop app, ever. Second launch must
exit and focus the existing window; watchdog must kill the whole
process tree so WebView2 orphans cannot stack windows.
"""
from pathlib import Path

from single_instance import SingleInstance

ROOT = Path(__file__).resolve().parent.parent


def test_second_instance_is_rejected_then_released() -> None:
    first = SingleInstance("JARVIS-test-single")
    second = SingleInstance("JARVIS-test-single")
    try:
        assert first.acquired
        assert not second.acquired
    finally:
        second.release()
        first.release()
    third = SingleInstance("JARVIS-test-single")
    try:
        assert third.acquired
    finally:
        third.release()


def test_launcher_and_desktop_both_lock() -> None:
    setup = (ROOT / "jarvis_setup.py").read_text(encoding="utf-8")
    desktop = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")
    assert 'SingleInstance("JARVIS-launcher")' in setup
    assert 'SingleInstance("JARVIS-desktop")' in desktop
    assert "focus_existing_window()" in setup
    assert "focus_existing_window()" in desktop


def test_watchdog_kills_process_tree_not_just_parent() -> None:
    setup = (ROOT / "jarvis_setup.py").read_text(encoding="utf-8")
    assert "kill_tree(proc)" in setup
    assert '"/T", "/F"' in setup
    assert "proc.kill(); break" not in setup
