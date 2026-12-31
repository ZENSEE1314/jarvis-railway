import pathlib
ROOT = pathlib.Path(__file__).parent.parent
DESKTOP = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")
SETUP = (ROOT / "jarvis_setup.py").read_text(encoding="utf-8")
HTML = (ROOT / "desktop.html").read_text(encoding="utf-8")

def test_native_window_default_no_browser():
    assert "run_native_window(server, url)" in DESKTOP
    assert "webview.create_window" in DESKTOP
    assert "J.A.R.V.I.S - MARK XXXIX" in DESKTOP
    # browser only behind explicit --browser flag
    assert DESKTOP.index("--browser") < DESKTOP.index("webbrowser.open")

def test_setup_installs_pywebview_and_pythonw():
    assert "ensure_native_window" in SETUP
    assert "pywebview" in SETUP and "pythonw.exe" in SETUP

def test_float_uses_native_bridge():
    assert "pywebview.api.toggle_float" in HTML
    assert "window.open(location.href" not in HTML
