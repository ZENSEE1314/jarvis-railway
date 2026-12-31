"""Only one launcher: JARVIS.bat (auto-update + run)."""
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
OLD = ["INSTALL_JARVIS.bat", "update_and_run_jarvis.bat", "run_desktop_jarvis.bat",
       "run_pc_jarvis.bat", "run_pc_worker.bat", "run_pc_awareness.bat",
       "build_pc_jarvis_exe.bat"]

def test_only_one_bat():
    bats = sorted(p.name for p in ROOT.glob("*.bat"))
    assert bats == ["JARVIS.bat"], bats

def test_jarvis_bat_updates_and_runs():
    t = (ROOT / "JARVIS.bat").read_text()
    assert "install_jarvis.ps1" in t and "-SkipBackup" in t and "-NoLaunch" in t
    assert "run_desktop_jarvis.ps1" in t and "JARVIS_BAT_TMP" in t
    for old in OLD:
        assert old in t  # cleaned up on the PC

def test_installer_cleans_old_bats_and_shortcut():
    t = (ROOT / "install_jarvis.ps1").read_text()
    for old in OLD:
        assert old in t
    assert '"JARVIS.bat"' in t and "SkipBackup" in t and "NoLaunch" in t
