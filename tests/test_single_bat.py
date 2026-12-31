"""Clean layout: 1 bat, no ps1, rest Python in 1 folder (Zen 2026-12-31)."""
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jarvis_setup  # noqa: E402


class TestCleanLayout(unittest.TestCase):
    def test_only_one_bat_and_no_ps1(self):
        self.assertEqual([p.name for p in ROOT.glob("*.bat")], ["JARVIS.bat"])
        self.assertEqual(list(ROOT.rglob("*.ps1")), [])

    def test_bat_runs_python_setup_only(self):
        t = (ROOT / "JARVIS.bat").read_text()
        self.assertIn("jarvis_setup.py", t)
        self.assertNotIn(".ps1", t)
        self.assertNotIn("powershell", t.lower())

    def test_setup_preserves_and_cleans(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = pathlib.Path(td) / "src", pathlib.Path(td) / "jarvis"
            (src / "skills").mkdir(parents=True)
            dst.mkdir()
            (src / "JARVIS.bat").write_text("new")
            (src / "desktop_jarvis.py").write_text("new")
            (src / "install_jarvis.ps1").write_text("junk")
            (src / ".env").write_text("SHOULD NOT OVERWRITE")
            (dst / ".env").write_text("ZEN KEYS")
            (dst / "JARVIS.ps1").write_text("old")
            (dst / "run_pc_jarvis.bat").write_text("old")
            (dst / "jarvis_tasks").mkdir()
            (dst / "jarvis_tasks" / "t.json").write_text("task")
            jarvis_setup.overlay(src, dst)
            removed = jarvis_setup.clean(dst)
            self.assertEqual((dst / ".env").read_text(), "ZEN KEYS")
            self.assertEqual((dst / "jarvis_tasks" / "t.json").read_text(), "task")
            self.assertEqual((dst / "desktop_jarvis.py").read_text(), "new")
            self.assertFalse((dst / "JARVIS.ps1").exists())
            self.assertFalse((dst / "install_jarvis.ps1").exists())
            self.assertEqual([p.name for p in dst.glob("*.bat")], ["JARVIS.bat"])
            self.assertTrue(removed)


if __name__ == "__main__":
    unittest.main()
