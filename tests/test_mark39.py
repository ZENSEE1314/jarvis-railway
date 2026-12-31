import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from instant_commands import parse_mouse, parse_open_target  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class InstantOpenTests(unittest.TestCase):
    def test_zen_exact_phrase(self):
        self.assertEqual(
            parse_open_target("can you open the video folder u done previously"),
            "videos")

    def test_variants(self):
        for text, want in [
            ("open video folder", "videos"),
            ("Jarvis, please open downloads", "downloads"),
            ("could you open my documents folder", "documents"),
            ("open work folder", "work folder"),
            ("open chrome", "chrome"),
            ("show desktop", "desktop"),
        ]:
            self.assertEqual(parse_open_target(text), want, text)

    def test_compound_goes_to_agent(self):
        self.assertIsNone(parse_open_target("open blender and make a cube scene"))
        self.assertIsNone(parse_open_target("what is the weather"))


class InstantMouseTests(unittest.TestCase):
    def test_mouse(self):
        self.assertEqual(parse_mouse("move mouse to 500 400"), ("move", 500, 400))
        self.assertEqual(parse_mouse("can you click 100, 200"),
                         ("click", 100, 200, "left", False))
        self.assertEqual(parse_mouse("scroll down"), ("scroll", -5))
        self.assertEqual(parse_mouse("screenshot"), ("screenshot",))


class Mark39LayoutTests(unittest.TestCase):
    def setUp(self):
        self.html = (ROOT / "desktop.html").read_text(encoding="utf-8")

    def test_mark39_identity(self):
        for token in ("MARK XXXIX", "BATAM", "ACTIVITY LOG", "JOB QUEUE",
                      "FILE UPLOAD", "COMMAND INPUT", "MICROPHONE ACTIVE"):
            self.assertIn(token, self.html)

    def test_tasks_left_below_calendar_no_top_tasks_button(self):
        left = self.html.split('<aside class="left">')[1].split("</aside>")[0]
        self.assertLess(left.index('id="calendar"'), left.index("ALL TASKS"))
        toolbar = self.html.split('<nav class="toolbar">')[1].split("</nav>")[0]
        self.assertNotIn("Tasks", toolbar)
        for btn in ("Connectors", "Email", "Dashboard", "Settings", "Float", "Restart"):
            self.assertIn(btn, toolbar)

    def test_installer_replaces_shortcut(self):
        ps1 = (ROOT / "install_jarvis.ps1").read_text(encoding="utf-8")
        self.assertIn('Join-Path $HOME "JARVIS"', ps1)
        self.assertIn("JARVIS.lnk", ps1)
        self.assertIn("JARVIS.ps1", ps1)
        self.assertIn("Preserved", ps1)
        self.assertIn("JARVIS-backup", ps1)
        self.assertTrue((ROOT / "INSTALL_JARVIS.bat").is_file())
        self.assertTrue((ROOT / "INSTALL_PC.md").is_file())


if __name__ == "__main__":
    unittest.main()
