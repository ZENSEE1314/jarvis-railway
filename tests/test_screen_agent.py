import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_agent import run_screen_agent

class ScreenAgentTest(unittest.TestCase):
    def test_screenshot_plan_act_verify_done(self):
        actions = iter([{"action": "click", "x": 10, "y": 20, "reason": "open folder"},
                        {"action": "type", "text": "hello", "reason": "type name"},
                        {"action": "done", "result": "folder open"}])
        done = []
        with tempfile.TemporaryDirectory() as tmp:
            shot = Path(tmp) / "s.png"; shot.write_bytes(b"png")
            ok, msg = run_screen_agent("open folder", Path(tmp),
                planner=lambda t, s, h: next(actions),
                actor=lambda a: done.append(a["action"]) or "ok",
                shooter=lambda: shot)
        self.assertTrue(ok); self.assertEqual(done, ["click", "type"])
        self.assertIn("folder open", msg)

    def test_sensitive_step_stops_for_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            shot = Path(tmp) / "s.png"; shot.write_bytes(b"png")
            ok, msg = run_screen_agent("pay bill", Path(tmp),
                planner=lambda t, s, h: {"action": "click", "x": 1, "y": 2, "reason": "pay now"},
                actor=lambda a: self.fail("must not act"), shooter=lambda: shot)
        self.assertFalse(ok); self.assertIn("confirm", msg)

if __name__ == "__main__":
    unittest.main()
