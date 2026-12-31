import base64
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import task_queue  # noqa: E402
from desktop_jarvis import DesktopState  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class QueueFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.state = DesktopState("http://127.0.0.1:9", "", self.work, speak=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_faceswap_asks_missing_then_uploads_start_it(self):
        reply, handled = self.state.offline_reply("can you do faceswap video for me")
        self.assertTrue(handled)
        self.assertIn("FACE IMAGE", reply)
        self.assertIn("VIDEO", reply)
        task = task_queue.find_waiting(self.work, "face_swap")
        self.assertIsNotNone(task)

        reply, _ = self.state.receive_upload(
            "face.jpg", base64.b64encode(b"jpg").decode())
        self.assertIn("VIDEO", reply)
        self.assertIsNotNone(task_queue.find_waiting(self.work, "face_swap"))

        reply, _ = self.state.receive_upload(
            "clip.mp4", base64.b64encode(b"mp4").decode())
        self.assertIn("QUEUED", reply)
        queued = task_queue.get_task(self.work, task["id"])
        self.assertEqual(queued["status"], "pending")
        self.assertTrue(Path(queued["payload"]["source"]).is_file())
        self.assertTrue(Path(queued["payload"]["target"]).is_file())

    def test_worker_claim_progress_finish_and_restart_recovery(self):
        task = task_queue.enqueue(self.work, "do it", kind="agent", source="zen")
        claimed = task_queue.claim_next(self.work)
        self.assertEqual(claimed["id"], task["id"])
        task_queue.update_progress(self.work, task["id"], 40, "In process")
        running = task_queue.get_task(self.work, task["id"])
        self.assertEqual(running["progress"], 40)
        self.assertIn("elapsed_seconds", running)
        self.assertIn("remaining_seconds", running)
        # Simulate close/reopen mid-run: orphaned running task re-queues.
        self.assertEqual(task_queue.recover_stale_running(self.work), 1)
        self.assertEqual(task_queue.get_task(self.work, task["id"])["status"], "pending")
        claimed = task_queue.claim_next(self.work)
        task_queue.finish(self.work, claimed, True, result="done")
        done = task_queue.get_task(self.work, task["id"])
        self.assertEqual((done["status"], done["progress"], done["stage"]),
                         ("done", 100, "Complete"))

    def test_memory_and_tasks_survive_reopen(self):
        self.state.brain.remember("Zen asked: face swap wedding video", "instruction")
        task_queue.enqueue(self.work, "remember me", kind="agent", source="zen")
        reopened = DesktopState("http://127.0.0.1:9", "", self.work, speak=False)
        self.assertTrue(reopened.brain.search("face swap wedding"))
        self.assertEqual(len(task_queue.list_tasks(self.work)), 1)

    def test_left_tasks_timing_bar_and_installer(self):
        html = (ROOT / "desktop.html").read_text(encoding="utf-8")
        for token in ("WAITING INPUT", "QUEUED", "IN PROCESS", "COMPLETE",
                      "tbar", "Elapsed", "ETA", "/api/upload", "multiple"):
            self.assertIn(token, html)
        setup = (ROOT / "jarvis_setup.py").read_text(encoding="utf-8")
        self.assertIn('".env"', setup)
        self.assertIn("jarvis-old.ps1", setup)  # cleaned up, not run
        self.assertIn("desktop_jarvis.py", setup)


if __name__ == "__main__":
    unittest.main()
