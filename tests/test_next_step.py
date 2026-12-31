import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.pop("JARVIS_TASK_DIR", None)

import task_queue
from desktop_jarvis import DesktopState, LocalBrain
from next_step import is_action, is_followup


def make_state(work: Path) -> DesktopState:
    state = object.__new__(DesktopState)
    state.actions = SimpleNamespace(work_dir=work)
    state.brain = LocalBrain(work)
    return state


def b64(data: bytes = b"x") -> str:
    return base64.b64encode(data).decode()


class NextStepTest(unittest.TestCase):
    def test_followup_and_action(self) -> None:
        self.assertTrue(is_followup("do it"))
        self.assertTrue(is_action("make a poster"))
        self.assertFalse(is_action("what time is it?"))

    def test_upload_pair_auto_queues_faceswap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            reply, task = state.receive_upload("face.jpg", b64())
            self.assertIsNone(task)
            self.assertIn("face-swap", reply)
            reply, task = state.receive_upload("clip.mp4", b64())
            self.assertEqual(task["status"], "pending")
            self.assertIn("QUEUED", reply)
            self.assertTrue(task["payload"]["source"].endswith("face.jpg"))
            self.assertTrue(task["payload"]["target"].endswith("clip.mp4"))

    def test_followup_resumes_last_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            state.brain.remember("Zen asked: make a NYE poster", "instruction")
            reply, handled = state.offline_reply("do it")
            self.assertTrue(handled)
            self.assertIn("Queued", reply)
            tasks = task_queue.list_tasks(Path(tmp))
            self.assertEqual(tasks[0]["status"], "pending")
            self.assertIn("NYE poster", tasks[0]["prompt"])

    def test_pending_upload_attaches_to_next_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = make_state(Path(tmp))
            state.receive_upload("notes.txt", b64(b"hello"))
            reply, handled = state.offline_reply("summarize this file")
            self.assertTrue(handled)
            tasks = task_queue.list_tasks(Path(tmp))
            self.assertIn("notes.txt", tasks[0]["prompt"])


if __name__ == "__main__":
    unittest.main()
