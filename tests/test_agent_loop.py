import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_loop import run_agent
from pc_tools import make_tools


class FakeModel:
    """Scripted model: write a file, read it back to verify, then finish."""

    def __init__(self):
        self.turn = 0

    def __call__(self, messages, tools):
        self.turn += 1
        if self.turn == 1:
            return {"content": "", "tool_calls": [{"id": "1", "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": "note.txt", "content": "hello zen"})}}]}
        if self.turn == 2:
            return {"content": "", "tool_calls": [{"id": "2", "function": {
                "name": "read_file", "arguments": json.dumps({"path": "note.txt"})}}]}
        return {"content": "Done. note.txt says: hello zen"}


class AgentLoopTests(unittest.TestCase):
    def test_loop_writes_verifies_and_finishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_agent("make note.txt", Path(tmp), call_model=FakeModel())
            self.assertTrue(result["ok"])
            self.assertEqual([s["tool"] for s in result["steps"]], ["write_file", "read_file"])
            self.assertEqual((Path(tmp) / "note.txt").read_text(), "hello zen")

    def test_json_in_text_protocol(self):
        replies = iter([
            {"content": '{"tool": "list_files", "args": {"location": "documents"}}'},
            {"content": '{"final": "Listed."}'},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            result = run_agent("list docs", Path(tmp), call_model=lambda m, t: next(replies))
            self.assertTrue(result["ok"])
            self.assertEqual(result["reply"], "Listed.")

    def test_write_outside_work_folder_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = make_tools(Path(tmp))
            out = tools["write_file"]["run"]({"path": str(Path(tmp).parent / "escape.txt"),
                                              "content": "x"})
            self.assertIn("Refused", out)

    def test_destructive_shell_needs_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = make_tools(Path(tmp))
            out = tools["run_shell"]["run"]({"command": "del important.txt"})
            self.assertIn("Refused without approval", out)
            approved = make_tools(Path(tmp), approve=lambda cmd: True)
            out = approved["run_shell"]["run"]({"command": "echo ok"})
            self.assertIn("ok", out)


if __name__ == "__main__":
    unittest.main()
