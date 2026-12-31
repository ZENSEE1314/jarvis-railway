import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis_env import load_env, parse_env_text


class EnvTests(unittest.TestCase):
    def test_parse_quotes_comments_export(self):
        values = parse_env_text(
            '# note\nexport A=1\nB="two words"\nC=three # trailing\nBAD LINE\n')
        self.assertEqual(values, {"A": "1", "B": "two words", "C": "three"})

    def test_load_env_does_not_override_real_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("FREELLM_API_KEY=from-file\nJARVIS_TEST_ONLY=from-file\n")
            with mock.patch.dict(os.environ,
                                 {"JARVIS_ENV_FILE": str(env),
                                  "FREELLM_API_KEY": "from-env"}, clear=False):
                os.environ.pop("JARVIS_TEST_ONLY", None)
                self.assertEqual(load_env(), env)
                self.assertEqual(os.environ["FREELLM_API_KEY"], "from-env")
                self.assertEqual(os.environ["JARVIS_TEST_ONLY"], "from-file")
                os.environ.pop("JARVIS_TEST_ONLY", None)


class ProviderChainTests(unittest.TestCase):
    def test_free_chain_order_and_no_keys_in_status(self):
        import agent_loop
        env = {"FREELLM_API_KEY": "gw-secret", "GEMINI_API_KEY": "gem-secret",
               "FREELLM_FALLBACK_MODELS": "m2", "JARVIS_AUTO_MODELS": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            names = [p.name for p in agent_loop.providers()]
            self.assertEqual(names, ["gateway", "gemini", "ollama"])
            status = str(agent_loop.agent_status())
            self.assertNotIn("gw-secret", status)
            self.assertNotIn("gem-secret", status)


class DesktopRoutingTests(unittest.TestCase):
    def _state(self, tmp):
        from desktop_jarvis import DesktopState
        state = DesktopState("http://127.0.0.1:9", "", Path(tmp), speak=False)
        state.api.create_task = lambda *a, **k: {}
        return state

    def test_agent_gets_multistep_and_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(tmp)
            for text in ("open blender and make a cube",
                         "find a better name for my shop",
                         "what is my meeting schedule",
                         "read this contract and summarise it"):
                reply, handled = state.offline_reply(text, agent_available=True)
                self.assertFalse(handled, text)

    def test_exact_local_commands_still_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(tmp)
            reply, handled = state.offline_reply("remember that my shop opens at 5pm",
                                                 agent_available=True)
            self.assertTrue(handled)
            self.assertIn("remember", reply.lower())
            reply, handled = state.offline_reply("what time is it", agent_available=True)
            self.assertTrue(handled)

    def test_chat_is_not_saved_as_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(tmp)
            state.offline_reply("hello there my friend", agent_available=True)
            self.assertEqual(state.brain.recent(), [])


if __name__ == "__main__":
    unittest.main()


class RefusalAndFaceSwapTests(unittest.TestCase):
    def test_refusal_is_corrected_once_then_tools_run(self):
        from agent_loop import run_agent
        replies = iter([
            {"content": "I can't help with face swapping."},
            {"content": '{"tool": "system_status", "args": {}}'},
            {"content": "Checked the PC and face-swap status."},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            result = run_agent("swap my face into clip.mp4", Path(tmp),
                               call_model=lambda m, t: next(replies))
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["steps"][0]["tool"], "system_status")

    def test_face_swap_missing_tool_says_install_not_refusal(self):
        from face_swap import run_face_swap
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "face.jpg").write_bytes(b"x")
            (root / "clip.mp4").write_bytes(b"x")
            with mock.patch.dict(os.environ, {"FACEFUSION_DIR": str(root / "nope")},
                                 clear=False):
                out = run_face_swap("face.jpg", "clip.mp4", "", root)
            self.assertIn("not installed", out)
            self.assertIn("install face swap", out)

    def test_face_swap_runs_facefusion_headless(self):
        from face_swap import run_face_swap
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "face.jpg").write_bytes(b"x")
            (root / "target.jpg").write_bytes(b"x")
            fusion = root / "facefusion"
            fusion.mkdir()
            (fusion / "facefusion.py").write_text(
                "import sys\n"
                "out = sys.argv[sys.argv.index('--output-path') + 1]\n"
                "open(out, 'wb').write(b'swapped')\n")
            out = run_face_swap("face.jpg", "target.jpg", "", root)
            self.assertIn("Face swap done", out)
            self.assertTrue((root / "face_swap" / "target_swapped.jpg").is_file())


class TaskQueueTests(unittest.TestCase):
    def test_enqueue_claim_finish_lifecycle(self):
        import task_queue
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = task_queue.enqueue(root, "do the thing", source="muse")
            self.assertEqual(task_queue.get_task(root, task["id"])["status"], "pending")
            claimed = task_queue.claim_next(root)
            self.assertEqual(claimed["id"], task["id"])
            self.assertIsNone(task_queue.claim_next(root))  # no double-run
            task_queue.finish(root, claimed, True, result="done it")
            done = task_queue.get_task(root, task["id"])
            self.assertEqual((done["status"], done["result"]), ("done", "done it"))

    def test_desktop_install_command_queues_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = DesktopRoutingTests()._state(tmp)
            reply, handled = state.offline_reply("install face swap", agent_available=True)
            self.assertTrue(handled)
            self.assertIn("confirm", reply)
            reply, handled = state.offline_reply("install face swap confirm",
                                                 agent_available=True)
            self.assertTrue(handled)
            import task_queue
            tasks = task_queue.list_tasks(Path(tmp))
            self.assertEqual(tasks[0]["kind"], "install_face_swap")

    def test_self_upgrade_refuses_non_git(self):
        from self_upgrade import self_upgrade
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("not a git checkout", self_upgrade(Path(tmp)))


class InstantActionTests(unittest.TestCase):
    def test_open_video_folder_instant_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = DesktopRoutingTests()._state(tmp)
            reply, handled = state.offline_reply("open video folder", agent_available=True)
            self.assertTrue(handled)
            self.assertIn("videos", reply.lower())

    def test_complex_open_still_goes_to_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = DesktopRoutingTests()._state(tmp)
            reply, handled = state.offline_reply(
                "open blender and make a cube scene", agent_available=True)
            self.assertFalse(handled)

    def test_mouse_tools_registered(self):
        from pc_tools import make_tools
        with tempfile.TemporaryDirectory() as tmp:
            tools = make_tools(Path(tmp))
            for name in ("mouse_move", "mouse_click", "mouse_scroll",
                         "type_text", "press_key", "screenshot"):
                self.assertIn(name, tools)
            # Non-Windows test box: clear reason, never a hang/crash.
            self.assertIn("Windows", tools["mouse_move"]["run"]({"x": 1, "y": 2}))


class DesktopLayoutTests(unittest.TestCase):
    def test_all_tasks_left_below_calendar_no_tasks_button(self):
        html = (Path(__file__).resolve().parent.parent / "desktop.html").read_text(
            encoding="utf-8")
        left = html.split('<aside class="left">')[1].split("</aside>")[0]
        self.assertIn("CALENDAR", left)
        self.assertIn("ALL TASKS", left)
        self.assertLess(left.index("CALENDAR"), left.index("ALL TASKS"))
        self.assertNotIn("Run Tasks", html)
        self.assertNotIn("slice(0,10)", html)  # all tasks render, not first 10
        self.assertEqual(html.count('id="tasks"'), 1)
