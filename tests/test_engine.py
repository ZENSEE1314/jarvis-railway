import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["JARVIS_DATA_DIR"] = tempfile.mkdtemp()
os.environ["JARVIS_ADMIN_TOKEN"] = "admin-secret"
os.environ.pop("FREELLM_API_KEY", None)

import connectors  # noqa: E402
import github_tools  # noqa: E402
import mcp_client  # noqa: E402
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from jarvis_core import JarvisBrain  # noqa: E402
from task_runner import TaskRunner  # noqa: E402


def make_runner(brain, **over):
    deps = dict(ask=lambda system, user, image="": "ANSWER", commands=lambda text: None,
                make_image=lambda prompt: "img_1.jpg", make_video=lambda prompt: "vid_1.mp4",
                build=lambda text: None, on_done=None)
    deps.update(over)
    return TaskRunner(brain, deps["ask"], deps["commands"], deps["make_image"], deps["make_video"],
                      deps["build"], deps["on_done"])


class DetectionTests(unittest.TestCase):
    def test_requests_vs_statements(self):
        brain = JarvisBrain(tempfile.mkdtemp())
        for text in ["create now", "Please can you write a blog post", "ok jarvis make me a logo", "I want to make a poster"]:
            self.assertTrue(brain.should_create_task(text), text)
        for text in ["this is the example of the poster i want to make", "what's the weather", "thanks", "hello there"]:
            self.assertFalse(brain.should_create_task(text), text)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.brain = JarvisBrain(tempfile.mkdtemp())

    def task(self, text, context="", agent=None):
        return self.brain.create_task(text[:50], text, agent_id=agent, context=context)

    def test_text_task_runs_and_stores_result(self):
        seen = []
        runner = make_runner(self.brain, ask=lambda system, user, image="": seen.append((system, user)) or "Here is your post, Sir.")
        t = self.task("write a post about coffee", agent="marketer")
        done = runner.run(t["id"])
        self.assertEqual((done["status"], done["result"]), ("done", "Here is your post, Sir."))
        self.assertIn("Marketer", seen[0][0])
        self.assertTrue(done["finished_at"])

    def test_image_task_uses_reference_photo_and_context(self):
        calls = []

        def ask(system, user, image=""):
            calls.append((system[:20], user, image))
            return "a bold red poster, white text" if "image generator" in system else "red poster with big white title"
        prompts = []
        runner = make_runner(self.brain, ask=ask, make_image=lambda p: prompts.append(p) or "img_abc.jpg")
        t = self.task("create now", context="User: this is the example of the poster i want to make")
        runner.images[t["id"]] = "PHOTO"
        done = runner.run(t["id"])
        self.assertEqual(done["media"], ["img_abc.jpg"])
        self.assertIn("/media/img_abc.jpg", done["result"])
        self.assertEqual(calls[0][2], "PHOTO")                      # the reference photo was described
        self.assertIn("red poster with big white title", calls[1][1])  # and fed into the prompt writer
        self.assertEqual(prompts, ["a bold red poster, white text"])

    def test_short_request_after_poster_chat_is_not_an_image(self):
        runner = make_runner(self.brain, ask=lambda s, u, i="": "TEXT ANSWER",
                             make_image=lambda p: (_ for _ in ()).throw(AssertionError("should not draw")))
        ctx = "User: make me a poster\nJarvis: Here is your poster"
        self.assertEqual(runner.run(self.task("write a fail test", context=ctx)["id"])["result"], "TEXT ANSWER")
        self.assertEqual(runner.run(self.task("write a short poem", context=ctx)["id"])["result"], "TEXT ANSWER")
        for phrase in ("create now", "make it", "do it now", "go ahead"):
            done = make_runner(self.brain).run(self.task(phrase, context=ctx)["id"])
            self.assertEqual(done["media"], ["img_1.jpg"], phrase)

    def test_failure_is_recorded_with_a_friendly_reason(self):
        runner = make_runner(self.brain, ask=lambda s, u, i="": None)
        done = runner.run(self.task("write a poem")["id"])
        self.assertEqual(done["status"], "error")
        self.assertIn("No AI model answered", done["error"])

    def test_video_without_provider_explains_itself(self):
        def boom(prompt):
            raise RuntimeError("Video generation isn't set up on the AI gateway yet.")
        done = make_runner(self.brain, make_video=boom).run(self.task("make a video of a cat")["id"])
        self.assertEqual(done["status"], "error")
        self.assertIn("isn't set up", done["error"])

    def test_connector_commands_take_priority(self):
        runner = make_runner(self.brain, commands=lambda text: "You have 2 unread email(s), Sir." if "email" in text else None)
        done = runner.run(self.task("check my email")["id"])
        self.assertIn("unread", done["result"])

    def test_build_used_when_available(self):
        built = {"project": "todo", "files": ["index.html"], "git": "Uploaded to git.", "agent_output": "done"}
        runner = make_runner(self.brain, build=lambda text: built)
        done = runner.run(self.task("build a todo app", agent="coder")["id"])
        self.assertIn("Project 'todo'", done["result"])

    def test_claim_is_atomic(self):
        ran = []
        runner = make_runner(self.brain, ask=lambda s, u, i="": ran.append(1) or time.sleep(0.2) or "ok")
        t = self.task("write something")
        threads = [threading.Thread(target=runner.run, args=(t["id"],)) for _ in range(6)]
        [x.start() for x in threads]; [x.join() for x in threads]
        self.assertEqual(len(ran), 1)

    def test_sweep_picks_up_pending_requeues_stuck_and_skips_pc_tasks(self):
        runner = make_runner(self.brain)
        api_task = self.brain.create_task("from api", "write a haiku", source="dashboard")
        pc = self.brain.create_task("open notepad", "open notepad", source="dashboard")
        stuck = self.brain.create_task("stuck", "write a limerick", source="dashboard")
        tasks = self.brain.tasks()
        for t in tasks:
            if t["id"] == stuck["id"]:
                t.update(status="running", updated_at="2020-01-01T00:00:00+00:00")
        self.brain.store.write("tasks.json", tasks)
        runner.sweep()
        deadline = time.time() + 5
        while time.time() < deadline and self.brain.get_task(api_task["id"])["status"] != "done":
            time.sleep(0.1)
        self.assertEqual(self.brain.get_task(api_task["id"])["status"], "done")
        self.assertEqual(self.brain.get_task(pc["id"])["status"], "pending")      # left for the PC worker
        time.sleep(0.5)
        self.assertIn(self.brain.get_task(stuck["id"])["status"], ("pending", "running", "done"))
        self.assertNotEqual(self.brain.get_task(stuck["id"])["status"], "error")

    def test_requeue_and_retry(self):
        runner = make_runner(self.brain, ask=lambda s, u, i="": None)
        t = self.task("write a poem")
        runner.run(t["id"])
        self.assertEqual(self.brain.get_task(t["id"])["status"], "error")
        self.brain.requeue_task(t["id"])
        self.assertEqual(self.brain.get_task(t["id"])["status"], "pending")


class ChatFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app, headers={"authorization": "Bearer admin-secret"})

    def setUp(self):
        self.calls = []
        server.runner.ask = lambda system, user, image="": self.calls.append((system, user, image)) or (
            "a vivid poster prompt" if "image generator" in system else "Finished work, Sir.")
        server.runner.make_image = lambda prompt: "img_test.jpg"

    def test_request_runs_automatically_and_replies_with_result(self):
        r = self.client.post("/api/chat", json={"text": "write a blog post about tea", "session": "flow1"}).json()
        self.assertEqual(r["response"], "Finished work, Sir.")
        self.assertEqual(r["task"]["status"], "done")
        task = self.client.get(f"/api/tasks/{r['task']['id']}").json()
        self.assertEqual(task["result"], "Finished work, Sir.")
        self.assertTrue(any(t["id"] == task["id"] and t["status"] == "done" for t in r["dashboard"]["tasks"]))

    def test_poster_flow_with_photo_then_create_now(self):
        photo = "UEhPVE8="  # any base64 text is fine for the fake
        first = self.client.post("/api/chat", json={"text": "this is the example of the poster i want to make",
                                                    "image": photo, "session": "poster1"}).json()
        self.assertIsNone(first["task"])                       # a statement, not a task
        second = self.client.post("/api/chat", json={"text": "create now", "session": "poster1"}).json()
        self.assertEqual(second["task"]["status"], "done")
        self.assertIn("/media/img_test.jpg", second["response"])
        self.assertTrue(any(c[2] == photo for c in self.calls))   # the remembered photo reached the runner
        task = self.client.get(f"/api/tasks/{second['task']['id']}").json()
        self.assertEqual(task["media"], ["img_test.jpg"])

    def test_retry_endpoint_and_delete(self):
        server.runner.ask = lambda system, user, image="": None
        r = self.client.post("/api/chat", json={"text": "write a poem about rain", "session": "retry1"}).json()
        self.assertEqual(r["task"]["status"], "error")
        server.runner.ask = lambda system, user, image="": "A poem."
        self.client.post(f"/api/tasks/{r['task']['id']}/retry")
        deadline = time.time() + 5
        while time.time() < deadline and self.client.get(f"/api/tasks/{r['task']['id']}").json()["status"] != "done":
            time.sleep(0.1)
        self.assertEqual(self.client.get(f"/api/tasks/{r['task']['id']}").json()["result"], "A poem.")
        self.assertTrue(self.client.delete(f"/api/tasks/{r['task']['id']}").json()["deleted"])

    def test_email_and_write_an_email_are_different(self):
        reply = server.chat("write a new email to my boss about the report", "mail1")
        self.assertEqual(reply, "Finished work, Sir.")          # a task, not an inbox listing

    def test_github_commands(self):
        server.settings.update({"github_token": "ghp_" + "x" * 30})
        orig = (github_tools.my_repos, github_tools.open_pull_requests, github_tools.repo_issues)
        github_tools.my_repos = lambda t, limit=10: "REPOS"
        github_tools.open_pull_requests = lambda t, limit=10: "PRS"
        github_tools.repo_issues = lambda t, repo, limit=10: "ISSUES " + repo
        try:
            self.assertEqual(server.chat("show my repos", "g"), "REPOS")
            self.assertEqual(server.chat("what are my open pull requests", "g"), "PRS")
            self.assertEqual(server.chat("show issues in acme/widgets", "g"), "ISSUES acme/widgets")
        finally:
            github_tools.my_repos, github_tools.open_pull_requests, github_tools.repo_issues = orig
            server.settings.update({"github_token": None})


class FakeMcp(BaseHTTPRequestHandler):
    sse = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer mcp-secret":
            self.send_response(401); self.end_headers(); return
        method, rid = body.get("method"), body.get("id")
        if rid is None:
            self.send_response(202); self.end_headers(); return
        results = {
            "initialize": lambda: {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "fake"}},
            "tools/list": lambda: {"tools": [{"name": "add", "description": "Add two numbers"}]},
            "tools/call": lambda: {"content": [{"type": "text", "text": str(sum(body["params"]["arguments"].values()))}]},
        }
        msg = json.dumps({"jsonrpc": "2.0", "id": rid, "result": results[method]()})
        self.send_response(200)
        self.send_header("Mcp-Session-Id", "sess-1")
        if FakeMcp.sse:
            self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(f"event: message\ndata: {msg}\n\n".encode())
        else:
            self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(msg.encode())


class McpAndConnectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = HTTPServer(("127.0.0.1", 0), FakeMcp)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_port}/mcp"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_client_json_and_sse(self):
        for sse in (False, True):
            FakeMcp.sse = sse
            client = mcp_client.McpClient(self.url, "mcp-secret")
            self.assertEqual([t["name"] for t in client.list_tools()], ["add"])
            self.assertEqual(client.call_tool("add", {"a": 2, "b": 3}), "5")
        with self.assertRaises(Exception):
            mcp_client.McpClient(self.url, "wrong").list_tools()
        with self.assertRaises(mcp_client.McpError):
            mcp_client.McpClient("ftp://nope")

    def test_chat_commands_and_connector_status(self):
        FakeMcp.sse = False
        st = server.settings
        before = {c["id"]: c["status"] for c in connectors.status_list(st)}
        self.assertEqual(before["mcp"], "not_configured")
        self.assertEqual(before["github"], "not_configured")
        st.update({"mcp_url": self.url, "mcp_token": "mcp-secret", "mcp_name": "Fake"})
        try:
            self.assertEqual({c["id"]: c["status"] for c in connectors.status_list(st)}["mcp"], "configured")
            self.assertIn("- add: Add two numbers", server.chat("mcp tools", "m"))
            self.assertEqual(server.chat('mcp call add {"a": 4, "b": 6}', "m"), "10")
            entry = connectors.test(st, "mcp")
            self.assertEqual(entry["status"], "connected")
            self.assertIn("1 tool", entry["detail"])
            self.assertEqual(entry["name"], "Fake")
            api = TestClient(server.app, headers={"authorization": "Bearer admin-secret"}).post("/api/connectors/mcp/test").json()
            self.assertEqual(api["status"], "connected")
            st.update({"mcp_token": "bad-token"})
            self.assertEqual(connectors.test(st, "mcp")["status"], "error")
        finally:
            st.update({"mcp_url": None, "mcp_token": None, "mcp_name": None})

    def test_github_and_email_connector_tests(self):
        st = server.settings
        st.update({"github_token": "tok", "imap_host": "imap.gmail.com", "imap_user": "me@x", "imap_password": "pw"})
        orig = (github_tools.whoami, connectors.integrations.fetch_unread)
        github_tools.whoami = lambda token, **kw: "octocat"
        connectors.integrations.fetch_unread = lambda *a, **k: [{"id": "1", "from": "a", "subject": "b", "date": ""}]
        try:
            self.assertEqual(connectors.test(st, "github")["detail"], "Signed in as octocat.")
            self.assertEqual(connectors.test(st, "email")["status"], "connected")
            google = connectors.test(st, "google")
            self.assertEqual(google["status"], "connected")
            self.assertIn("Gmail", google["detail"])
            connectors.integrations.fetch_unread = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("auth failed"))
            self.assertEqual(connectors.test(st, "email")["status"], "error")
        finally:
            github_tools.whoami, connectors.integrations.fetch_unread = orig
            st.update({"github_token": None, "imap_host": None, "imap_user": None, "imap_password": None})

    def test_dashboard_has_live_connectors(self):
        data = TestClient(server.app, headers={"authorization": "Bearer admin-secret"}).get("/api/dashboard").json()
        ids = [c["id"] for c in data["connectors"]]
        self.assertEqual(ids, ["email", "calendar", "google", "github", "whatsapp", "mcp", "memory"])
        self.assertEqual(next(c for c in data["connectors"] if c["id"] == "memory")["status"], "configured")


if __name__ == "__main__":
    unittest.main()
