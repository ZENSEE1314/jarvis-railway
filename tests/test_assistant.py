import hashlib
import hmac
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["JARVIS_DATA_DIR"] = tempfile.mkdtemp()
os.environ["JARVIS_ADMIN_TOKEN"] = "admin-secret"
os.environ.pop("FREELLM_API_KEY", None)

import integrations  # noqa: E402
import memory_vault  # noqa: E402
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TZ = ZoneInfo("Asia/Kuala_Lumpur")
FAKE_KEY = "freellmapi-" + "a1" * 24  # fake, shaped like a real gateway key
ICS = """BEGIN:VCALENDAR
BEGIN:VEVENT
DTSTART;TZID=Asia/Kuala_Lumpur:20261130T090000
SUMMARY:Team standup
RRULE:FREQ=WEEKLY;BYDAY=MO,WE
END:VEVENT
BEGIN:VEVENT
DTSTART:20261201T020000Z
SUMMARY:Dentist\\, Dr Lim
END:VEVENT
BEGIN:VEVENT
DTSTART;VALUE=DATE:20261202
SUMMARY:Holiday
END:VEVENT
END:VCALENDAR
"""


class VaultTests(unittest.TestCase):
    def setUp(self):
        self.vault = memory_vault.Vault(Path(tempfile.mkdtemp()))

    def test_links_and_recall(self):
        self.vault.record_project("snake game", "build a snake game", "1 files")
        self.vault.log_turn("s1", "how did the snake game go", "It went well")
        day = next((self.vault.root / "Conversations").glob("*.md")).read_text()
        self.assertIn("[[snake game", day)
        hits = self.vault.recall("tell me about the snake game")
        self.assertTrue(hits and hits[0].startswith("snake game"))

    def test_secrets_are_scrubbed(self):
        self.vault.log_turn("s1", f"my key is {FAKE_KEY}", "ok")
        text = next((self.vault.root / "Conversations").glob("*.md")).read_text()
        self.assertNotIn(FAKE_KEY, text)
        self.assertIn("[redacted]", text)

    def test_remember_fact(self):
        title = self.vault.remember_fact("my dentist is Dr Lim on Fridays")
        self.assertTrue((self.vault.root / "Facts" / f"{title}.md").exists())
        self.assertTrue(self.vault.recall("who is my dentist"))


class CalendarTests(unittest.TestCase):
    def test_events_and_recurrence(self):
        start = datetime(2026, 11, 30, tzinfo=TZ)
        end = datetime(2026, 12, 8, tzinfo=TZ)
        events = integrations.events_between(ICS, start, end, TZ)
        titles = [(e["start"].strftime("%a %H:%M"), e["title"]) for e in events]
        self.assertIn(("Mon 09:00", "Team standup"), titles)
        self.assertIn(("Wed 09:00", "Team standup"), titles)
        self.assertEqual(sum(t == "Team standup" for _, t in titles), 3)  # Mon 30, Wed 2, Mon 7
        self.assertIn(("Tue 10:00", "Dentist, Dr Lim"), titles)  # 02:00Z = 10:00 in Kuala Lumpur
        self.assertTrue(any(e["all_day"] and e["title"] == "Holiday" for e in events))


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app, headers={"authorization": "Bearer admin-secret"})
        server.settings.update({"whatsapp_owner": "+60 12-345 6789", "whatsapp_app_secret": "appsecret",
                                "whatsapp_verify_token": "verify-me"})
        cls.sent = []
        cls.original_send = server.send_owner_message
        server.send_owner_message = lambda text: cls.sent.append(text) or True

    @classmethod
    def tearDownClass(cls):
        server.send_owner_message = cls.original_send

    def sign(self, body: bytes) -> dict:
        sig = hmac.new(b"appsecret", body, hashlib.sha256).hexdigest()
        return {"x-hub-signature-256": f"sha256={sig}", "content-type": "application/json"}

    def payload(self, sender, text, mid):
        return json.dumps({"entry": [{"changes": [{"value": {"messages": [
            {"id": mid, "from": sender, "type": "text", "text": {"body": text}}]}}]}]}).encode()

    def test_whatsapp_verify(self):
        ok = self.client.get("/webhook/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "123"})
        self.assertEqual((ok.status_code, ok.text), (200, "123"))
        bad = self.client.get("/webhook/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "123"})
        self.assertEqual(bad.status_code, 403)

    def test_whatsapp_rejects_bad_signature_and_strangers(self):
        body = self.payload("60123456789", "hello", "wamid.1")
        self.assertEqual(self.client.post("/webhook/whatsapp", content=body, headers={"x-hub-signature-256": "sha256=00"}).status_code, 403)
        self.assertEqual(self.client.post("/webhook/whatsapp", content=body).status_code, 403)
        before = len(self.sent)
        stranger = self.payload("60999999999", "remember that i am hacked", "wamid.2")
        self.assertEqual(self.client.post("/webhook/whatsapp", content=stranger, headers=self.sign(stranger)).status_code, 200)
        time.sleep(0.5)
        self.assertEqual(len(self.sent), before)

    def test_whatsapp_owner_command_gets_reply_once(self):
        body = self.payload("60123456789", "remember that the gate code is blue", "wamid.3")
        for _ in range(2):  # Meta retries: the second delivery must be ignored
            self.assertEqual(self.client.post("/webhook/whatsapp", content=body, headers=self.sign(body)).status_code, 200)
        time.sleep(1)
        self.assertEqual(len([s for s in self.sent if "filed that" in s]), 1)

    def test_settings_need_admin_token(self):
        self.assertEqual(TestClient(server.app).get("/api/settings").status_code, 401)
        r = self.client.get("/api/settings", headers={"authorization": "Bearer admin-secret"})
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("appsecret", json.dumps(r.json()))  # secrets are never returned
        self.assertTrue(r.json()["settings"]["whatsapp_app_secret"]["set"])
        self.assertEqual(self.client.get("/settings").status_code, 200)

    def test_commands_without_setup(self):
        self.assertIn("isn't set up", server.chat("check my email", "t"))
        self.assertIn("isn't connected", server.chat("what's on my schedule today", "t"))

    def test_email_command_with_fake_mailbox(self):
        server.settings.update({"imap_host": "imap.test", "imap_user": "me@test", "imap_password": "pw"})
        orig = integrations.fetch_unread
        integrations.fetch_unread = lambda *a, **k: [{"id": "1", "from": "Boss", "subject": "Report", "date": ""}]
        try:
            self.assertIn("Boss - Report", server.chat("check my email", "t"))
        finally:
            integrations.fetch_unread = orig
            server.settings.update({"imap_host": None, "imap_user": None, "imap_password": None})


class VaultSyncTests(unittest.TestCase):
    def test_sync_to_a_local_repo_with_a_token_set(self):
        import subprocess
        remote = tempfile.mkdtemp() + "/remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
        vault = memory_vault.Vault(Path(tempfile.mkdtemp()), remote)
        vault.token = "t0ken-value"
        vault.remember_fact("the office door code is 4821 and the wifi is guest")
        self.assertEqual(vault.sync(), "Memory synced to git.")
        files = subprocess.run(["git", "--git-dir", remote, "ls-tree", "-r", "--name-only", "main"],
                               capture_output=True, text=True).stdout
        self.assertIn("Home.md", files)
        self.assertEqual(vault.sync(), "Nothing new.")

    def test_token_goes_in_a_header_and_never_in_errors(self):
        import project_sandbox
        vault = memory_vault.Vault(Path(tempfile.mkdtemp()), "https://example.invalid/x.git")
        vault.token = "ghp_secretvalue123"
        vault.write("Facts", "something", "body")
        calls = []
        orig = project_sandbox._git

        class Result:
            def __init__(self, code, err=""):
                self.returncode, self.stderr, self.stdout = code, err, ""

        def fake_git(repo, *args):
            calls.append(args)
            if "push" in args:
                return Result(1, "fatal: auth failed for header " + vault._encoded_token() + " and ghp_secretvalue123")
            if "diff" in args:
                return Result(1)  # something staged
            return Result(0)
        project_sandbox._git = fake_git
        try:
            message = vault.sync()
        finally:
            project_sandbox._git = orig
        push = next(c for c in calls if "push" in c)
        self.assertTrue(any(a.startswith("http.extraheader=Authorization: Basic ") for a in push))
        self.assertNotIn("ghp_secretvalue123", message)
        self.assertNotIn(vault._encoded_token(), message)
        self.assertIn("push to git failed", message)
        self.assertNotIn("ghp_secretvalue123", " ".join(" ".join(c) for c in calls if "push" not in c))

    def test_a_failed_push_is_retried_not_reported_as_nothing_new(self):
        import subprocess
        remote = tempfile.mkdtemp() + "/remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
        vault = memory_vault.Vault(Path(tempfile.mkdtemp()), remote + ".missing")   # wrong address: push fails
        vault.remember_fact("the garage code is 5512 for the side door")
        self.assertIn("push to git failed", vault.sync())
        vault.dirty = True
        self.assertIn("push to git failed", vault.sync())   # still unpushed, so it says so again
        vault.remote = remote                               # fix the address
        vault.dirty = True
        self.assertEqual(vault.sync(), "Memory synced to git.")   # the earlier commit now reaches the remote
        files = subprocess.run(["git", "--git-dir", remote, "ls-tree", "-r", "--name-only", "main"],
                               capture_output=True, text=True).stdout
        self.assertIn("Home.md", files)
        vault.dirty = True
        self.assertEqual(vault.sync(), "Nothing new.")

    def test_missing_git_gives_a_plain_message(self):
        import project_sandbox
        vault = memory_vault.Vault(Path(tempfile.mkdtemp()), "https://example.invalid/x.git")
        vault.write("Facts", "something", "body")
        orig = project_sandbox._git

        def no_git(repo, *args):
            raise FileNotFoundError(2, "No such file or directory", "git")
        project_sandbox._git = no_git
        try:
            message = vault.sync()
        finally:
            project_sandbox._git = orig
        self.assertEqual(message, "Git isn't installed on this server, so the backup can't run.")
        self.assertTrue(vault.dirty)  # it will try again once git is available

    def test_missing_token_hint_and_settings_api(self):
        client = TestClient(server.app, headers={"authorization": "Bearer admin-secret"})
        auth = {"authorization": "Bearer admin-secret"}
        client.post("/api/settings", json={"vault_remote": "https://example.invalid/x.git", "vault_token": "ghp_abc"}, headers=auth)
        shown = client.get("/api/settings", headers=auth).json()["settings"]
        self.assertTrue(shown["vault_token"]["set"])
        self.assertNotIn("ghp_abc", json.dumps(shown))
        self.assertEqual(shown["vault_remote"]["value"], "https://example.invalid/x.git")
        r = client.post("/api/settings/test", json={"what": "memory"}, headers=auth).json()
        self.assertFalse(r["ok"])  # the fake address can't be reached, and it says so instead of crashing
        self.assertIn("push to git failed", r["detail"])
        self.assertNotIn("ghp_abc", r["detail"])
        server.settings.update({"vault_remote": None, "vault_token": None})


if __name__ == "__main__":
    unittest.main()
