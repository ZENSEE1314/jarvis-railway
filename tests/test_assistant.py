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
        cls.client = TestClient(server.app)
        server.settings.update({"whatsapp_owner": "+60 12-345 6789", "whatsapp_app_secret": "appsecret",
                                "whatsapp_verify_token": "verify-me"})
        cls.sent = []
        server.send_owner_message = lambda text: cls.sent.append(text) or True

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
        self.assertEqual(self.client.get("/api/settings").status_code, 401)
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


if __name__ == "__main__":
    unittest.main()
