import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import startup_briefing as briefing  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# 08:53 UTC = 15:53 Batam (WIB, UTC+7) -> afternoon
AFTERNOON_UTC = datetime(2026, 12, 31, 8, 53, tzinfo=timezone.utc)
WEATHER = {"temp": 31, "condition": "partly cloudy", "high": 32, "low": 26,
           "rain_chance": 60}


def build(weather=lambda: WEATHER, email=lambda: [], jobs=lambda: {"tasks": []},
          **kw):
    kw.setdefault("now", AFTERNOON_UTC)
    kw.setdefault("use_cache", False)
    return briefing.build_briefing(weather, email, jobs, **kw)


class GreetingTests(unittest.TestCase):
    def test_greeting_by_batam_hour(self):
        self.assertEqual(briefing.greeting_for(8), "Good morning")
        self.assertEqual(briefing.greeting_for(15), "Good afternoon")
        self.assertEqual(briefing.greeting_for(20), "Good evening")
        self.assertEqual(briefing.greeting_for(2), "Good evening")

    def test_utc_converted_to_batam(self):
        result = build()
        self.assertIn("Jarvis online. Good afternoon, sir.", result["text"])
        self.assertIn("3:53 PM in Batam", result["text"])

    def test_morning_and_evening(self):
        morning = build(now=datetime(2026, 12, 31, 1, 0, tzinfo=timezone.utc))
        evening = build(now=datetime(2026, 12, 31, 13, 0, tzinfo=timezone.utc))
        self.assertIn("Good morning", morning["text"])
        self.assertIn("Good evening", evening["text"])


class BriefingContentTests(unittest.TestCase):
    def test_full_briefing_ends_with_question(self):
        result = build(
            email=lambda: [{"subject": "Invoice ready", "from": "a@b.c"},
                           {"subject": "Meeting moved", "from": "d@e.f"}],
            jobs=lambda: {"tasks": [
                {"title": "Poster", "status": "running"},
                {"title": "Video", "status": "queued"},
                {"title": "Song fix", "status": "done"}]})
        text = result["text"]
        self.assertIn("31 degrees, partly cloudy", text)
        self.assertIn("2 unread emails", text)
        self.assertIn("Invoice ready", text)
        self.assertIn("Jobs: 2 pending (Poster; Video), 1 done (Song fix)",
                      text)
        self.assertTrue(text.endswith("What can I do for you today, sir?"))
        self.assertLessEqual(len(text), 700)  # fits the TTS cap

    def test_email_subjects_only_no_bodies_or_secrets(self):
        result = build(email=lambda: [
            {"subject": "Your code is 123456", "body": "SECRET BODY"},
            {"subject": "password: hunter2 reset", "body": "SECRET BODY"}])
        self.assertNotIn("123456", result["text"])
        self.assertNotIn("hunter2", result["text"])
        self.assertNotIn("SECRET BODY", result["text"])

    def test_no_unread_and_no_jobs(self):
        text = build()["text"]
        self.assertIn("no unread email", text)
        self.assertIn("No jobs pending or done", text)

    def test_email_not_set_up(self):
        result = build(email=lambda: None)
        self.assertIn("Email is not set up yet", result["text"])
        self.assertFalse(result["email"]["configured"])


class GracefulFailureTests(unittest.TestCase):
    def test_offline_weather_and_email_still_brief(self):
        def boom():
            raise OSError("offline")
        result = build(weather=boom, email=boom, jobs=boom)
        self.assertIn("Weather is unavailable", result["text"])
        self.assertIn("could not reach your email", result["text"])
        self.assertIn("could not check your jobs", result["text"])
        self.assertTrue(result["text"].endswith(briefing.CLOSING))

    def test_slow_email_times_out_without_blocking(self):
        def slow():
            time.sleep(10)
            return [{"subject": "late"}]
        started = time.monotonic()
        result = build(email=slow,
                       timeouts={"weather": 1, "email": 0.3, "jobs": 1})
        self.assertLess(time.monotonic() - started, 3)
        self.assertIn("could not reach your email", result["text"])
        self.assertIn("31 degrees", result["text"])  # others still land

    def test_sections_run_in_parallel(self):
        def nap(value):
            def fn():
                time.sleep(0.4)
                return value
            return fn
        started = time.monotonic()
        build(weather=nap(WEATHER), email=nap([]), jobs=nap({"tasks": []}))
        self.assertLess(time.monotonic() - started, 0.9)  # not 1.2 serial

    def test_cache_avoids_refetch(self):
        briefing.clear_cache()
        calls = []
        def email():
            calls.append(1)
            return []
        build(email=email, use_cache=True)
        second = build(email=email, use_cache=True)
        self.assertEqual(len(calls), 1)
        self.assertTrue(second["cached"])
        briefing.clear_cache()


class WiringTests(unittest.TestCase):
    def test_desktop_route_and_voice_setting(self):
        desktop = (ROOT / "desktop_jarvis.py").read_text(encoding="utf-8")
        self.assertIn('"/api/briefing"', desktop)
        self.assertIn("startup_briefing.build_briefing", desktop)
        self.assertIn('"voice_on"', desktop)
        settings = (ROOT / "settings_store.py").read_text(encoding="utf-8")
        self.assertIn('"voice": ("JARVIS_VOICE", False)', settings)

    def test_ui_talks_on_open_and_respects_voice(self):
        html = (ROOT / "desktop.html").read_text(encoding="utf-8")
        self.assertIn("startupBriefing();", html)  # immediate local greeting
        self.assertIn("fetch('/api/briefing'", html)
        self.assertIn("d.voice_on", html)
        self.assertIn("speak(t)", html)          # TTS
        self.assertIn("addLog('jarvis'", html)   # activity panel text
        self.assertIn("AbortController", html)   # never stuck UI
        self.assertIn("setVoice(!voiceOn)", html)


if __name__ == "__main__":
    unittest.main()
