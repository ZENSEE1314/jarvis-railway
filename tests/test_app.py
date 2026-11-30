import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["JARVIS_DATA_DIR"] = tempfile.mkdtemp()
os.environ["JARVIS_ADMIN_TOKEN"] = "admin-secret"
os.environ.pop("FREELLM_API_KEY", None)

import push  # noqa: E402
import server  # noqa: E402
import weather  # noqa: E402
from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

AUTH = {"authorization": "Bearer admin-secret"}
anon = TestClient(server.app)
client = TestClient(server.app, headers=AUTH)

FORECAST = {
    "current": {"temperature_2m": 28.6, "apparent_temperature": 32.1, "weather_code": 61, "is_day": 1,
                "wind_speed_10m": 9.4, "relative_humidity_2m": 80},
    "daily": {"temperature_2m_max": [32.4], "temperature_2m_min": [25.1], "precipitation_probability_max": [70],
              "weather_code": [61]},
}
ICS = """BEGIN:VCALENDAR
BEGIN:VEVENT
DTSTART:{start}
SUMMARY:Team standup
END:VEVENT
BEGIN:VEVENT
DTSTART;VALUE=DATE:{day}
SUMMARY:Holiday
END:VEVENT
END:VCALENDAR
"""


def fake_get(url, params):
    if url == weather.GEOCODE_URL:
        if params["name"].lower() == "nowhere":
            return {}
        return {"results": [{"name": "Kuala Lumpur", "country": "Malaysia", "latitude": 3.14, "longitude": 101.69}]}
    return FORECAST


class LockTests(unittest.TestCase):
    def test_api_needs_the_key(self):
        for path in ("/api/dashboard", "/api/tasks", "/api/briefing", "/api/push/key", "/api/connectors"):
            self.assertEqual(anon.get(path).status_code, 401, path)
        self.assertEqual(anon.post("/api/chat", json={"text": "check my email"}).status_code, 401)
        self.assertEqual(anon.get("/api/dashboard", headers={"authorization": "Bearer wrong"}).status_code, 401)
        self.assertEqual(client.get("/api/dashboard").status_code, 200)

    def test_public_things_stay_public(self):
        for path in ("/health", "/app", "/", "/settings", "/manifest.json", "/sw.js", "/icon-192.png", "/web/home.js", "/web/auth.js"):
            self.assertEqual(anon.get(path).status_code, 200, path)
        self.assertEqual(anon.get("/webhook/whatsapp").status_code, 403)   # has its own checks, not the key

    def test_worker_routes_keep_their_own_auth(self):
        self.assertNotEqual(anon.get("/api/worker/tasks").json().get("locked"), True)

    def test_open_when_no_key_is_set(self):
        saved = os.environ.pop("JARVIS_ADMIN_TOKEN")
        try:
            self.assertEqual(anon.get("/api/dashboard").status_code, 200)
        finally:
            os.environ["JARVIS_ADMIN_TOKEN"] = saved

    def test_websocket_needs_the_key(self):
        with self.assertRaises(Exception):
            with anon.websocket_connect("/ws") as ws:
                ws.receive_json()
        with anon.websocket_connect("/ws?key=admin-secret") as ws:
            self.assertEqual(ws.receive_json()["type"], "state")


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.orig = weather._get
        weather._get = fake_get
        weather._cache.clear()

    def tearDown(self):
        weather._get = self.orig

    def test_city_and_spoken_text(self):
        w = weather.get_weather("Kuala Lumpur")
        self.assertEqual((w["temp"], w["high"], w["low"], w["condition"], w["rain_chance"]), (29, 32, 25, "light rain", 70))
        self.assertEqual(w["place"], "Kuala Lumpur, Malaysia")
        text = weather.spoken(w)
        self.assertIn("29 degrees and light rain in Kuala Lumpur", text)
        self.assertIn("where you are", weather.spoken({**w, "place": "Your location"}))
        self.assertIn("umbrella", text)

    def test_unknown_city_and_no_location(self):
        with self.assertRaises(weather.WeatherError):
            weather.get_weather("nowhere")
        with self.assertRaises(weather.WeatherError):
            weather.get_weather("")

    def test_results_are_cached(self):
        calls = []
        weather._get = lambda url, params: calls.append(url) or fake_get(url, params)
        weather.get_weather("Kuala Lumpur"); weather.get_weather("kuala lumpur")
        self.assertEqual(len(calls), 2)   # one geocode + one forecast, not four

    def test_last_good_reading_is_shown_when_the_service_fails(self):
        w = weather.get_weather("Kuala Lumpur")
        weather._cache["city:kuala lumpur"] = (time.time() - 99999, w)       # expired
        weather._get = lambda url, params: (_ for _ in ()).throw(OSError("HTTP Error 429: Too Many Requests"))
        again = weather.get_weather("Kuala Lumpur")
        self.assertEqual((again["temp"], again["stale"]), (29, True))
        weather._cache.clear()
        with self.assertRaises(weather.WeatherError) as ctx:
            weather.get_weather("Kuala Lumpur")
        self.assertIn("busy", str(ctx.exception))

    def test_service_down_is_a_clean_error(self):
        weather._get = lambda url, params: (_ for _ in ()).throw(OSError("down"))
        with self.assertRaises(weather.WeatherError):
            weather.get_weather("Paris")


class BriefingTests(unittest.TestCase):
    def setUp(self):
        self.orig_get, self.orig_ics = weather._get, server.cached_ics
        weather._get = fake_get
        weather._cache.clear()
        server.brain.store.write("tasks.json", [])

    def tearDown(self):
        weather._get, server.cached_ics = self.orig_get, self.orig_ics
        server.settings.update({"ics_url": None})
        server.brain.store.write("tasks.json", [])

    def test_greeting_weather_and_tasks(self):
        done = server.brain.create_task("Write the coffee shop poster copy", "x")
        server.brain.claim_task(done["id"]); server.brain.finish_task(done["id"], "done", result="ok")
        server.brain.create_task("Prepare the quarterly report", "y")
        since = time.time() - 3600
        data = client.get("/api/briefing", params={"name": "Sir", "tz": "Asia/Kuala_Lumpur", "city": "Kuala Lumpur",
                                                    "since": since}).json()
        self.assertRegex(data["greeting"], r"^Good (morning|afternoon|evening), Sir\.$")
        self.assertEqual(data["weather"]["temp"], 29)
        self.assertEqual((data["tasks"]["done"], data["tasks"]["pending"], data["tasks"]["finished_since"]), (1, 1, 1))
        speech = data["speech"]
        self.assertIn("29 degrees and light rain", speech)
        self.assertIn("1 task finished, including Write the coffee shop poster copy", speech)
        self.assertIn("still in progress", speech)
        self.assertTrue(speech.endswith("All systems are online."))
        self.assertIsNone(data["events"])   # calendar not connected

    def test_calendar_events_today(self):
        now = datetime.now(timezone.utc)
        later = now.replace(hour=23, minute=0, second=0, microsecond=0)
        server.settings.update({"ics_url": "https://calendar.example/private.ics", "timezone": "UTC"})
        server.cached_ics = lambda url: ICS.format(start=later.strftime("%Y%m%dT%H%M%SZ"), day=now.strftime("%Y%m%d"))
        data = client.get("/api/briefing", params={"tz": "UTC", "city": "Kuala Lumpur"}).json()
        titles = [e["title"] for e in data["events"]]
        self.assertEqual(sorted(titles), ["Holiday", "Team standup"])
        if now.hour < 23:
            self.assertIn("Team standup at 11:00 PM", data["speech"])

    def test_weather_failure_does_not_break_the_briefing(self):
        weather._get = lambda url, params: (_ for _ in ()).throw(OSError("down"))
        data = client.get("/api/briefing", params={"city": "Paris"}).json()
        self.assertIsNone(data["weather"])
        self.assertIn("weather service", data["weather_error"])
        self.assertIn("All systems are online.", data["speech"])

    def test_no_location_still_greets(self):
        data = client.get("/api/briefing").json()
        self.assertTrue(data["greeting"].endswith("Sir."))
        self.assertTrue(data["weather_error"])


class PushTests(unittest.TestCase):
    def test_encryption_round_trip_and_vapid(self):
        ua = ec.generate_private_key(ec.SECP256R1()); auth = os.urandom(16)
        ua_pub = ua.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        msg = json.dumps({"title": "Task done", "body": "Poster ready ☃"}).encode()
        body = push.encrypt_payload(msg, ua_pub, auth)
        self.assertEqual(push.decrypt_payload(body, ua, auth), msg)
        self.assertNotEqual(body, push.encrypt_payload(msg, ua_pub, auth))   # fresh salt and key every time
        jwt = push.vapid_jwt(ec.generate_private_key(ec.SECP256R1()), "https://fcm.googleapis.com/fcm/send/x", "mailto:a@b.c")
        self.assertEqual(len(jwt.split(".")), 3)

    def test_subscribe_send_and_prune(self):
        svc = push.PushService(tempfile.mkdtemp())
        key = push.b64u(svc.private.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint))
        self.assertEqual(svc.public_key(), key)
        self.assertEqual(push.PushService(svc.dir).public_key(), key)   # keys survive a restart
        ua = ec.generate_private_key(ec.SECP256R1())
        sub = {"endpoint": "https://push.example/send/1", "keys": {
            "p256dh": push.b64u(ua.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)),
            "auth": push.b64u(os.urandom(16))}}
        self.assertFalse(svc.add({"endpoint": "http://insecure", "keys": sub["keys"]}))
        self.assertFalse(svc.add({"endpoint": sub["endpoint"], "keys": {}}))
        self.assertTrue(svc.add(sub)); self.assertTrue(svc.add(sub))
        self.assertEqual(len(svc.subscriptions()), 1)
        sent = []
        import urllib.request, urllib.error

        class Resp:
            status = 201
            def __enter__(self): return self
            def __exit__(self, *a): pass
        orig = urllib.request.urlopen
        urllib.request.urlopen = lambda req, timeout=0: sent.append(req) or Resp()
        try:
            self.assertEqual(svc.notify_all("Hi", "There"), 1)
            req = sent[0]
            self.assertTrue(req.headers["Authorization"].startswith("vapid t="))
            self.assertEqual(req.headers["Content-encoding"], "aes128gcm")
            plain = json.loads(push.decrypt_payload(req.data, ua, push.b64u_decode(sub["keys"]["auth"])))
            self.assertEqual((plain["title"], plain["body"]), ("Hi", "There"))
            def gone(req, timeout=0):
                raise urllib.error.HTTPError(req.full_url, 410, "Gone", {}, None)
            urllib.request.urlopen = gone
            self.assertEqual(svc.notify_all("Hi", "There"), 0)
            self.assertEqual(svc.subscriptions(), [])   # a dead subscription is removed
        finally:
            urllib.request.urlopen = orig

    def test_endpoints(self):
        key = client.get("/api/push/key").json()["key"]
        self.assertEqual(len(push.b64u_decode(key)), 65)
        self.assertEqual(client.post("/api/push/subscribe", json={"endpoint": "x"}).status_code, 400)
        sub = {"endpoint": "https://push.example/send/endpoint-test", "keys": {"p256dh": key, "auth": push.b64u(os.urandom(16))}}
        self.assertTrue(client.post("/api/push/subscribe", json=sub).json()["ok"])
        self.assertEqual(client.get("/api/push/key").json()["subscribers"], 1)
        client.post("/api/push/unsubscribe", json={"endpoint": sub["endpoint"]})
        self.assertEqual(client.get("/api/push/key").json()["subscribers"], 0)


class PwaTests(unittest.TestCase):
    def test_manifest_icons_and_service_worker(self):
        m = anon.get("/manifest.json").json()
        self.assertEqual((m["display"], m["start_url"], m["name"]), ("standalone", "/app", "J.A.R.V.I.S."))
        for icon in m["icons"]:
            r = anon.get(icon["src"])
            self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/png"))
            self.assertTrue(r.content.startswith(b"\x89PNG"))
        self.assertEqual(anon.get("/icon-100.png").status_code, 404)
        sw = anon.get("/sw.js")
        self.assertEqual(sw.headers["service-worker-allowed"], "/")
        self.assertIn("addEventListener('push'", sw.text)

    def test_page_links_the_app_files(self):
        html = anon.get("/app").text
        for needle in ('rel="manifest"', "/web/home.css", "/web/home.js", "/web/auth.js", "apple-touch-icon"):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
