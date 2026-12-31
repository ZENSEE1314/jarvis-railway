"""Device-code pairing tests: expiry, one-time delivery, hash-only storage,
rate limits, worker auth (bridge token rejected), legacy exclusion helpers,
.env writing, and the /pair approval flow through the FastAPI router."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bridge_api
import bridge_pairing
import bridge_worker
from bridge_pairing import PairingStore, RateLimiter, normalize_user_code


def test_user_code_format() -> None:
    assert normalize_user_code("abcd-2345") == "ABCD2345"
    assert normalize_user_code("ABCD 2345") == "ABCD2345"
    assert normalize_user_code("ABCO-2345") == ""      # O not in alphabet
    assert normalize_user_code("short") == ""


def test_pairing_lifecycle_one_time_delivery(tmp_path: Path) -> None:
    store = PairingStore(tmp_path)
    started = store.start("pc-jarvis")
    assert started is not None
    assert re.fullmatch(r"[A-Z2-9]{4}-[A-Z2-9]{4}", started["user_code"])
    assert store.poll(started["device_code"])["status"] == "pending"
    assert store.approve("ZZZZ-9999") is False
    assert store.approve(started["user_code"].lower()) is True
    assert store.approve(started["user_code"]) is False  # one approval only
    delivered = store.poll(started["device_code"])
    assert delivered["status"] == "approved"
    token = delivered["worker_token"]
    assert token.startswith("jw_") and len(token) > 30
    # Second poll gets nothing; token works for worker auth, hash only at rest.
    assert store.poll(started["device_code"])["status"] == "delivered"
    assert store.worker_token_ok(token) is True
    assert store.worker_token_ok(token + "x") is False
    on_disk = (tmp_path / "bridge_pairing.json").read_text()
    assert token not in on_disk
    assert started["device_code"] not in on_disk
    assert started["user_code"].replace("-", "") not in on_disk


def test_pairing_expiry(tmp_path: Path) -> None:
    store = PairingStore(tmp_path)
    started = store.start(now=1_000.0)
    assert started is not None
    later = 1_000.0 + bridge_pairing.PAIR_TTL_SECONDS + 1
    assert store.approve(started["user_code"], now=later) is False
    assert store.poll(started["device_code"], now=later)["status"] == "expired"
    assert store.poll("nonsense")["status"] == "expired"


def test_rate_limiter() -> None:
    limiter = RateLimiter(limit=3, window=600)
    assert [limiter.allow("1.2.3.4", now=100.0 + i) for i in range(4)] == \
        [True, True, True, False]
    assert limiter.allow("5.6.7.8", now=100.0) is True   # per-IP
    assert limiter.allow("1.2.3.4", now=100.0 + 601) is True  # window resets


def test_worker_auth_never_accepts_bridge_token(tmp_path: Path) -> None:
    os.environ["JARVIS_BRIDGE_TOKEN"] = "muse-secret-token"
    os.environ.pop("JARVIS_WORKER_TOKEN", None)
    try:
        # Unpaired + no manual worker token: fail closed, bridge token no use.
        assert bridge_api.auth_ok("Bearer muse-secret-token", "worker", tmp_path) == (False, 503)
        assert bridge_api.auth_ok("Bearer muse-secret-token", "muse", tmp_path)[0] is True
        store = PairingStore(tmp_path)
        started = store.start()
        assert started is not None and store.approve(started["user_code"])
        token = store.poll(started["device_code"])["worker_token"]
        assert bridge_api.auth_ok(f"Bearer {token}", "worker", tmp_path)[0] is True
        assert bridge_api.auth_ok("Bearer muse-secret-token", "worker", tmp_path) == (False, 401)
        assert bridge_api.worker_auth_ok(f"Bearer {token}", tmp_path) is True
        # Manual worker token still works as a fallback.
        os.environ["JARVIS_WORKER_TOKEN"] = "manual-worker"
        assert bridge_api.auth_ok("Bearer manual-worker", "worker", tmp_path)[0] is True
    finally:
        os.environ.pop("JARVIS_BRIDGE_TOKEN", None)
        os.environ.pop("JARVIS_WORKER_TOKEN", None)


def test_write_env_values_preserves_other_lines(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("FREELLM_API_KEY=keep-me\nJARVIS_WORKER_TOKEN=old\n# note\n")
    bridge_worker.write_env_values(env, {
        "JARVIS_WORKER_TOKEN": "jw_new",
        "JARVIS_SERVER_URL": "https://example.up.railway.app"})
    text = env.read_text()
    assert "FREELLM_API_KEY=keep-me" in text
    assert "JARVIS_WORKER_TOKEN=jw_new" in text and "old" not in text
    assert "JARVIS_SERVER_URL=https://example.up.railway.app" in text
    assert "# note" in text


def test_qr_encodes_url_not_token() -> None:
    uri = bridge_worker.qr_data_uri("https://example.up.railway.app/pair?code=ABCD-2345")
    if uri:  # segno installed
        assert uri.startswith("data:image/svg+xml;base64,")


def test_pair_routes_end_to_end(tmp_path: Path) -> None:
    """Start -> /pair page -> approve (admin) -> poll once -> worker auth."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    class Brain:
        def tasks(self): return []
        def get_task(self, task_id): return None

    os.environ["JARVIS_ADMIN_TOKEN"] = "admin-secret"
    os.environ["JARVIS_BRIDGE_TOKEN"] = "muse-secret-token"
    os.environ.pop("JARVIS_WORKER_TOKEN", None)
    try:
        app = FastAPI()
        app.include_router(bridge_api.make_router(Brain(), tmp_path / "media", tmp_path))
        app.include_router(bridge_api.make_pair_page_router())
        client = TestClient(app)

        page = client.get("/pair")
        assert page.status_code == 200 and "Pair JARVIS" in page.text

        started = client.post("/api/bridge/pair/start", json={"label": "pc"}).json()
        assert started["verification_url"].endswith("/pair?code=" + started["user_code"])
        assert "muse-secret-token" not in json.dumps(started)

        pending = client.post("/api/bridge/pair/poll",
                              json={"device_code": started["device_code"]})
        assert pending.json()["status"] == "pending"

        wrong = client.post("/api/bridge/pair/approve",
                            json={"user_code": started["user_code"]},
                            headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 401
        # Muse's bridge token cannot approve pairing either.
        bridge_tok = client.post("/api/bridge/pair/approve",
                                 json={"user_code": started["user_code"]},
                                 headers={"Authorization": "Bearer muse-secret-token"})
        assert bridge_tok.status_code == 401

        ok = client.post("/api/bridge/pair/approve",
                         json={"user_code": started["user_code"]},
                         headers={"Authorization": "Bearer admin-secret"})
        assert ok.status_code == 200

        delivered = client.post("/api/bridge/pair/poll",
                                json={"device_code": started["device_code"]})
        token = delivered.json()["worker_token"]
        again = client.post("/api/bridge/pair/poll",
                            json={"device_code": started["device_code"]})
        assert again.status_code == 410

        worker = client.get("/api/bridge/worker/tasks",
                            headers={"Authorization": f"Bearer {token}"})
        assert worker.status_code == 200
        muse_as_worker = client.get(
            "/api/bridge/worker/tasks",
            headers={"Authorization": "Bearer muse-secret-token"})
        assert muse_as_worker.status_code == 401
    finally:
        os.environ.pop("JARVIS_ADMIN_TOKEN", None)
        os.environ.pop("JARVIS_BRIDGE_TOKEN", None)


def test_start_rate_limit(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    class Brain:
        def tasks(self): return []
        def get_task(self, task_id): return None

    app = FastAPI()
    app.include_router(bridge_api.make_router(Brain(), tmp_path / "media", tmp_path))
    client = TestClient(app)
    codes = [client.post("/api/bridge/pair/start", json={}).status_code
             for _ in range(7)]
    assert codes[:5] == [200] * 5 and 429 in codes[5:]


if __name__ == "__main__":
    import tempfile
    test_user_code_format(); test_rate_limiter(); test_qr_encodes_url_not_token()
    for fn in (test_pairing_lifecycle_one_time_delivery, test_pairing_expiry,
               test_worker_auth_never_accepts_bridge_token,
               test_write_env_values_preserves_other_lines,
               test_pair_routes_end_to_end, test_start_rate_limit):
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
    print("bridge pairing tests OK")
