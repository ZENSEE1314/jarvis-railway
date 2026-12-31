"""Bridge tests: auth fail-closed, context pack, screenshot guard, confirm gate."""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bridge_api
import bridge_worker


def test_auth_fail_closed() -> None:
    for name in ("JARVIS_BRIDGE_TOKEN", "JARVIS_WORKER_TOKEN"):
        os.environ.pop(name, None)
    assert bridge_api.auth_ok("Bearer x", "muse") == (False, 503)
    assert bridge_api.auth_ok("Bearer x", "worker") == (False, 503)
    os.environ["JARVIS_BRIDGE_TOKEN"] = "test-token-123"
    assert bridge_api.auth_ok("Bearer test-token-123", "muse") == (True, 401)
    assert bridge_api.auth_ok("Bearer wrong", "muse")[0] is False
    assert bridge_api.auth_ok("", "muse")[0] is False
    # Worker NEVER accepts Muse's bridge token (pairing mints its own).
    assert bridge_api.auth_ok("Bearer test-token-123", "worker") == (False, 503)
    os.environ["JARVIS_WORKER_TOKEN"] = "worker-token-456"
    assert bridge_api.auth_ok("Bearer test-token-123", "worker")[0] is False
    assert bridge_api.auth_ok("Bearer worker-token-456", "worker")[0] is True
    os.environ.pop("JARVIS_BRIDGE_TOKEN"); os.environ.pop("JARVIS_WORKER_TOKEN")


def test_context_roundtrip() -> None:
    task = {"context": bridge_api.pack_context("face_swap", {"source": "a.jpg"}, True)}
    pub = bridge_api.public_task(task)
    assert pub["kind"] == "face_swap" and pub["payload"]["source"] == "a.jpg"
    assert pub["confirmed_by_zen"] is True
    assert bridge_api.unpack_context({"context": "not json"}) == {}
    assert bridge_api.unpack_context({"context": '{"bridge": false}'}) == {}


def test_screenshot_guard(tmp_path: Path) -> None:
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 50).decode()
    assert bridge_api.save_screenshot(tmp_path, "task_1", png) == "/media/bridge-task_1.png"
    assert bridge_api.save_screenshot(tmp_path, "task_2", "!!!not-b64") == ""
    assert bridge_api.save_screenshot(
        tmp_path, "task_3", base64.b64encode(b"plain text").decode()) == ""
    assert bridge_api.save_screenshot(tmp_path, "task_4", "") == ""


def test_confirm_gate() -> None:
    # action_guard may be absent in this test env; gate must not crash.
    assert bridge_worker.needs_confirm(
        {"description": "delete all files", "confirmed_by_zen": True}) is False


def test_poll_once_executes_and_reports(tmp_path: Path) -> None:
    calls: list[tuple] = []

    class FakeClient:
        def pending(self): return [{"id": "t1", "kind": "agent",
                                   "description": "open folder",
                                   "confirmed_by_zen": True}]
        def claim(self, tid): calls.append(("claim", tid)); return True
        def progress(self, tid, stage, pct): calls.append(("progress", pct))
        def complete(self, tid, status, result="", error="", screenshot_b64=""):
            calls.append(("complete", status, result))

    n = bridge_worker.poll_once(FakeClient(), lambda t: (True, "opened", ""), tmp_path)
    assert n == 1
    assert ("complete", "done", "opened") in calls


if __name__ == "__main__":
    import tempfile
    test_auth_fail_closed(); test_context_roundtrip(); test_confirm_gate()
    with tempfile.TemporaryDirectory() as d:
        test_screenshot_guard(Path(d)); test_poll_once_executes_and_reports(Path(d))
    print("bridge tests OK")
