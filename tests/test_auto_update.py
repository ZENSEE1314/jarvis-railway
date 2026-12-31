"""Auto-update: only changed files download, data preserved, no redownload."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import auto_update as au


def fake_remote(files: dict[str, bytes], commit: str = "abc123"):
    def fetch(url: str):
        if "/commits/" in url:
            return {"sha": commit}
        return {"tree": [{"type": "blob", "path": p, "sha": au.blob_sha(d)}
                         for p, d in files.items()]}
    def fetch_bytes(url: str) -> bytes:
        for path, data in files.items():
            if url.endswith("/" + path):
                return data
        raise AssertionError(url)
    return fetch, fetch_bytes


def test_first_sync_downloads_only_different(tmp_path):
    (tmp_path / "same.py").write_bytes(b"same")
    (tmp_path / "old.py").write_bytes(b"old")
    (tmp_path / ".env").write_text("SECRET=keep")
    fetch, fetch_bytes = fake_remote(
        {"same.py": b"same", "old.py": b"new", "added.py": b"hi"})
    result = au.apply(tmp_path, fetch, fetch_bytes)
    assert result["downloaded"] == 2  # old.py + added.py, not same.py
    assert (tmp_path / "old.py").read_bytes() == b"new"
    assert (tmp_path / ".env").read_text() == "SECRET=keep"
    manifest = json.loads((tmp_path / au.MANIFEST).read_text())
    assert manifest["commit"] == "abc123"


def test_second_run_already_latest_downloads_nothing(tmp_path):
    fetch, fetch_bytes = fake_remote({"a.py": b"a"})
    au.apply(tmp_path, fetch, fetch_bytes)
    result = au.apply(tmp_path, fetch, fetch_bytes)
    assert result["already_latest"] and result["downloaded"] == 0
    status = au.check(tmp_path, fetch)
    assert status["ok"] and not status["update_available"]


def test_update_deletes_removed_and_preserves_data(tmp_path):
    fetch, fetch_bytes = fake_remote({"a.py": b"a", "gone.py": b"g"})
    au.apply(tmp_path, fetch, fetch_bytes)
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "brain.json").write_text("{}")
    fetch2, fetch_bytes2 = fake_remote({"a.py": b"a2"}, commit="def456")
    result = au.apply(tmp_path, fetch2, fetch_bytes2)
    assert result["downloaded"] == 1 and result["deleted"] == 1
    assert not (tmp_path / "gone.py").exists()
    assert (tmp_path / "memory" / "brain.json").exists()
    assert au.check(tmp_path, fetch2)["update_available"] is False


def test_check_offline_never_raises(tmp_path):
    def boom(url):
        raise OSError("offline")
    status = au.check(tmp_path, boom)
    assert status["ok"] is False


def test_setup_uses_auto_update_not_zip():
    src = (Path(__file__).resolve().parent.parent / "jarvis_setup.py").read_text()
    assert "auto_update.apply(install)" in src
    html = (Path(__file__).resolve().parent.parent / "desktop.html").read_text()
    assert "/api/update/status" in html and "applyUpdate" in html
