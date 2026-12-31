"""JARVIS auto-update from GitHub main. No manual ZIP redownload.

Zen, 2026-12-31: "when u update in the repo we don't need to redownload
it the jarvis will auto link it by knowing the path of the repo".

How it works (stdlib only, public repo, no token):
- JARVIS knows its repo: ZENSEE1314/jarvis-railway, branch main.
- On launch (jarvis_setup.py) and every 30 min while running
  (desktop_jarvis.py), it asks GitHub for the latest main commit.
- A manifest (.jarvis-version.json in the install folder) records the
  installed commit + every file's git blob SHA. Only files whose SHA
  changed are downloaded (raw file, verified against its blob SHA);
  files deleted upstream are removed. .env / memory / tasks / uploads /
  settings / WhatsApp auth are never touched.
- First run without a manifest: local files are hashed and compared, so
  an existing install syncs by downloading only what actually differs.
- Offline / GitHub down: JARVIS just opens the version already here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

REPO = "ZENSEE1314/jarvis-railway"
BRANCH = "main"
API = f"https://api.github.com/repos/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}"
MANIFEST = ".jarvis-version.json"
CHECK_EVERY_SECONDS = 30 * 60

PRESERVE_NAMES = {
    ".env", "data", "uploads", "brain", "memory", "jarvis_tasks",
    "tasks", "jarvis_memory.json", "settings.json", "settings.json.bak",
    "wa_auth", MANIFEST,
}
PRESERVE_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".log")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def is_preserved(rel: Path) -> bool:
    parts = [p.lower() for p in rel.parts]
    if any(p in PRESERVE_NAMES for p in parts):
        return True
    if "whatsapp_bridge" in parts and "node_modules" in parts:
        return True
    return rel.suffix.lower() in PRESERVE_SUFFIXES


def blob_sha(data: bytes) -> str:
    """Git blob SHA-1, same value GitHub's tree API reports."""
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _get_json(url: str, timeout: int = 15) -> Any:
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "jarvis-auto-update",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def latest_commit(fetch: Callable[[str], Any] | None = None) -> str:
    """Latest main SHA via the Atom feed (no GitHub API rate limit).

    The tree API is only called when an update actually exists, so
    checking every launch / 30 min never burns the 60/hr API quota.
    """
    if fetch is not None:  # tests inject a fake JSON fetch
        return str(fetch(f"{API}/commits/{BRANCH}")["sha"])
    req = urllib.request.Request(
        f"https://github.com/{REPO}/commits/{BRANCH}.atom",
        headers={"User-Agent": "jarvis-auto-update"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        feed = resp.read().decode("utf-8", "replace")
    match = re.search(r"Grit::Commit/([0-9a-f]{40})", feed)
    if not match:
        raise RuntimeError("Could not read latest commit from GitHub feed")
    return match.group(1)


def remote_tree(commit: str, fetch: Callable[[str], Any] = _get_json) -> dict[str, str]:
    """path -> blob sha for every file in the commit (no junk/preserved)."""
    data = fetch(f"{API}/git/trees/{commit}?recursive=1")
    files: dict[str, str] = {}
    for item in data.get("tree", []):
        if item.get("type") != "blob":
            continue
        rel = Path(item["path"])
        if any(p in SKIP_DIRS for p in rel.parts) or is_preserved(rel):
            continue
        if rel.name.lower().endswith(".ps1"):
            continue
        files[item["path"]] = item["sha"]
    return files


def read_manifest(install: Path) -> dict[str, Any]:
    try:
        data = json.loads((install / MANIFEST).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"commit": "", "files": {}}


def local_shas(install: Path, paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in paths:
        target = install / rel
        if target.is_file():
            try:
                out[rel] = blob_sha(target.read_bytes())
            except OSError:
                pass
    return out


def plan(install: Path, remote: dict[str, str]) -> tuple[list[str], list[str]]:
    """(download, delete) to make install match remote. Pure, testable."""
    manifest = read_manifest(install)
    known: dict[str, str] = dict(manifest.get("files") or {})
    if not known:  # first sync: hash what's here instead of trusting nothing
        known = local_shas(install, list(remote))
    download = [p for p, sha in sorted(remote.items()) if known.get(p) != sha]
    delete = [p for p in sorted(known)
              if p not in remote and not is_preserved(Path(p))]
    return download, delete


def check(install: Path, fetch: Callable[[str], Any] | None = None) -> dict[str, Any]:
    """Is a newer main available? Never raises on network problems."""
    try:
        commit = latest_commit(fetch)
    except Exception as exc:  # offline, rate limit, GitHub down
        return {"ok": False, "error": str(exc),
                "installed": read_manifest(install).get("commit", "")}
    installed = str(read_manifest(install).get("commit", ""))
    return {"ok": True, "installed": installed, "latest": commit,
            "update_available": bool(commit) and commit != installed,
            "repo": REPO, "branch": BRANCH}


def apply(install: Path,
          fetch: Callable[[str], Any] | None = None,
          fetch_bytes: Callable[[str], bytes] | None = None) -> dict[str, Any]:
    """Download only changed files from main, delete removed, save manifest."""
    if fetch_bytes is None:
        def fetch_bytes(url: str) -> bytes:
            req = urllib.request.Request(url, headers={"User-Agent": "jarvis-auto-update"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
    commit = latest_commit(fetch)
    if commit == read_manifest(install).get("commit"):
        return {"ok": True, "commit": commit, "downloaded": 0, "deleted": 0,
                "already_latest": True}
    remote = remote_tree(commit, fetch or _get_json)
    download, delete = plan(install, remote)
    for rel in download:
        url = f"{RAW}/{commit}/" + urllib.parse.quote(rel)
        data = fetch_bytes(url)
        if blob_sha(data) != remote[rel]:
            raise RuntimeError(f"Downloaded {rel} failed SHA check, update aborted")
        target = install / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".jarvis-tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
    for rel in delete:
        try:
            (install / rel).unlink()
        except OSError:
            pass
    (install / MANIFEST).write_text(json.dumps(
        {"commit": commit, "repo": REPO, "branch": BRANCH, "files": remote},
        indent=1), encoding="utf-8")
    return {"ok": True, "commit": commit, "downloaded": len(download),
            "deleted": len(delete), "already_latest": False}
