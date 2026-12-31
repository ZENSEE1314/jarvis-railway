"""Device-code pairing for the Muse <-> JARVIS PC bridge.

Flow (no token ever typed on the PC, Muse's token never leaves Muse):
  1. PC:  POST /api/bridge/pair/start          -> device_code + user_code
  2. Zen: opens /pair (QR on the PC screen), enters user_code + admin token
  3. Approval marks the pairing. On the PC's next poll the server mints a
     fresh worker token, stores only its SHA-256 hash, and returns the
     plaintext in that one response.
  4. PC:  POST /api/bridge/pair/poll {device_code} -> worker token, ONCE.
     A second poll gets nothing; a lost response means pair again.

At rest the pairing file holds only hashes, so leaking JARVIS_DATA_DIR does
not leak a usable worker token. Pairings expire in
10 minutes. Start/approve/poll are rate-limited per client IP.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

PAIR_TTL_SECONDS = 600            # 10 minutes
_USER_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"  # no 0/O/1/I/L
_MAX_PENDING = 20                 # global cap on live pairings


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_user_code(code: str) -> str:
    """'abcd-2345' / 'ABCD 2345' -> 'ABCD2345' ('' when malformed)."""
    clean = "".join(c for c in str(code or "").upper() if c.isalnum())
    return clean if len(clean) == 8 and all(c in _USER_ALPHABET for c in clean) else ""


def format_user_code(clean: str) -> str:
    return f"{clean[:4]}-{clean[4:]}" if len(clean) == 8 else clean



class RateLimiter:
    """Fixed-window per-key limiter (in memory; one Railway replica)."""

    def __init__(self, limit: int, window: float = 600.0) -> None:
        self.limit, self.window = limit, window
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window]
            if len(hits) >= self.limit:
                self._hits[key] = hits
                return False
            hits.append(now)
            self._hits[key] = hits
            if len(self._hits) > 4096:  # bound memory under IP churn
                self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] < self.window}
            return True


class PairingStore:
    """JSON file in JARVIS_DATA_DIR: pairing hashes + paired worker hashes."""

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / "bridge_pairing.json"
        self._lock = threading.Lock()

    # -- persistence -----------------------------------------------------
    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("pairings", [])
        data.setdefault("workers", [])
        return data

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".json.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.path)

    @staticmethod
    def _prune(data: dict[str, Any], now: float) -> None:
        data["pairings"] = [p for p in data["pairings"]
                            if isinstance(p, dict) and float(p.get("expires_at", 0)) > now]

    # -- pairing lifecycle ----------------------------------------------
    def start(self, label: str = "pc-jarvis", now: float | None = None) -> dict[str, Any] | None:
        """Create a pairing. Returns device/user codes, or None when full."""
        now = time.time() if now is None else now
        with self._lock:
            data = self._load()
            self._prune(data, now)
            if len(data["pairings"]) >= _MAX_PENDING:
                return None
            device_code = secrets.token_urlsafe(32)
            while True:
                clean = "".join(secrets.choice(_USER_ALPHABET) for _ in range(8))
                if all(p.get("user_hash") != _hash(clean) for p in data["pairings"]):
                    break
            data["pairings"].append({
                "device_hash": _hash(device_code),
                "user_hash": _hash(clean),
                "label": str(label or "pc-jarvis")[:60],
                "created_at": now,
                "expires_at": now + PAIR_TTL_SECONDS,
                "approved_at": None,
                "delivered_at": None,
            })
            self._save(data)
            return {"device_code": device_code,
                    "user_code": format_user_code(clean),
                    "expires_in": PAIR_TTL_SECONDS}

    def approve(self, user_code: str, now: float | None = None) -> bool:
        """Approve a pending pairing. False = bad/expired/already approved.

        Minting happens in poll(): the plaintext token then exists only in
        that one response, and only its hash is stored for auth.
        """
        now = time.time() if now is None else now
        clean = normalize_user_code(user_code)
        if not clean:
            return False
        with self._lock:
            data = self._load()
            self._prune(data, now)
            for pairing in data["pairings"]:
                if hmac.compare_digest(str(pairing.get("user_hash", "")), _hash(clean)):
                    if pairing.get("approved_at"):
                        return False  # already approved; one approval only
                    pairing["approved_at"] = now
                    self._save(data)
                    return True
            self._save(data)
            return False

    def poll(self, device_code: str, now: float | None = None) -> dict[str, Any]:
        """PC side. {'status': pending|approved|expired|delivered, ...}.

        On the first poll after approval the worker token is minted, its
        hash stored for auth, and the plaintext returned exactly once.
        """
        now = time.time() if now is None else now
        if not device_code:
            return {"status": "expired"}
        with self._lock:
            data = self._load()
            self._prune(data, now)
            for pairing in data["pairings"]:
                if not hmac.compare_digest(str(pairing.get("device_hash", "")),
                                           _hash(device_code)):
                    continue
                if pairing.get("delivered_at"):
                    return {"status": "delivered"}
                if not pairing.get("approved_at"):
                    return {"status": "pending",
                            "expires_in": max(0, int(float(pairing["expires_at"]) - now))}
                token = "jw_" + secrets.token_urlsafe(32)
                pairing["delivered_at"] = now
                data["workers"] = [w for w in data["workers"] if isinstance(w, dict)][-9:]
                data["workers"].append({
                    "token_hash": _hash(token),
                    "label": pairing.get("label", "pc-jarvis"),
                    "created_at": now,
                })
                self._save(data)
                return {"status": "approved", "worker_token": token}
            self._save(data)
            return {"status": "expired"}

    # -- worker auth ------------------------------------------------------
    def has_workers(self) -> bool:
        with self._lock:
            return bool(self._load()["workers"])

    def worker_token_ok(self, given: str) -> bool:
        if not given:
            return False
        digest = _hash(given)
        with self._lock:
            workers = self._load()["workers"]
        return any(hmac.compare_digest(str(w.get("token_hash", "")), digest)
                   for w in workers if isinstance(w, dict))


def paired_worker_ok(given: str, data_dir: Path) -> bool:
    """True when `given` is a pairing-minted worker token (hash match)."""
    try:
        return PairingStore(Path(data_dir)).worker_token_ok(given)
    except Exception:
        return False
