"""Web Push (RFC 8030 / 8291 / 8292) without third-party push libraries: VAPID signing + aes128gcm encryption."""
import base64
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

log = logging.getLogger("jarvis.push")
RECORD_SIZE = 4096
MAX_SUBSCRIPTIONS = 20


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64u_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _hkdf(salt: bytes, ikm: bytes, info: bytes, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(ikm)


def encrypt_payload(plaintext: bytes, ua_public: bytes, auth_secret: bytes,
                    as_private: ec.EllipticCurvePrivateKey | None = None, salt: bytes | None = None) -> bytes:
    """RFC 8291 message encryption (aes128gcm). as_private and salt are only passed in by tests."""
    as_private = as_private or ec.generate_private_key(ec.SECP256R1())
    salt = salt or os.urandom(16)
    as_public = as_private.public_key().public_bytes(serialization.Encoding.X962,
                                                     serialization.PublicFormat.UncompressedPoint)
    ua_key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_public)
    shared = as_private.exchange(ec.ECDH(), ua_key)
    ikm = _hkdf(auth_secret, shared, b"WebPush: info\0" + ua_public + as_public, 32)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\0", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\0", 12)
    ciphertext = AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)   # 0x02 marks the last record
    return salt + RECORD_SIZE.to_bytes(4, "big") + bytes([len(as_public)]) + as_public + ciphertext


def decrypt_payload(body: bytes, ua_private: ec.EllipticCurvePrivateKey, auth_secret: bytes) -> bytes:
    """The receiving side (used by tests to prove the encryption round-trips)."""
    salt, idlen = body[:16], body[20]
    as_public, ciphertext = body[21:21 + idlen], body[21 + idlen:]
    ua_public = ua_private.public_key().public_bytes(serialization.Encoding.X962,
                                                     serialization.PublicFormat.UncompressedPoint)
    shared = ua_private.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_public))
    ikm = _hkdf(auth_secret, shared, b"WebPush: info\0" + ua_public + as_public, 32)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\0", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\0", 12)
    return AESGCM(cek).decrypt(nonce, ciphertext, None).rstrip(b"\x00")[:-1]


def vapid_jwt(private: ec.EllipticCurvePrivateKey, endpoint: str, subject: str, now: float | None = None) -> str:
    """RFC 8292 JWT, ES256."""
    parts = urlparse(endpoint)
    header = b64u(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    claims = b64u(json.dumps({"aud": f"{parts.scheme}://{parts.netloc}", "exp": int((now or time.time()) + 12 * 3600),
                              "sub": subject}, separators=(",", ":")).encode())
    r, s = decode_dss_signature(private.sign(f"{header}.{claims}".encode(), ec.ECDSA(hashes.SHA256())))
    return f"{header}.{claims}.{b64u(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


class PushService:
    def __init__(self, data_dir: Path, subject_getter=lambda: "mailto:jarvis@example.com"):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keyfile = self.dir / "vapid_private.pem"
        self.subfile = self.dir / "push_subs.json"
        self.subject = subject_getter
        self.lock = threading.Lock()
        self.private = self._load_key()

    def _load_key(self) -> ec.EllipticCurvePrivateKey:
        env = os.getenv("JARVIS_VAPID_PRIVATE_PEM", "").replace("\\n", "\n").strip()
        if env:
            return serialization.load_pem_private_key(env.encode(), None)
        if self.keyfile.exists():
            return serialization.load_pem_private_key(self.keyfile.read_bytes(), None)
        key = ec.generate_private_key(ec.SECP256R1())
        fd = os.open(self.keyfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
        return key

    def public_key(self) -> str:
        return b64u(self.private.public_key().public_bytes(serialization.Encoding.X962,
                                                           serialization.PublicFormat.UncompressedPoint))

    # ---- subscriptions ----
    def subscriptions(self) -> list[dict]:
        try:
            return json.loads(self.subfile.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _save(self, subs: list[dict]) -> None:
        self.subfile.write_text(json.dumps(subs), encoding="utf-8")

    def add(self, sub: dict) -> bool:
        endpoint, keys = sub.get("endpoint", ""), sub.get("keys") or {}
        if not endpoint.startswith("https://") or not keys.get("p256dh") or not keys.get("auth"):
            return False
        with self.lock:
            subs = [s for s in self.subscriptions() if s["endpoint"] != endpoint]
            subs.append({"endpoint": endpoint, "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]},
                         "added": time.time()})
            self._save(subs[-MAX_SUBSCRIPTIONS:])
        return True

    def remove(self, endpoint: str) -> None:
        with self.lock:
            self._save([s for s in self.subscriptions() if s["endpoint"] != endpoint])

    # ---- sending ----
    def send(self, sub: dict, payload: dict, ttl: int = 86400) -> int:
        body = encrypt_payload(json.dumps(payload).encode(), b64u_decode(sub["keys"]["p256dh"]),
                               b64u_decode(sub["keys"]["auth"]))
        jwt = vapid_jwt(self.private, sub["endpoint"], self.subject())
        req = urllib.request.Request(sub["endpoint"], data=body, method="POST", headers={
            "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream", "TTL": str(ttl),
            "Authorization": f"vapid t={jwt}, k={self.public_key()}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status

    def notify_all(self, title: str, body: str, url: str = "/app", tag: str = "") -> int:
        """Send to every subscribed device. Dead subscriptions (404/410) are removed. Returns how many succeeded."""
        sent = 0
        for sub in self.subscriptions():
            try:
                self.send(sub, {"title": title[:80], "body": body[:240], "url": url, "tag": tag})
                sent += 1
            except urllib.error.HTTPError as e:
                log.warning("push failed (%s) for %s", e.code, sub["endpoint"][:60])
                if e.code in (404, 410):
                    self.remove(sub["endpoint"])
            except Exception as e:
                log.warning("push error: %s", e)
        return sent
