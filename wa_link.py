"""WhatsApp linked by QR code. Runs the Node bridge (whatsapp_bridge/) and tracks its state.

Only the owner's own "Message yourself" chat is read; see whatsapp_bridge/bridge.js.
Unofficial: it uses the WhatsApp Web protocol, which WhatsApp can restrict. The settings page says so.
"""
import hmac
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

try:
    import segno
except ImportError:  # PC without segno: QR text fallback, setup installs it
    segno = None

log = logging.getLogger("jarvis.walink")

BRIDGE_DIR = Path(__file__).resolve().parent / "whatsapp_bridge"
UNLINKED_IDLE_SECONDS = 600        # stop showing QR codes after 10 minutes nobody scanned
MAX_RESTARTS = 5


class WhatsAppLink:
    def __init__(self, data_dir: Path, py_port: int, on_message):
        self.auth_dir = Path(data_dir) / "wa_auth"
        self.py_port = py_port
        self.on_message = on_message          # (text, image_b64) -> None, called on a worker thread
        self.secret = secrets.token_hex(24)
        self.state = "off"                    # off | starting | qr | connected | closed | unavailable
        self.detail = ""
        self.qr = ""
        self.number = ""
        self.proc = None
        self.bridge_port = 0
        self.started_at = 0.0
        self.restarts = 0
        self.wanted = False
        self.seen: list[str] = []
        self.lock = threading.Lock()
        self._qr_cache: tuple[str, str] = ("", "")  # (qr text, svg) — segno is not free

    # ---- availability ----
    def available(self) -> str:
        """Empty string when the bridge can run, otherwise the reason it can't."""
        if not shutil.which("node"):
            return "Node.js isn't installed on this server."
        if not (BRIDGE_DIR / "bridge.js").exists() or not (BRIDGE_DIR / "node_modules").exists():
            return "The WhatsApp bridge isn't installed on this server."
        return ""

    @property
    def connected(self) -> bool:
        return self.state == "connected" and self.proc is not None and self.proc.poll() is None

    # ---- process control ----
    def start(self) -> None:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            reason = self.available()
            if reason:
                self.state, self.detail = "unavailable", reason
                return
            self.wanted = True
            self.restarts = 0
            self._spawn()

    def _spawn(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.bridge_port = s.getsockname()[1]
        self.auth_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "WA_AUTH_DIR": str(self.auth_dir), "WA_PY_URL": f"http://127.0.0.1:{self.py_port}",
               "WA_SECRET": self.secret, "WA_BRIDGE_PORT": str(self.bridge_port)}
        self.state, self.detail, self.qr = "starting", "Starting WhatsApp...", ""
        self.started_at = time.monotonic()
        self.proc = subprocess.Popen(["node", "bridge.js"], cwd=BRIDGE_DIR, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._watch, args=(self.proc,), daemon=True).start()

    def _watch(self, proc) -> None:
        for line in proc.stdout:
            log.info("wa-bridge: %s", line.rstrip()[:300])
        proc.wait()
        with self.lock:
            if proc is not self.proc:
                return
            if not self.wanted or self.state == "closed":
                return
            if self.restarts >= MAX_RESTARTS:
                self.state, self.detail = "closed", "The WhatsApp bridge keeps stopping."
                return
            self.restarts += 1
            delay = min(30, 2 ** self.restarts)
        time.sleep(delay)
        with self.lock:
            if self.wanted and proc is self.proc:
                self._spawn()

    def stop(self, unlink: bool = False) -> None:
        """Stop the bridge. With unlink=True also log the device out and forget the link."""
        self.wanted = False
        if unlink and self.proc and self.proc.poll() is None:
            try:
                self._call("/logout", {})
            except Exception:
                pass
        with self.lock:
            proc, self.proc = self.proc, None
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if unlink and self.auth_dir.name == "wa_auth":
                shutil.rmtree(self.auth_dir, ignore_errors=True)
            self.state, self.detail, self.qr, self.number = "off", "", "", ""

    # ---- events from the bridge ----
    def check_secret(self, given: str) -> bool:
        return hmac.compare_digest(self.secret, given or "")

    def handle_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "qr":
            self.state, self.detail, self.qr = "qr", "Scan this code with your phone.", event.get("qr", "")
            if self.started_at and time.monotonic() - self.started_at > UNLINKED_IDLE_SECONDS:
                threading.Thread(target=self.stop, daemon=True).start()
                self.state, self.detail = "closed", "No one scanned the code, so it stopped. Press Link again."
        elif kind == "open":
            self.state, self.qr, self.restarts = "connected", "", 0
            self.number = str(event.get("number", ""))
            self.detail = f"Linked as +{self.number}."
        elif kind == "close":
            if event.get("loggedOut"):
                self.wanted = False
                self.state, self.detail, self.qr, self.number = "closed", "Unlinked from the phone.", "", ""
            elif self.state == "connected":
                self.state, self.detail = "starting", "Reconnecting..."
        elif kind == "error":
            self.detail = str(event.get("detail", ""))[:200]
        elif kind == "message":
            mid = event.get("id", "")
            if mid in self.seen:
                return
            self.seen.append(mid)
            del self.seen[:-300]
            threading.Thread(target=self.on_message, args=(event.get("text", ""), event.get("image", "")),
                             daemon=True).start()

    # ---- talking to the bridge ----
    def _call(self, path: str, body: dict):
        req = urllib.request.Request(f"http://127.0.0.1:{self.bridge_port}{path}", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "x-internal-secret": self.secret},
                                     method="POST")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read() or b"{}")

    def send(self, text: str) -> bool:
        if not self.connected:
            return False
        try:
            self._call("/send", {"text": text})
            return True
        except Exception as e:
            log.error("WhatsApp send failed: %s", e)
            return False

    # ---- for the settings page ----
    def public(self) -> dict:
        qr_image = ""
        if self.state == "qr" and self.qr and segno is not None:
            if self._qr_cache[0] != self.qr:
                self._qr_cache = (self.qr, segno.make(
                    self.qr, error="m").svg_data_uri(scale=6, border=2, dark="#000", light="#fff"))
            qr_image = self._qr_cache[1]
        return {"state": self.state, "detail": self.detail, "qr": qr_image, "number": self.number,
                "unavailable": self.available()}
