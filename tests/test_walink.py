import http.server
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["JARVIS_DATA_DIR"] = tempfile.mkdtemp()
os.environ["JARVIS_ADMIN_TOKEN"] = "admin-secret"
os.environ.pop("FREELLM_API_KEY", None)

import connectors  # noqa: E402
import server  # noqa: E402
import wa_link  # noqa: E402
import uvicorn  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

AUTH = {"authorization": "Bearer admin-secret"}


class FakeProc:
    def poll(self):
        return None


def new_link(on_message=None):
    return wa_link.WhatsAppLink(Path(tempfile.mkdtemp()), 7777, on_message or (lambda text, image: None))


class EventTests(unittest.TestCase):
    def test_qr_open_message_and_logout(self):
        got = []
        link = new_link(lambda text, image: got.append((text, image)))
        link.handle_event({"type": "qr", "qr": "2@abcdef,ghijkl,mnopqr,stuvwx"})
        info = link.public()
        self.assertEqual(info["state"], "qr")
        self.assertTrue(info["qr"].startswith("data:image/svg+xml"))
        link.proc = FakeProc()
        link.handle_event({"type": "open", "number": "60123456789"})
        self.assertEqual((link.state, link.qr, link.number), ("connected", "", "60123456789"))
        self.assertTrue(link.connected)
        self.assertEqual(link.public()["qr"], "")
        for _ in range(2):  # the same message delivered twice is handled once
            link.handle_event({"type": "message", "id": "m1", "text": "hello", "image": ""})
        link.handle_event({"type": "message", "id": "m2", "text": "", "image": "PHOTO"})
        time.sleep(0.3)
        self.assertEqual(sorted(got), [("", "PHOTO"), ("hello", "")])
        link.handle_event({"type": "close", "loggedOut": True})
        self.assertEqual(link.state, "closed")
        self.assertIn("Unlinked", link.detail)

    def test_secret_is_checked(self):
        link = new_link()
        self.assertTrue(link.check_secret(link.secret))
        self.assertFalse(link.check_secret("nope"))
        self.assertFalse(link.check_secret(""))


class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app, headers={"authorization": "Bearer admin-secret"})

    def test_internal_endpoint_needs_the_secret(self):
        body = {"type": "qr", "qr": "2@x,y,z,w"}
        self.assertEqual(self.client.post("/internal/whatsapp/event", json=body).status_code, 403)
        self.assertEqual(self.client.post("/internal/whatsapp/event", json=body,
                                          headers={"x-internal-secret": "wrong"}).status_code, 403)
        ok = self.client.post("/internal/whatsapp/event", json=body, headers={"x-internal-secret": server.wa.secret})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(server.wa.state, "qr")
        server.wa.state, server.wa.qr = "off", ""

    def test_link_endpoints_need_the_admin_token(self):
        for method, path in (("get", "/api/whatsapp/link"), ("post", "/api/whatsapp/link/start"),
                             ("post", "/api/whatsapp/link/stop")):
            self.assertEqual(getattr(TestClient(server.app), method)(path).status_code, 401)
        self.assertEqual(self.client.get("/api/whatsapp/link", headers=AUTH).status_code, 200)

    def test_start_reports_when_node_is_missing(self):
        orig = server.wa.available
        server.wa.available = lambda: "Node.js isn't installed on this server."
        try:
            info = self.client.post("/api/whatsapp/link/start", headers=AUTH).json()
        finally:
            server.wa.available = orig
            server.settings.update({"whatsapp_qr": None})
        self.assertEqual(info["state"], "unavailable")
        self.assertIn("Node.js", info["detail"])

    def test_connector_status_uses_the_qr_link(self):
        wa = server.wa
        self.assertEqual(connectors.test(server.settings, "whatsapp")["status"], "not_configured")
        wa.state, wa.number, wa.proc = "qr", "", FakeProc()
        self.assertEqual(connectors.test(server.settings, "whatsapp")["status"], "error")   # waiting for a scan
        wa.state, wa.number = "connected", "60123456789"
        entry = connectors.test(server.settings, "whatsapp")
        self.assertEqual((entry["status"], entry["detail"]), ("connected", "Linked by QR as +60123456789."))
        wa.state, wa.number, wa.proc = "off", "", None
        connectors._results.pop("whatsapp", None)


class SendTests(unittest.TestCase):
    def test_replies_go_through_the_bridge_with_public_media_links(self):
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, self.headers.get("x-internal-secret"), body))
                self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
                self.wfile.write(b'{"ok": true}')

        httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        wa = server.wa
        wa.bridge_port, wa.state, wa.proc = httpd.server_port, "connected", FakeProc()
        os.environ["JARVIS_PUBLIC_URL"] = "https://jarvis.example"
        try:
            self.assertTrue(server.send_owner_message("Here it is, Sir.\n\n/media/img_ab12.jpg"))
        finally:
            os.environ.pop("JARVIS_PUBLIC_URL", None)
            wa.state, wa.proc = "off", None
            httpd.shutdown()
        path, secret, body = received[0]
        self.assertEqual((path, secret), ("/send", wa.secret))
        self.assertIn("https://jarvis.example/media/img_ab12.jpg", body["text"])

    def test_incoming_photo_without_text_gets_the_default_question(self):
        calls, sent = [], []
        orig_chat, orig_send = server.chat_full, server.send_owner_message
        server.chat_full = lambda text, session, image="": calls.append((text, session, image)) or {"response": "A red apple.", "task": None}
        server.send_owner_message = lambda text: sent.append(text) or True
        try:
            server.handle_whatsapp_message("", "PHOTO")
        finally:
            server.chat_full, server.send_owner_message = orig_chat, orig_send
        self.assertIn("Identify everything", calls[0][0])
        self.assertEqual((calls[0][1], calls[0][2]), ("whatsapp-owner", "PHOTO"))
        self.assertEqual(sent, ["A red apple."])


FAKE_BRIDGE = textwrap.dedent("""
    const http = require('http');
    const PY = process.env.WA_PY_URL, SECRET = process.env.WA_SECRET, PORT = +process.env.WA_BRIDGE_PORT;
    const post = (e) => fetch(PY + '/internal/whatsapp/event', {method:'POST', headers:{'content-type':'application/json','x-internal-secret':SECRET}, body: JSON.stringify(e)});
    http.createServer((req, res) => {
      let d = ''; req.on('data', c => d += c);
      req.on('end', async () => {
        if (req.headers['x-internal-secret'] !== SECRET) { res.writeHead(403); return res.end('{}'); }
        if (req.url === '/send') { require('fs').appendFileSync(process.env.WA_AUTH_DIR + '/sent.txt', JSON.parse(d).text + '\\n'); }
        res.writeHead(200, {'content-type':'application/json'}); res.end('{"ok":true}');
        if (req.url === '/logout') setTimeout(() => process.exit(0), 100);
      });
    }).listen(PORT, '127.0.0.1', async () => {
      await post({type: 'qr', qr: '2@fake,qr,data,here'});
      await new Promise(r => setTimeout(r, 400));
      await post({type: 'open', number: '60111222333'});
      await post({type: 'message', id: 'wamid1', text: 'write a short haiku about rain', image: ''});
    });
""")


class ProcessTests(unittest.TestCase):
    """Starts a real Node process that behaves like the bridge, against a real HTTP server."""

    def test_full_lifecycle_with_a_fake_bridge(self):
        bridge_dir = Path(tempfile.mkdtemp())
        (bridge_dir / "bridge.js").write_text(FAKE_BRIDGE)
        (bridge_dir / "node_modules").mkdir()
        old_dir = wa_link.BRIDGE_DIR
        wa_link.BRIDGE_DIR = bridge_dir
        config = uvicorn.Config(server.app, host="127.0.0.1", port=0, log_level="error")
        httpd = uvicorn.Server(config)
        threading.Thread(target=httpd.run, daemon=True).start()
        deadline = time.time() + 10
        while not httpd.started and time.time() < deadline:
            time.sleep(0.05)
        port = httpd.servers[0].sockets[0].getsockname()[1]
        replies = []
        link = wa_link.WhatsAppLink(Path(tempfile.mkdtemp()), port, lambda text, image: replies.append(text))
        orig_ev, server_wa = server.wa, server.wa
        server.wa = link   # the endpoint checks this link's secret
        try:
            link.start()
            self.assertEqual(link.state, "starting")
            deadline = time.time() + 10
            while link.state != "connected" and time.time() < deadline:
                time.sleep(0.1)
            self.assertEqual((link.state, link.number), ("connected", "60111222333"))
            deadline = time.time() + 5
            while not replies and time.time() < deadline:
                time.sleep(0.1)
            self.assertEqual(replies, ["write a short haiku about rain"])   # the self-chat message arrived
            self.assertTrue(link.send("Here is your haiku, Sir."))           # and a reply goes back out
            time.sleep(0.3)
            self.assertIn("Here is your haiku, Sir.", (link.auth_dir / "sent.txt").read_text())
            link.stop(unlink=True)
            self.assertEqual(link.state, "off")
            self.assertFalse(link.auth_dir.exists())
        finally:
            link.stop()
            server.wa = orig_ev
            wa_link.BRIDGE_DIR = old_dir
            httpd.should_exit = True


if __name__ == "__main__":
    unittest.main()
