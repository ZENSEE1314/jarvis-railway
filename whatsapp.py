"""WhatsApp Cloud API (Meta) helpers: verify webhook signatures, read incoming texts, send replies."""
import hashlib
import hmac
import json
import re
import urllib.request

GRAPH_URL = "https://graph.facebook.com/v21.0"
MAX_WHATSAPP_CHARS = 3800


def digits(number: str) -> str:
    return re.sub(r"\D", "", number or "")


def verify_signature(app_secret: str, body: bytes, header: str) -> bool:
    if not app_secret or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header[len("sha256="):])


def extract_messages(payload: dict) -> list[dict]:
    """Text messages in a webhook payload as {id, from, text}."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                if msg.get("type") == "text":
                    out.append({"id": msg.get("id", ""), "from": msg.get("from", ""),
                                "text": msg.get("text", {}).get("body", "")})
    return out


def send_text(token: str, phone_id: str, to: str, text: str) -> None:
    body = json.dumps({"messaging_product": "whatsapp", "to": digits(to), "type": "text",
                       "text": {"body": text[:MAX_WHATSAPP_CHARS]}}).encode()
    req = urllib.request.Request(f"{GRAPH_URL}/{phone_id}/messages", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=20).read()
