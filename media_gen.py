"""Image and video generation through the FreeLLMAPI gateway."""
import base64
import json
import re
import urllib.request
import uuid
from pathlib import Path

IMAGE_TIMEOUT_SECONDS = 120
VIDEO_TIMEOUT_SECONDS = 330
DEFAULT_VIDEO_SECONDS = 6

IMAGE_INTENT = re.compile(
    r"^\s*(?:please\s+)?(?:draw|generate|create|make|paint|design)\s+(?:me\s+)?(?:an?\s+)?"
    r"(?:image|picture|photo|illustration|logo|poster|drawing)\s+(?:of\s+)?(?P<prompt>.+)$",
    re.IGNORECASE | re.DOTALL,
)
VIDEO_INTENT = re.compile(
    r"^\s*(?:please\s+)?(?:generate|create|make)\s+(?:me\s+)?(?:an?\s+)?"
    r"(?:video|clip|animation)\s+(?:of\s+)?(?P<prompt>.+)$",
    re.IGNORECASE | re.DOTALL,
)


def match_media_intent(text: str) -> tuple[str, str] | None:
    """Return ("image"|"video", prompt) when the text asks for generated media."""
    for kind, pattern in (("video", VIDEO_INTENT), ("image", IMAGE_INTENT)):
        found = pattern.match(text)
        if found:
            return kind, found.group("prompt").strip()
    return None


def _post(url: str, key: str, body: dict, timeout: int) -> bytes:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def generate_image(base_url: str, key: str, prompt: str, out_dir: Path) -> str:
    """Generate an image and return the filename saved in out_dir."""
    raw = _post(f"{base_url}/images/generations", key,
                {"model": "auto", "prompt": prompt, "n": 1}, IMAGE_TIMEOUT_SECONDS)
    item = json.loads(raw)["data"][0]
    if item.get("b64_json"):
        data = base64.b64decode(item["b64_json"])
    else:
        with urllib.request.urlopen(item["url"], timeout=IMAGE_TIMEOUT_SECONDS) as resp:
            data = resp.read()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"img_{uuid.uuid4().hex[:10]}.jpg"
    (out_dir / name).write_bytes(data)
    return name


def generate_video(base_url: str, key: str, prompt: str, out_dir: Path) -> str:
    """Generate an MP4 and return the filename saved in out_dir."""
    data = _post(f"{base_url}/videos/generations", key,
                 {"model": "auto", "prompt": prompt, "duration": DEFAULT_VIDEO_SECONDS},
                 VIDEO_TIMEOUT_SECONDS)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"vid_{uuid.uuid4().hex[:10]}.mp4"
    (out_dir / name).write_bytes(data)
    return name
