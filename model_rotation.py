"""Rotate through several gateway models: a rate-limited model is skipped for a cooldown, then retried."""
import re
import time

COOLDOWN_SECONDS = 90
RATE_LIMIT_PATTERN = re.compile(
    r"\b429\b|rate.?limit|too many requests|quota|budget|cooldown|resource.?exhausted|overloaded|\b50[0-4]\b",
    re.IGNORECASE,
)
_cooling_until: dict[str, float] = {}


def parse_models(raw: str, default: list[str]) -> list[str]:
    models = [m.strip() for m in (raw or "").split(",") if m.strip()]
    return models or default


def is_rate_limited(text: str) -> bool:
    return bool(RATE_LIMIT_PATTERN.search(text or ""))


def mark_limited(model: str) -> None:
    _cooling_until[model] = time.monotonic() + COOLDOWN_SECONDS


def order(models: list[str]) -> list[str]:
    """Models not cooling down first; cooling ones go last so we still try them if all are limited."""
    now = time.monotonic()
    ready = [m for m in models if _cooling_until.get(m, 0) <= now]
    return ready + [m for m in models if m not in ready]


# ---- Discover models from the gateway ----
import json
import urllib.request

DISCOVERY_TTL_SECONDS = 600
MAX_DISCOVERED_EXTRAS = 8  # gateways list hundreds of models; most are tiny or niche
NON_CHAT_PATTERN = re.compile(
    r"image|video|embed|whisper|tts|speech|audio|flux|sdxl|diffusion|dall|imagen|veo|sora|"
    r"moderation|rerank|ocr|guard|^auto",
    re.IGNORECASE,
)
UNCENSORED_PATTERN = re.compile(r"heretic|uncensored|magnum", re.IGNORECASE)
_discovered: dict = {"at": 0.0, "models": []}


def discover_models(gateway_url: str, key: str) -> list[str]:
    """Chat model ids from the gateway's /models list, cached. Empty list if it can't be read."""
    now = time.monotonic()
    if _discovered["models"] and now - _discovered["at"] < DISCOVERY_TTL_SECONDS:
        return _discovered["models"]
    if not key:
        return []
    try:
        req = urllib.request.Request(f"{gateway_url.rstrip('/')}/models",
                                     headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ids = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
    except Exception:
        _discovered["at"] = now - DISCOVERY_TTL_SECONDS + 30  # retry in 30s, keep any old list
        return _discovered["models"]
    _discovered.update(at=now, models=[m for m in ids
                                       if not NON_CHAT_PATTERN.search(m) and not UNCENSORED_PATTERN.search(m)])
    return _discovered["models"]


def with_discovered(configured: list[str], gateway_url: str, key: str, exclude: re.Pattern | None = None) -> list[str]:
    """Configured models first, then every other chat model the gateway offers."""
    extra = [m for m in discover_models(gateway_url, key)
             if m not in configured and not (exclude and exclude.search(m))]
    return configured + extra[:MAX_DISCOVERED_EXTRAS]
