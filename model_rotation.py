"""Rotate through several gateway models: a rate-limited model is skipped for a cooldown, then retried."""
import re
import time

COOLDOWN_SECONDS = 90
RATE_LIMIT_PATTERN = re.compile(
    r"\b429\b|rate.?limit|too many requests|quota|resource.?exhausted|overloaded|\b50[0-4]\b",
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
