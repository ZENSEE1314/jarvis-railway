"""Startup briefing: Jarvis talks on open, without ever blocking the UI.

On open, Jarvis says he is online, greets Zen by Batam time
(morning/afternoon/evening) with the Batam weather, reads an email summary
(unread count + top subjects only -- never bodies, never secrets), lists
pending + done jobs, and ends with "What can I do for you today, sir?"

Weather, email and jobs are fetched in parallel on daemon threads, each
with its own timeout, so a slow/offline service degrades to one graceful
line instead of a stuck window. A short cache means a window reload does
not re-hit IMAP/weather. Stdlib only.
"""
from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo

    BATAM_TZ = ZoneInfo("Asia/Jakarta")  # Batam is WIB (UTC+7), same as Jakarta
except Exception:  # pragma: no cover - zoneinfo data missing (bare Windows)
    BATAM_TZ = timezone(timedelta(hours=7), "WIB")  # type: ignore[assignment]

CLOSING = "What can I do for you today, sir?"
CACHE_SECONDS = 60
# Per-section budgets. The whole briefing answers within ~the slowest one.
TIMEOUTS = {"weather": 2.5, "email": 3.0, "jobs": 2.0}
MAX_SUBJECTS = 3
MAX_JOB_TITLES = 3
PENDING_STATUSES = {"pending", "queued", "needed", "running", "waiting"}
DONE_STATUSES = {"done", "complete", "completed"}

_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_cache_lock = threading.Lock()

# Subjects can carry one-time codes / tokens. Never read those aloud.
_SECRET_PATTERNS = [
    re.compile(r"\b\d{4,8}\b(?=\s*(?:is your|verification|code|otp|pin))", re.I),
    re.compile(r"(?i)\b(?:code|otp|pin|password|token|secret)\b"
               r"(?:\s+is)?\s*[:#]?\s*\S+"),
    re.compile(r"\b\d{6}\b"),  # bare one-time-code shaped numbers
    re.compile(r"\b[A-Za-z0-9_\-]{24,}\b"),  # long token-looking strings
]


def batam_now(now: datetime | None = None) -> datetime:
    """Current time in Batam, whatever timezone the PC clock is set to."""
    if now is None:
        return datetime.now(BATAM_TZ)
    if now.tzinfo is None:
        return now.replace(tzinfo=BATAM_TZ)
    return now.astimezone(BATAM_TZ)


def greeting_for(hour: int) -> str:
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 18:
        return "Good afternoon"
    return "Good evening"


def scrub(text: Any, limit: int = 70) -> str:
    """One safe spoken line: no secrets, no newlines, bounded length."""
    out = re.sub(r"\s+", " ", str(text or "")).strip()
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("[hidden]", out)
    if len(out) > limit:
        out = out[: limit - 1].rstrip() + "…"
    return out


def _run_parallel(fns: dict[str, Callable[[], Any]],
                  timeouts: dict[str, float]) -> dict[str, tuple[bool, Any]]:
    """Run sections in parallel on daemon threads; never wait past budget.

    Returns {name: (ok, value_or_error)}. A hung section is abandoned
    (daemon thread), so it can neither block the briefing nor shutdown.
    """
    results: dict[str, tuple[bool, Any]] = {}

    def worker(name: str, fn: Callable[[], Any]) -> None:
        try:
            results[name] = (True, fn())
        except Exception as exc:  # offline service etc. -> graceful line
            results[name] = (False, exc)

    threads = []
    for name, fn in fns.items():
        thread = threading.Thread(target=worker, args=(name, fn), daemon=True)
        thread.start()
        threads.append((name, thread))
    started = time.monotonic()
    for name, thread in threads:
        budget = timeouts.get(name, 4.0)
        thread.join(max(0.0, started + budget - time.monotonic()))
        if name not in results:
            results[name] = (False, TimeoutError(f"{name} timed out"))
    return results


def _weather_line(ok: bool, value: Any) -> tuple[str, dict[str, Any]]:
    if not ok or not isinstance(value, dict) or value.get("temp") is None:
        return ("Weather is unavailable right now.",
                {"ok": False, "detail": "unavailable"})
    line = (f"Batam weather: {value['temp']} degrees, "
            f"{scrub(value.get('condition') or 'unsettled', 40)}")
    if value.get("high") is not None and value.get("low") is not None:
        line += f", high {value['high']}, low {value['low']}"
    if value.get("rain_chance") and value["rain_chance"] >= 40:
        line += f", {value['rain_chance']} percent chance of rain"
    return line + ".", {"ok": True, **{k: value.get(k) for k in
                                       ("temp", "condition", "high", "low",
                                        "rain_chance", "stale")}}


def _email_line(ok: bool, value: Any) -> tuple[str, dict[str, Any]]:
    """value: None = not set up, list of {subject, from, date} = unread.

    Only count + top subjects are spoken. Bodies are never fetched by the
    caller (headers only) and never read here.
    """
    if value is None and ok:
        return ("Email is not set up yet.",
                {"ok": False, "configured": False, "unread": None,
                 "subjects": []})
    if not ok or not isinstance(value, list):
        return ("I could not reach your email right now.",
                {"ok": False, "configured": True, "unread": None,
                 "subjects": []})
    subjects = [scrub(m.get("subject") or "(no subject)")
                for m in value[:MAX_SUBJECTS] if isinstance(m, dict)]
    info = {"ok": True, "configured": True, "unread": len(value),
            "subjects": subjects}
    if not value:
        return "You have no unread email.", info
    noun = "email" if len(value) == 1 else "emails"
    line = f"You have {len(value)} unread {noun}."
    if subjects:
        line += " Top subjects: " + "; ".join(subjects) + "."
    return line, info


def _jobs_line(ok: bool, value: Any) -> tuple[str, dict[str, Any]]:
    tasks = value.get("tasks") if isinstance(value, dict) else value
    if not ok or not isinstance(tasks, list):
        return ("I could not check your jobs right now.",
                {"ok": False, "pending": None, "done": None,
                 "pending_titles": [], "done_titles": []})

    def pick(statuses: set[str]) -> tuple[int, list[str]]:
        count, out = 0, []
        for task in tasks:
            if not isinstance(task, dict):
                continue
            if str(task.get("status") or "").lower() in statuses:
                count += 1
                title = scrub(task.get("title") or task.get("prompt")
                              or "Task", 60)
                if title and title not in out:
                    out.append(title)
        return count, out

    pending_n, pending = pick(PENDING_STATUSES)
    done_n, done = pick(DONE_STATUSES)
    info = {"ok": True, "pending": pending_n, "done": done_n,
            "pending_titles": pending[:MAX_JOB_TITLES],
            "done_titles": done[:MAX_JOB_TITLES]}
    if not pending_n and not done_n:
        return "No jobs pending or done.", info
    parts = []
    if pending_n:
        parts.append(f"{pending_n} pending"
                     + (f" ({'; '.join(info['pending_titles'])})"
                        if info["pending_titles"] else ""))
    if done_n:
        parts.append(f"{done_n} done"
                     + (f" ({'; '.join(info['done_titles'])})"
                        if info["done_titles"] else ""))
    return "Jobs: " + ", ".join(parts) + ".", info


def build_briefing(weather_fn: Callable[[], Any],
                   email_fn: Callable[[], Any],
                   jobs_fn: Callable[[], Any],
                   now: datetime | None = None,
                   timeouts: dict[str, float] | None = None,
                   use_cache: bool = True) -> dict[str, Any]:
    """Assemble the spoken + displayed startup briefing. Never raises."""
    cache_key = "briefing"
    if use_cache:
        with _cache_lock:
            hit = _cache.get(cache_key)
            if hit and time.time() - hit[0] < CACHE_SECONDS:
                return {**hit[1], "cached": True}

    moment = batam_now(now)
    results = _run_parallel(
        {"weather": weather_fn, "email": email_fn, "jobs": jobs_fn},
        timeouts or TIMEOUTS)
    weather_text, weather = _weather_line(*results["weather"])
    email_text, email = _email_line(*results["email"])
    jobs_text, jobs = _jobs_line(*results["jobs"])

    greeting = greeting_for(moment.hour)
    clock = moment.strftime("%I:%M %p").lstrip("0")
    text = " ".join([
        "Jarvis online.",
        f"{greeting}, sir. It is {clock} in Batam.",
        weather_text, email_text, jobs_text, CLOSING,
    ])
    briefing = {
        "text": text,
        "greeting": greeting,
        "batam_time": moment.isoformat(timespec="seconds"),
        "weather": weather, "email": email, "jobs": jobs,
        "cached": False,
    }
    if use_cache:
        with _cache_lock:
            _cache[cache_key] = (time.time(), briefing)
    return briefing


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
