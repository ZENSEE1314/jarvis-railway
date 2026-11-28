"""Background checker: messages the owner on WhatsApp about new email and soon-starting calendar events. Opt-in."""
import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import integrations

log = logging.getLogger("jarvis.notifier")
CHECK_INTERVAL_SECONDS = 300
EVENT_LEAD_MINUTES = (10, 25)  # tell me about events starting 10-25 minutes from now
MAX_SEEN = 500


def _load(path: Path) -> list:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def check_once(settings, notify, seen_path: Path, tz: ZoneInfo, first_run: bool) -> int:
    """One pass. Returns how many notifications were sent. The very first pass only records what already exists."""
    seen = _load(seen_path)
    sent = 0
    if settings.get("imap_host") and settings.get("imap_user") and settings.get("imap_password"):
        try:
            mails = integrations.fetch_unread(settings.get("imap_host"), int(settings.get("imap_port", "993") or 993),
                                              settings.get("imap_user"), settings.get("imap_password"))
        except Exception as e:
            log.warning("Email check failed: %s", e)
            mails = []
        new = [m for m in mails if f"mail:{m['id']}" not in seen]
        for m in new:
            seen.append(f"mail:{m['id']}")
        if new and not first_run:
            notify("New email, Sir:\n" + "\n".join(f"- {m['from']}: {m['subject']}" for m in new[:5]))
            sent += 1
    if settings.get("ics_url"):
        try:
            now = datetime.now(tz)
            events = integrations.events_between(
                integrations.fetch_ics(settings.get("ics_url")),
                now + timedelta(minutes=EVENT_LEAD_MINUTES[0]), now + timedelta(minutes=EVENT_LEAD_MINUTES[1]), tz)
        except Exception as e:
            log.warning("Calendar check failed: %s", e)
            events = []
        for e in events:
            key = f"event:{e['start'].isoformat()}:{e['title']}"
            if key not in seen and not e["all_day"]:
                seen.append(key)
                notify(f"Reminder, Sir: {e['title']} at {e['start']:%H:%M}.")
                sent += 1
    seen_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path.write_text(json.dumps(seen[-MAX_SEEN:]), encoding="utf-8")
    return sent


def run_loop(settings, notify, seen_path: Path, tz_for) -> None:
    first_run = not seen_path.exists()
    while True:
        try:
            if settings.get("proactive").lower() in ("1", "true", "on", "yes"):
                check_once(settings, notify, seen_path, tz_for(), first_run)
                first_run = False
        except Exception as e:
            log.error("Notifier error: %s", e)
        time.sleep(CHECK_INTERVAL_SECONDS)
