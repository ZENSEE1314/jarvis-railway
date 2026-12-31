"""Read-only email (IMAP) and calendar (ICS feed) access. Nothing here can send, delete or change anything."""
import email
import imaplib
import re
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.header import decode_header, make_header
from zoneinfo import ZoneInfo

MAX_EMAILS = 10
ICS_TIMEOUT_SECONDS = 15
MAX_ICS_BYTES = 5_000_000


# ---- Email ----
def _decode(value: str) -> str:
    try:
        return str(make_header(decode_header(value or ""))).strip()
    except Exception:
        return (value or "").strip()


def fetch_unread(host: str, port: int, user: str, password: str, limit: int = MAX_EMAILS,
                 timeout: float = 20) -> list[dict]:
    """Newest unread messages (sender, subject, date). Opens the inbox read-only so nothing is marked as read."""
    box = imaplib.IMAP4_SSL(host, port, timeout=timeout)
    try:
        box.login(user, password)
        box.select("INBOX", readonly=True)
        status, data = box.search(None, "UNSEEN")
        ids = data[0].split()[-limit:] if status == "OK" and data and data[0] else []
        found = []
        for msg_id in reversed(ids):
            status, parts = box.fetch(msg_id, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE MESSAGE-ID)])")
            if status != "OK" or not parts or not isinstance(parts[0], tuple):
                continue
            msg = email.message_from_bytes(parts[0][1])
            found.append({
                "id": (msg.get("Message-ID") or msg_id.decode()).strip(),
                "from": _decode(msg.get("From")),
                "subject": _decode(msg.get("Subject")) or "(no subject)",
                "date": _decode(msg.get("Date")),
            })
        return found
    finally:
        try:
            box.logout()
        except Exception:
            pass


def fetch_unread_oauth(user: str, access_token: str, limit: int = MAX_EMAILS,
                       timeout: float = 20) -> list[dict]:
    """Gmail unread via OAuth XOAUTH2, read-only."""
    box = imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=timeout)
    try:
        auth = f"user={user}\x01auth=Bearer {access_token}\x01\x01".encode()
        box.authenticate("XOAUTH2", lambda _: auth)
        box.select("INBOX", readonly=True)
        status, data = box.search(None, "UNSEEN")
        ids = data[0].split()[-limit:] if status == "OK" and data and data[0] else []
        found = []
        for msg_id in reversed(ids):
            status, parts = box.fetch(msg_id, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE MESSAGE-ID)])")
            if status != "OK" or not parts or not isinstance(parts[0], tuple):
                continue
            msg = email.message_from_bytes(parts[0][1])
            found.append({"id": (msg.get("Message-ID") or msg_id.decode()).strip(),
                          "from": _decode(msg.get("From")), "subject": _decode(msg.get("Subject")) or "(no subject)",
                          "date": _decode(msg.get("Date"))})
        return found
    finally:
        try: box.logout()
        except Exception: pass


def format_emails(items: list[dict]) -> str:
    if not items:
        return "No unread email, Sir."
    lines = [f"{i}. {m['from']} - {m['subject']}" for i, m in enumerate(items, 1)]
    return f"You have {len(items)} unread email(s), Sir:\n" + "\n".join(lines)


# ---- Calendar ----
def fetch_ics(url: str, timeout: float = ICS_TIMEOUT_SECONDS) -> str:
    url = re.sub(r"^webcal://", "https://", url.strip(), flags=re.IGNORECASE)
    if not url.lower().startswith("https://"):
        raise ValueError("Calendar link must be an https:// or webcal:// address.")
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read(MAX_ICS_BYTES).decode("utf-8", errors="replace")


def _unfold(text: str) -> list[str]:
    return re.sub(r"\r?\n[ \t]", "", text).splitlines()


def _parse_dt(value: str, params: str, tz: ZoneInfo) -> tuple[datetime, bool]:
    """Return (aware datetime in tz, is_all_day)."""
    if "VALUE=DATE" in params or re.fullmatch(r"\d{8}", value):
        d = datetime.strptime(value[:8], "%Y%m%d")
        return d.replace(tzinfo=tz), True
    if value.endswith("Z"):
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).astimezone(tz), False
    naive = datetime.strptime(value[:15], "%Y%m%dT%H%M%S")
    match = re.search(r"TZID=([^;:]+)", params)
    zone = tz
    if match:
        try:
            zone = ZoneInfo(match.group(1))
        except Exception:
            zone = tz
    return naive.replace(tzinfo=zone).astimezone(tz), False


def _occurrences(start: datetime, rrule: str, window_start: datetime, window_end: datetime) -> list[datetime]:
    """Start times inside the window. Supports simple DAILY/WEEKLY/MONTHLY/YEARLY rules (INTERVAL, UNTIL, BYDAY)."""
    if not rrule:
        return [start] if window_start <= start < window_end else []
    parts = dict(p.split("=", 1) for p in rrule.split(";") if "=" in p)
    freq = parts.get("FREQ", "")
    interval = int(parts.get("INTERVAL", "1") or 1)
    until = None
    if parts.get("UNTIL"):
        try:
            until = _parse_dt(parts["UNTIL"], "", start.tzinfo)[0]
        except Exception:
            until = None
    days = []
    if freq == "WEEKLY":
        names = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]
        days = [names.index(d[-2:]) for d in parts.get("BYDAY", "").split(",") if d[-2:] in names] or [start.weekday()]
    out = []
    cursor = max(start, window_start - timedelta(days=1))
    day = cursor.date()
    while day <= window_end.date():
        occ = datetime.combine(day, start.timetz()).replace(tzinfo=start.tzinfo)
        delta_days = (day - start.date()).days
        ok = False
        if delta_days >= 0:
            if freq == "DAILY":
                ok = delta_days % interval == 0
            elif freq == "WEEKLY":
                ok = day.weekday() in days and (delta_days // 7) % interval == 0
            elif freq == "MONTHLY":
                months = (day.year - start.year) * 12 + day.month - start.month
                ok = day.day == start.day and months % interval == 0
            elif freq == "YEARLY":
                ok = (day.month, day.day) == (start.month, start.day) and (day.year - start.year) % interval == 0
        if ok and window_start <= occ < window_end and (until is None or occ <= until):
            out.append(occ)
        day += timedelta(days=1)
    return out


def events_between(ics_text: str, window_start: datetime, window_end: datetime, tz: ZoneInfo) -> list[dict]:
    events, current = [], None
    for line in _unfold(ics_text):
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT" and current is not None:
            try:
                if "DTSTART" in current and "STATUS:CANCELLED" not in current.get("_raw", ""):
                    value, params = current["DTSTART"]
                    start, all_day = _parse_dt(value, params, tz)
                    for occ in _occurrences(start, current.get("RRULE", ("", ""))[0], window_start, window_end):
                        events.append({"start": occ, "all_day": all_day,
                                       "title": current.get("SUMMARY", ("(no title)", ""))[0].replace("\\,", ",").replace("\\n", " ")})
            except Exception:
                pass
            current = None
        elif current is not None and ":" in line:
            name_params, value = line.split(":", 1)
            name, _, params = name_params.partition(";")
            current[name.upper()] = (value, params)
            current["_raw"] = current.get("_raw", "") + line + "\n"
    return sorted(events, key=lambda e: e["start"])


def format_events(events: list[dict], label: str) -> str:
    if not events:
        return f"Nothing on your calendar {label}, Sir."
    lines = []
    for e in events:
        when = e["start"].strftime("%a %d %b") + (" all day" if e["all_day"] else e["start"].strftime(" %H:%M"))
        lines.append(f"- {when}: {e['title']}")
    return f"Your calendar {label}, Sir:\n" + "\n".join(lines)


def window_for(label: str, tz: ZoneInfo) -> tuple[datetime, datetime, str]:
    today = datetime.combine(datetime.now(tz).date(), datetime.min.time(), tzinfo=tz)
    if "tomorrow" in label:
        return today + timedelta(days=1), today + timedelta(days=2), "tomorrow"
    if "week" in label:
        return today, today + timedelta(days=7), "for the next 7 days"
    return today, today + timedelta(days=1), "today"
