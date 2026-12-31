"""Approval gate inspired by Opensky (MIT) SECURITY.md method.

Local classifier only: model declarations can add approvals, never
remove them. Sensitive desktop actions need Zen's explicit confirm.
"""
from __future__ import annotations

import re

_SENSITIVE = re.compile(
    r"\b(pay|payment|order|buy|checkout|send|post|share|delete|remove|"
    r"move|rename|install|uninstall|run command|execute|accept|agree|"
    r"transfer|withdraw|password|login|sign in)\b", re.I)


def needs_approval(action_text: str) -> bool:
    return bool(_SENSITIVE.search(action_text or ""))


def approval_prompt(action_text: str, code: int) -> str:
    return (f"Approval needed: {action_text}. "
            f"Reply 'allow {code}' within 24 seconds, or ignore to cancel.")


def check_approval(reply: str, code: int) -> bool:
    return reply.strip().lower() == f"allow {code}"

_SECRET = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|sk-or-[A-Za-z0-9_\-]{16,}|nvapi-[A-Za-z0-9_\-]{16,}|"
    r"ghp_[A-Za-z0-9]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----|"
    r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}\b)", re.S)


def scrub_secrets(text: str) -> str:
    """Strip keys/cards/private keys before any model sees text (OpenUltron method)."""
    return _SECRET.sub("<redacted>", text or "")
