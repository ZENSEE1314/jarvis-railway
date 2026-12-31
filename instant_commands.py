"""Instant PC commands for Desktop JARVIS (MARK XXXIX).

Simple open/move/click asks must never wait on a model. Zen's exact
phrasing "can you open the video folder u done previously" used to miss
the old ^open regex, fall through to the free-model chain, and hang
with no reply and an empty job queue. This parser is deliberately
forgiving about polite prefixes and trailing filler, but still refuses
compound tasks ("open blender and make a cube") so those reach the agent.
"""
from __future__ import annotations

import re

_FILLER_TAIL = re.compile(
    r"\s+(?:u|you)\s+(?:done|did|made|make|created|create)\s+"
    r"(?:previously|before|earlier|just now|yesterday|today)\s*$")
_FILLER_TAIL2 = re.compile(
    r"\s+(?:previously|before|earlier|for me|please|now|thanks|thank you)\s*$")
_PREFIX = re.compile(
    r"^(?:hey\s+)?(?:jarvis[,\s]+)?(?:please\s+)?"
    r"(?:(?:can|could|will|would)\s+(?:you|u)\s+(?:please\s+)?)?")
_OPEN = re.compile(r"^(?:open|launch|start|show|go to)\s+(.+)$")

_FOLDER_ALIASES = {
    "video": "videos", "videos": "videos", "movie": "videos",
    "movies": "videos", "download": "downloads", "downloads": "downloads",
    "document": "documents", "documents": "documents",
    "picture": "pictures", "pictures": "pictures", "photo": "pictures",
    "photos": "pictures", "music": "music", "desktop": "desktop",
    "home": "home", "work": "work folder", "jarvis work": "work folder",
    "jarvis": "jarvis folder",
}


def parse_open_target(text: str) -> str | None:
    """Return the target to open instantly, or None to let the agent decide."""
    lowered = text.lower().strip().rstrip(".!?")
    lowered = _PREFIX.sub("", lowered)
    lowered = re.sub(r"^please\s+", "", lowered)
    match = _OPEN.match(lowered)
    if not match:
        return None
    target = match.group(1).strip(" .!?")
    target = _FILLER_TAIL.sub("", target)
    target = _FILLER_TAIL2.sub("", target)
    target = re.sub(r"^(?:the|my|a|an)\s+", "", target)
    target = re.sub(r"\s+folder$", "", target)
    target = target.strip()
    if not target or " and " in target or len(target.split()) > 4:
        return None
    return _FOLDER_ALIASES.get(target, target)


def parse_mouse(text: str) -> tuple | None:
    """('move', x, y) | ('click', x|None, y|None, button, double) |
    ('scroll', amount) | ('key', keys) | ('type', text) | ('screenshot',)"""
    lowered = text.lower().strip().rstrip(".!?")
    lowered = _PREFIX.sub("", lowered)
    move = re.match(r"^(?:move (?:the )?mouse(?: to)?|mouse move(?: to)?)"
                    r"\s+(\d+)\s*[, ]\s*(\d+)$", lowered)
    if move:
        return ("move", int(move.group(1)), int(move.group(2)))
    click = re.match(r"^(double[- ]?click|right[- ]?click|click)"
                     r"(?:\s+(\d+)\s*[, ]\s*(\d+))?$", lowered)
    if click:
        return ("click",
                int(click.group(2)) if click.group(2) else None,
                int(click.group(3)) if click.group(3) else None,
                "right" if "right" in click.group(1) else "left",
                "double" in click.group(1))
    scroll = re.match(r"^scroll\s+(up|down)(?:\s+(\d+))?$", lowered)
    if scroll:
        n = int(scroll.group(2) or 5)
        return ("scroll", n if scroll.group(1) == "up" else -n)
    if lowered in {"next tab", "switch tab"}:
        return ("key", "ctrl+tab")
    if lowered in {"zoom in", "zoom out"}:
        return ("key", "ctrl+" + ("=" if lowered == "zoom in" else "-"))
    if lowered in {"screenshot", "take screenshot", "take a screenshot"}:
        return ("screenshot",)
    typed = re.match(r"^type\s+(.+)$", text.strip(), flags=re.I)
    if typed:
        return ("type", typed.group(1))
    pressed = re.match(r"^press\s+([a-z0-9+ ]+)$", lowered)
    if pressed:
        return ("key", pressed.group(1).strip().replace(" ", "+"))
    return None
