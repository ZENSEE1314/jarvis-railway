"""Load bundled skill methods (skills/<name>/SKILL.md) for JARVIS.

Methods only: no hooks, installers, or paid keys are bundled. The agent
loop injects the best-matching skills for a request into its system
prompt so free models follow the same playbooks Muse uses.
"""
from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "to", "for", "and", "or", "my", "me", "do",
         "make", "use", "with", "in", "on", "this", "that", "please"}


def list_skills() -> list[str]:
    if not SKILLS_DIR.is_dir():
        return []
    return sorted(p.parent.name for p in SKILLS_DIR.glob("*/SKILL.md"))


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def match_skills(request: str, limit: int = 3) -> list[str]:
    """Rank bundled skills by name/keyword overlap with the request."""
    wanted = _words(request)
    if not wanted:
        return []
    scored: list[tuple[int, str]] = []
    for name in list_skills():
        name_words = set(name.split("_"))
        score = 3 * len(wanted & name_words)
        try:
            head = (SKILLS_DIR / name / "SKILL.md").read_text(
                encoding="utf-8", errors="ignore")[:2000]
        except OSError:
            continue
        score += len(wanted & _words(head))
        if score:
            scored.append((score, name))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scored[:limit]]


def skill_context(request: str, limit: int = 3, max_chars: int = 6000) -> str:
    """Prompt block with matching skill methods, capped for free models."""
    parts: list[str] = []
    for name in match_skills(request, limit):
        try:
            text = (SKILLS_DIR / name / "SKILL.md").read_text(
                encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        parts.append(f"## Skill: {name}\n{text}")
    if not parts:
        return ""
    block = ("\n\nBundled skills for this task (follow the method; free "
             "path first; never run installers/hooks or use paid keys "
             "without Zen's explicit approval):\n" + "\n\n".join(parts))
    return block[:max_chars]
