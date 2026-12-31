"""Freefall stripped: classify a screen-agent step before Jarvis acts. Stdlib only."""
from __future__ import annotations

CONFIRM = ("send", "delete", "purchase", "pay", "password", "credential", "quit", "close window", "close tab")
BLOCK = ("type password", "read password", "share whole screen without", "disable confirmation")

def classify(step: str) -> str:
    s = step.lower()
    if any(b in s for b in BLOCK):
        return "block"
    if any(c in s for c in CONFIRM):
        return "confirm"
    return "act"

def plan(steps: list[str]) -> list[tuple[str, str]]:
    return [(classify(s), s) for s in steps]

if __name__ == "__main__":
    demo = ["open video folder", "click play", "send email to staff", "type password", "screenshot verify"]
    for verdict, step in plan(demo):
        print(f"{verdict:7} {step}")
    assert classify("send message") == "confirm"
    assert classify("type password") == "block"
    assert classify("scroll down") == "act"
    print("self-test OK")
