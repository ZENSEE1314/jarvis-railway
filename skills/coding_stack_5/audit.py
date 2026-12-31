"""Coding Stack 5 ship auditor: secrets scan, TODOs, design tokens.

Stdlib only. Never prints secret values, only file:line and kind.
Usage: python3 audit.py <project-dir>
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "api-key-like": re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
    "private-key": re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----"),
    "aws-key": re.compile(r"AKIA[0-9A-Z]{16}"),
}
TODO = re.compile(r"\b(TODO|FIXME|XXX)\b")
COLOR = re.compile(r"#[0-9a-fA-F]{6}\b")
FONT = re.compile(r"font-family\s*:\s*([^;]+);")
TEXT_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".css", ".html", ".json", ".md", ".env.example"}
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "venv", ".venv"}


def iter_files(root: Path) -> list[Path]:
    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix in TEXT_EXT
        and not any(part in SKIP_DIRS for part in p.parts)
    ]


def audit(root: Path) -> dict[str, object]:
    secrets: list[str] = []
    todos: list[str] = []
    colors: Counter[str] = Counter()
    fonts: Counter[str] = Counter()
    files = iter_files(root)
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for kind, pattern in SECRET_PATTERNS.items():
                if pattern.search(line):
                    secrets.append(f"{path.relative_to(root)}:{lineno} {kind} [redacted]")
            if TODO.search(line):
                todos.append(f"{path.relative_to(root)}:{lineno}")
        colors.update(c.lower() for c in COLOR.findall(text))
        fonts.update(f.strip() for f in FONT.findall(text))
    return {
        "files": len(files),
        "secrets": secrets,
        "todos": todos,
        "top_colors": colors.most_common(8),
        "fonts": fonts.most_common(5),
    }


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(".")
    if not root.is_dir():
        print(f"not a directory: {root}")
        return 2
    result = audit(root)
    print(f"files scanned: {result['files']}")
    print(f"secret-like hits: {len(result['secrets'])}")
    for hit in result["secrets"]:  # type: ignore[union-attr]
        print(f"  {hit}")
    print(f"TODO/FIXME: {len(result['todos'])} {result['todos'][:10]}")
    print(f"design colors: {result['top_colors']}")
    print(f"fonts: {result['fonts']}")
    print("ship checklist: docs-current? design-match? db-migration-safe? "
          "security-pass? browser-flow-tested?")
    return 1 if result["secrets"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
