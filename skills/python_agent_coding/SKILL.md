# Python Agent Coding

From TikTok @speedy_devv 2026-12-30 (Zen: "Use this skill in all my coding"):
"Is this the best coding language for AI agents?" — cover shows the Python logo.
Zen directed this applied to all his coding going forward.

## Rule

- **New code I write for Zen** (scripts, automation, agent tools, data jobs,
  video/render pipelines, one-off utilities): **Python first**.
- **Existing repos keep their stack** — rebornwavegroup / POS are
  TypeScript/JavaScript; do not rewrite or add Python inside them unless Zen
  asks. Match the repo.
- Browser-only / frontend code stays JS/TS (Python cannot run there).
- If Python genuinely cannot do it (native mobile, browser, existing
  ecosystem lock-in), say so in one line and use the right tool.

## How to write it (agent-grade Python)

Strictness is what makes a language good for AI-written code — fast feedback
loops catch errors before Zen sees them:

1. Type annotations on every function signature; `from __future__ import annotations`.
2. Dataclasses / TypedDict for structured data, not loose dicts everywhere.
3. Small pure functions; one job each; `if __name__ == "__main__":` entry.
4. Stdlib first; add a dependency only when it clearly pays.
5. Explicit errors with context; never bare `except:`; never swallow failures.
6. A quick self-test in the same turn: run it, plus `python3 -m py_compile`.
   For anything non-trivial, a tiny assert-based test next to the script.
7. No secrets in code or files; env vars only.
8. Print a clear result line Zen can read (what was done, where output is).

## Why Python for agents

Largest AI/agent ecosystem, fastest to a working version, cheapest for agents
to write correctly, huge training base. Weakness (runtime type errors,
packaging) is covered by rule 1–6 above: types + tests + run-it-now.
