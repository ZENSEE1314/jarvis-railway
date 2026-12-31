---
name: harness2_self_improve
description: Harness² (stripped, method only) — recursive self-improvement of agent setup
---
# Harness² Self-Improve (stripped)
Source: TikTok @dev.daily.drops 2026-12-31 -> google-research/harness2, Apache-2.0, arXiv:2610.14224.
Upstream NOT run/installed: clone flagged execution-risk; model runs need Vertex AI/API keys (paid), executors have unrestricted network / Codex sandbox off. Method only, own code.

## Loop (per recurring task type)
1. Baseline: run task with current harness (prompt/memory/skill/checklist). Record outcome + failures.
2. Propose: editor pass proposes edits — invariant (general) + domain (task-specific) — across 8 components: system prompt, guardrails, memory, tool guidance, subagents, skills, scripts, plugins.
3. Probe: try each candidate on same task / replay past cases; measure, don't guess.
4. Compose: keep only edits with evidence; discard rest.
5. Reflect: save adopted harness + lesson (what helped, why, evidence) to improvement log; reuse next task.

## Guardrails (never self-modify)
- Safety rules, approvals, secrets handling, posting/spending permission: human-only.
- Standing-rule changes: propose to Zen, adopt only on his yes (auto-merge rule does not cover this).
- One component at a time when possible; keep rollback (git/file version).
- Score = real outcome (venue test, retention, Zen verdict), not self-judged quality.
