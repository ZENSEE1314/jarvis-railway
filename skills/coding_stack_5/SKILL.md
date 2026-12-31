# Coding Stack 5 (stripped)

From TikTok @insiderforce 2026-12-31, Zen: "Use this to do all the coding".
Reel: "Top 5 Free Claude Code Plugins Every Vibe Coder Needs Before They Ship"
1. Playwright MCP — browser control, click flows, catch broken
2. Supabase — build/manage database from terminal
3. VibeSec — hacker-view security review
4. SkillUI — extract website design system to match
5. Context7 — current library docs, no outdated training data

## Reconciliation with Python-first rule (Zen 2026-12-30)
- This stack is the *workflow around* coding, not a language change.
- New scripts/automation/agent tools: still Python first (python_agent_coding).
- Existing repos keep stack (POS/rebornwavegroup TS/JS, frontend JS/TS).
- Apply the 5 checks to every coding deliverable, in the repo's own language.

## The 5 checks, every coding task
1. **Context7 / current docs**: before using a library API, verify current
   version/docs (official docs / web search). Never code from stale memory
   for fast-moving APIs. Note version checked in report.
2. **SkillUI / design match**: when UI work, extract/match existing design
   tokens first (colors, fonts, spacing, components from repo/reference),
   don't invent a new look. Check text fits boxes, mobile width.
3. **Supabase / database safety**: schema changes = migration file, reviewed,
   reversible where possible; RLS/permissions checked; never point an agent
   MCP at production DB with write access; read-only + project-scoped first;
   secrets env-only, never in code/chat/GitHub.
4. **VibeSec / security review**: before ship, attacker-view pass — authz on
   every endpoint, input validation, secrets scan, dependency risk, rate
   limits, error leakage. Scoped to Zen's own systems only; no offensive
   toolkits as general skills. Report = checklist, not guarantee.
5. **Playwright / browser test**: click through main flows desktop + mobile,
   console errors, screenshot/frame QA before claiming done. Merged ≠ live
   ≠ venue-tested; report each separately.

## Stripped / not installed
- No upstream MCP servers, npm packages, hooks, or installers were run.
  Playwright MCP / Supabase MCP / Context7 MCP connect external services and
  may need accounts/API keys/OAuth — only with Zen explicit approval, cost
  and access scope stated first. Supabase MCP on production = read-only,
  project-scoped, or not at all.
- VibeSec/SkillUI upstream code not run; method only, own Python auditor
  `audit.py` in this folder (secrets/TODO/design-token scan, stdlib only).
- Reel's "Comment HUMAN for ebook" funnel not used; no comment/DM/signup.

## Auditor
`python3 audit.py <project-dir>` — scans text files for secret-like strings
(redacted), TODO/FIXME, extracts CSS color/font tokens, prints ship checklist.
