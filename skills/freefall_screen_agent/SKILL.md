---
name: freefall_screen_agent
description: Freefall (stripped, method only) — voice/screen agent loop for Jarvis PC control
---
# Freefall Screen Agent (stripped)
Source: Zen 2026-12-31 -> github.com/walidboulanouar/freefall, MIT, v0.6.0 (2026-12-30), commit fa158a3.
Upstream NOT run/installed: clone flagged execution-risk; installer is curl|sh, Windows MSI/Linux AppImage unsigned, Mac ad-hoc/not notarized. Cloud models need own API keys (OpenAI/Anthropic/Gemini/OpenRouter, ~$0.01/task claimed); local Ollama/LM Studio free. Screen+voice go to chosen provider. Method only, own code.

## Loop (Jarvis / PC tasks)
1. Consent scope: whole screen vs private single-app; say what leaves PC and to whom before first frame. Local model = nothing leaves.
2. Dry run first: screenshot -> plan steps -> show target points, click nothing. Zen confirms.
3. Act one step: move/click/type/scroll, then fresh screenshot. Never batch blind clicks.
4. Verify: check destination/file saved/result visible before reporting success; false-done is failure.
5. Fast decider: cheap/local check for risk + done; big model only plans.
6. Kill switch: Esc x2 / real mouse-keyboard input pauses agent immediately.

## Guardrails (never strip)
- Confirm before irreversible: send message/email, delete, purchase/payment, enter credentials, quit/close.
- Password fields: never read/type/send values; black out in frames; if unsure, send no frame.
- Keys env/Keychain only, never in code/chat/logs; logs record names not values, typed text length only.
- A cloned repo's config cannot loosen safety/confirmations/providers.
- Upstream Freefall app/installer/keys only with Zen explicit approval after risk+cost stated; verify SHA256SUMS if ever downloaded.
