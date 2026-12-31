# Open Generative AI (stripped, method only)

Source: IG @robin_linkerpro reel 2026-12-30 pointing to Anil-matcha/Open-Generative-AI
(MIT, v2.1.0, ~40k stars claimed). Zen 2026-12-30: "Use this for all video."

## What it actually is
- A self-hosted studio UI (Next.js + Electron) wrapping many models: Image, Video,
  Lip Sync, Audio/Music, Cinema, Workflow studios.
- Cloud models run through MuAPI with the user's own API key = pay per use.
  Kling/Veo/Sora class models are NOT free.
- Only local open models are free, and only in the desktop app on a machine with
  enough RAM/GPU (sd.cpp image; Wan2GP for larger image/video). This VM has no GPU.
- Unsigned/not-notarized installers; source install runs submodule + npm scripts.

## Stripped install decision (2026-12-30)
Upstream clone flagged by execution-risk check. Do NOT run/install/build upstream
code, installers, or npm scripts, and do not add MuAPI/Higgsfield keys, without
Zen explicitly approving that exact step after the risk is stated. No comment/DM/
signup for gated links. This skill is the safe method equivalent.

## Standing rule for all Zen videos
Route every video job through this studio checklist first:
1. Pick studio: Image (start frame) -> Video (animate) -> Lip Sync (talking) ->
   Audio (voice/music) -> Workflow (chain) -> edit/QA.
2. Free path first: code-rigged characters (character-library), Pillow/Remotion/
   CineCode render, local TTS/earshot, phone-GPU clips Zen generates, LatentSync
   samples. State plainly when a shot needs a paid cloud model or Zen's GPU PC.
3. Paid path only with Zen's explicit go-ahead + his own key via secure entry,
   never a key in chat/code. Quote cost before generating.
4. Reborn rules still win: real Doluruu image, named cast, purple/gold or neon
   poster theme, gold logo, clean text inside boxes, speaker-only mouth, original
   eyes, pure English voice when English asked, Level 1 only, no invented offers.
5. Score the first 15s with virality_predictor skill before delivery; fix hook
   first, inspect frames full-size, never claim "fixed" without frame QA.
