---
name: steal_upstream
description: Upstream melvynx/video-agent-skills `steal` skill (MIT), installed 2026-12-29 at Zen's explicit approval after execution-risk flag, stripped of all executable code. Measures a reference reel's editing style with ffmpeg (contact sheets, hard cuts, spectrogram beat/SFX, subject size/zooms), writes a style sheet, remakes with Zen's original content, compares frame by frame. Engine, setup, sync scripts, hooks, Treg and ElevenLabs/API-key sections were NOT installed.
---

# Steal (upstream, stripped)

Source: https://github.com/melvynx/video-agent-skills `skills/steal/SKILL.md`
+ `references/learnings.md`, MIT License (see LICENSE, Copyright (c) 2026
Melvyn Malherbe). Installed 2026-12-29 after Zen explicitly approved
scan/strip/install/test despite the execution-risk flag.

## What was stripped (scan result, 544 files in bundle)
NOT copied, NOT run: the `short-editing` render engine (30 .js/.mjs files
using child_process/spawn, process.env/.env, npm install, sudo, eval),
`scripts/sync-engine.mjs` (spawn/chmod), studio-setup, youtube/vox scripts,
example HTML/JS, fonts/icons/music assets, and every hook. In this skill
text: the Treg download route and the ElevenLabs audio-isolation /
sound-generation curl blocks (API keys, credits) are removed — judge music
level on the spectrogram instead. No upstream code runs; only ffmpeg/
ffprobe commands below, run by Muse, on files Zen supplies or links he
gives (read via Instagram/TikTok connectors first; no comment/DM/signup
to obtain gated files).

## Method (upstream)
Read `references/learnings.md` before starting — each rule comes from a
rejected copy.

1. **Get the reference**: local file Zen supplies, or read the link's
   caption/transcript/on-screen text via connectors. Study 2–3 reels of
   the same format when possible; one reel can be the exception.
2. **Measure — three passes, never eyeball alone:**
   - Frames/cuts:
     `ffmpeg -i reel.mp4 -vf "fps=2,scale=270:480,tile=8x3:padding=4:color=black" sheet-%02d.jpg`
     `ffmpeg -i reel.mp4 -vf "scdet=threshold=12" -an -f null -` → cut times;
     seconds/shot = duration / (cuts + 1). Read every sheet: layouts,
     captions (font feel, case, size, position, emphasis), boards/images
     and when they land, hook (first 2s), CTA (last 3s), grade.
   - Sound: `ffmpeg -i reel.mp4 -lavfi "showspectrumpic=s=3000x500:legend=0:scale=log:stop=11000" spectrum.png`
     Cut at t sits at x = 3000×t/duration. Thin bright vertical = click,
     wide/low = boom, rising smear = whoosh, dark gap = beat drop-out.
     BPM = regular low strokes per 10s × 6. Note music start, which event
     gets which sound, music level under voice (spectrogram judgement).
   - Zooms: subject/face height as % of frame on ~10 tiles; jump at cut =
     reframing, jump inside shot = punch-in, slow growth = push. Our
     numbers must sit inside the original's — no more jumps, never bigger.
3. **Write the style sheet** (STYLE.md): cuts, framing, captions, boards,
   sound, grade (ffmpeg chain), left-out items — each line a value plus
   the measurement behind it.
4. **Remake with original assets only** — style/structure inspiration,
   never the creator's footage, character, music, logos, or exact script.
   Reborn guardrails: real Doluruu (spelling checked), gold logo,
   重声音屋 large, clean readable text inside boxes, Level 1 only,
   no invented offers/prices/closing, pure English voice unless Zen
   says otherwise, BGM under voice. Render with existing stack
   (Remotion / CineCode / Every Frame / Pillow+ffmpeg).
5. **Compare before showing**: contact sheets of reference structure vs
   copy tile by tile (type size/weight, board size, grade, hard cuts,
   captions off mouth, nothing upside down); spectrogram of copy — hits
   on cuts, beat level under voice. Fix every gap before showing Zen.
6. **Deliver**: what was measured (s/shot, BPM, music level, zooms),
   what was copied, what was left out and why, where the style lives.
   Log every Zen rejection into the style sheet.

## Limits
- Code-drawn 2.5D; photoreal/talking-human needs GPU or paid key (fal.ai).
- One reference = one style sample; "1:1 copy" claims are marketing.
