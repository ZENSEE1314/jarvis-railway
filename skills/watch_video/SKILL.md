# Watch Video (safe equivalent)

Source: TikTok @jonmacofficial 2026-12-31 (vt.tiktok.com/YSJBJxDH9o):
"ChatGPT/Claude can't watch videos? Give them 3 tools: 1 Scrape Creators
pulls video file IG/TikTok/YouTube, 2 Supadata grabs data/metadata,
3 Claude Video Vision free GitHub breaks into still frames. Send competitor
tutorial/viral reel, tell it watch, saves learned as reusable skills."
Zen: "Download this too" (Muse + Jarvis).

## Reality / scan
- ScrapeCreators + Supadata: account + API key, free credits then pay-per-use.
  NOT signed up, no keys, no credits spent. Only with Zen explicit approval.
- Claude Video Vision (jordanrendric/claude-video-vision, MIT): Claude Code
  plugin, ffmpeg frames + transcript (local Whisper or Gemini/OpenAI API).
  Upstream plugin/hooks/installers not run here.
- Community/link-in-bio funnel not used; no comment/DM/signup.

## Safe equivalent used here (free, local)
`watch.py VIDEO OUTDIR [--every 2] [--max-frames 24]` — typed Python stdlib
+ ffmpeg/PIL: probe duration/streams, extract timestamped frames, build
labelled contact sheet, extract 16kHz mono audio.wav for local Whisper,
write manifest.json. Then agent reads contact sheet + frames full-size,
transcript from local whisper/captions/source metadata, summarises
second-by-second: on-screen text, cuts, demo steps, hook/CTA.
Turn lessons into a reusable skill only with original content; never copy
creator footage/music/script verbatim for Reborn promo.
Public/supplied videos only; no login bypass, no private scraping.

## Jarvis
Same skill bundled into jarvis-railway `skills/watch_video/` so Jarvis on
Zen PC (GPU) can watch local files the same way, free models only.

## Test
2026-12-31 on reborn-open-gen-ai-test-dec30.mp4 — see manifest in
~/workspace/watch-video-test-dec31/.
