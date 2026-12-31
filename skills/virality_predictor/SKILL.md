# Virality Predictor (safe equivalent)

Source: IG @cookin.code reel 2026-12-30: Higgsfield Virality Predictor via
Claude Code/MCP. Zen: "Use this to see my ig n tiktok."

## Reality check
- Higgsfield tool, beta: upload <=15s clip, get viral score /100, hook score
  (first 3s), hold rate, peak second, modeled brain-region bars
  (visual/auditory/language/attention/memory). It is a model estimate, not a
  brain measurement and not a viral guarantee; no published accuracy.
- Reel claims "free Claude Code plugin / 85+ goes viral" are marketing: MCP/CLI
  route needs a Higgsfield account, reportedly paid plan + credits. Do not
  comment/DM/signup, do not connect MCP or spend credits without Zen approval.

## Recheck 2026-12-31: "another free local model"?
- Reel transcript/caption/on-screen text rechecked in full: creator names ONLY
  Higgsfield Virality Predictor ("free Claude Code plugin", brain-data claim,
  comment VIRAL/Hack for DM). No other/local model is mentioned in the reel;
  first ~500 comments are link-in-bio replies, no model named.
- The free local brain model in this class is Meta FAIR **TRIBE v2**
  (github.com/facebookresearch/tribev2, HF facebook/tribev2): predicts fMRI
  cortical response to video/audio/text. Independent coverage reports
  Higgsfield's brain map may be TRIBE v2-based; Higgsfield has not confirmed.
- Why not installed/run here: CC BY-NC 4.0 = non-commercial only (Reborn promo
  is commercial, so no legal use for Zen's marketing); gated Llama-3.2-3B +
  w2v-bert downloads ~9GB total; expects NVIDIA GPU (CPU ports exist for
  Apple Silicon, slow); VM has no GPU / ~6GB RAM. Do not download weights or
  accept gated terms without Zen approval; even then research/non-commercial
  experiments only, never client/venue promo decisions as a paid service.
- Route if Zen wants it on his GPU PC: Python 3.12 venv, clone tribev2,
  pip install -e ., HF login + Llama access, TribeModel.from_pretrained,
  get_events_dataframe(video) -> predict. Output is cortical activation,
  not a viral score; any 0-100 mapping is our own heuristic.

## Safe equivalent used here
- `score_video.py` (same folder): free CPU ffmpeg scorer, first 15s cuts/
  motion/contrast/audio -> local viral/hook/hold scores + peak second.
  Test 2026-12-31 on reborn-open-gen-ai-test-dec30.mp4: 85 total, hook 73,
  hold 100, peak 10.0s, 12 cuts, no audio stream detected (add voice/music).
  Relative variant filter only.
Score every Reborn cut locally before posting (first 15s):
- Hook 0-3s: subject + promise visible frame 1, big readable text, motion starts
  immediately, no logo-only intro, no text over faces.
- Hold: new visual beat every 1.5-2.5s, captions burned in, payoff/CTA by end,
  loop-friendly last frame.
- Channels: visual (contrast, face/Doluruu size), auditory (voice/music starts
  at 0s), language (one idea, <=7 words on screen per beat), attention (cuts,
  zoom, gesture), memory (one repeatable phrase/character).
- Compare 2-3 hook variants only; change first 3s, keep rest identical.
- After posting, judge by real IG/TikTok retention/views at 24-48h, not score.

## Account audit baseline (2026-12-30)
- @zensee1314: connected, no reels in last 30d insights, 0 posts returned.
- @rebornwavegroup: public, not connected. Recent reels mostly 114-1,382 views,
  0-6 likes; outlier 19,000 views (20 Dec, 5-storey/S$1 drinks hook) and
  1,382 (24 Dec). Lesson: concrete offer/venue hook >> event recap captions;
  comments near zero -> add question/CTA, reply fast, pin comment.
- TikTok @reborn.wave.group: not found in public web search; needs Zen link or
  analytics screenshot for a real audit. No login bypass.
