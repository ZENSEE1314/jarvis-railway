# Bloodshot Film Studio (safe equivalent)

From IG @brianthetechguy reel DhiPLI5BmRl (2026-12-30, Zen: "Use this
for video"): Bloodshot by Anomaly (OpenCode makers), free MIT code-first
film studio — write a film in code instead of clicking through Blender /
After Effects / Premiere; 3D, path tracing, simulation, 2D motion,
compositing, editing and sound in one codebase, each film a small native
binary, every frame deterministic and independently renderable, agent QA
checks frames on CPU before rendering, typed parameters adjustable
without recompiling. Upstream: github.com/anomalyco/bloodshot (0.1.0
early, no backward compatibility before 1.0, targets Blood 0.0.23,
macOS arm64 + Linux x86_64 builds, Linux needs x86-64-v3 CPU + FFmpeg 8).

**Upstream installed 2026-12-30** after Zen's explicit go-ahead
("Install Bloodshot upstream anyway, scan strip test"): stripped CLI
0.1.1 in `~/workspace/custom-skills/bloodshot_upstream/` — see its
SKILL.md. This file remains Muse's typed-Python method equivalent.

## Method (film as deterministic code)
1. **One program, frame = pure function of time.** Scene, camera, text,
   props and sound cues are code on one beat grid; any frame renders
   alone, same pixels every run, so stills at beats prove the film.
2. **Typed parameters** (dataclass: bounce, zoom, colours, timings) —
   tweak a look by changing a value, not rewriting scenes.
3. **Verify before render:** render stills at every scene change / text
   appearance first; check text fits its box, contrast, nothing clipped,
   faces clean; only then render the full film.
4. **Sound on the same clock:** BGM/foley cues placed by beat in code,
   loudness sane, fade out at the end.
5. **Face safety (Zen's standing rule):** original Pixar eyes/mouths
   untouched — no eye/mouth/blink/emotion overlays, no cel posterize
   (rejected ugly 2026-12-30), whole-body gentle motion, confetti/beams
   behind faces, glasses in hands or no glasses.
6. **Frame QA on the final file:** extract frames at scene/text/speaking
   moments, open full size, read every word, check Doluruu spelling,
   重声音屋 large, Level 1 only, WhatsApp/booking exact.

## Reborn use
- Cast: `~/workspace/reborn-wave-house/character-library/` (Kai, Luna,
  Leo, Mia, Noah, Ruby, Zara, Arif, Ravi, Sora + Doluruu), original
  nice Pixar cutouts only.
- Location: rich layered neon lounge plate, camera push/pan, beams and
  sparkles behind characters.
- Test film: `~/workspace/reborn-wave-house/bloodshot-dec30/`
  (verify-stills-first typed Python render).

## Honest limits
This equivalent is 2.5D code film (rigged cutouts + location plate), not
Bloodshot's path-traced 3D/simulation/rigging. True Bloodshot needs
Zen's approval to install upstream after the execution-risk flag; even
then it is pre-1.0 and may break films between versions. VM CPU has
AVX2/BMI2 and FFmpeg 9, so the Linux build is plausible, unproven.
