# Cell-Shaded 3D Characters (safe equivalent)

From IG @tonistelk reel Dg7WSvWy7Fn (2026-12-30, Zen: "Use cell shaded 3D
for my character"): "9 Claude Animation Styles", style 2 = Cel-Shaded 3D
(bright cartoon). Prompts gated behind comment "ANIMATION" — not commented,
not obtained. This is Muse's own method, no upstream code/scripts/hooks.

## Method (typed Python, CPU, PIL/numpy only)
Script: `cel_shade.py` in this folder.
1. Smooth the cutout (median + slight blur) to kill photo gradients.
2. Posterize in HSV: value -> 5 flat bands, saturation boosted + quantized.
   Flat colour areas with hard light/shadow steps = cel look.
3. Ink outline: alpha silhouette edge dilated, drawn near-black.
4. Internal ink: strong luminance edges only, thin, darkened — hair/clothes
   separation without touching faces.
5. Face safety (Zen's standing rule): NO eye/mouth/blink overlays ever.
   Original eyes and mouth stay; posterize is gentle enough to keep them
   clean. Emotion overlays OFF (`emotion="none"` in character library).

## Reborn use
- Cel cutouts: `~/workspace/reborn-wave-house/character-library/cell-shaded/`
  (10 named cast + Doluruu). Rig reuse: point `characters.LIB` at that
  folder, same presets (walk/dance/wave/toast/sing/talk), per-character
  movement personality kept.
- Backgrounds: flat cel bands too — solid neon shapes, hard shadow shapes,
  ink outlines, no gradients except sky glow behind characters.
- Text: clean bold, inside boxes, gold 重声音屋, Level 1 only.
- Frame QA every render: eyes/mouth full-size, text in boxes, props in hands.

## Honest limits
2.5D cel-shaded cutouts with rigged motion, not true 3D models with a toon
shader. True cel 3D needs Blender/GPU PC (Jarvis route) or paid video model.

## Update 2026-12-30 — nice cel cast (Zen rejected posterize version)
Do NOT posterize Pixar cutouts (blotchy/ugly). Redraw cast with image model in cel-shaded 3D anime-game style (smooth two-tone shading, ink outline, clean faces), cut out on solid bg, rig with capped arm angles. Reusable cutouts: `~/workspace/reborn-wave-house/character-library/cel3d/*.png`; renderer `~/workspace/reborn-wave-house/cel3d-dec30/render_cel3d.py`.
