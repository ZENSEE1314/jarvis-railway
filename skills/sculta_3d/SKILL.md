# Sculta 3D (stripped)
Sculta (wrong-nebula/sculta, MIT, commit 36d0cfe 2026-12-29) code-built 3D modeling for AI agents, CPU WASM, no Blender/GPU. Installed stripped 2026-12-30 at Zen approval after scan.
## Kept
- `lib/index.mjs`, `lib/edge.mjs`, `wasm/sculta.wasm` (sha256 9e923607191d44b9928927f1a94df6a74a9fc29715e7d245ec73e5c5582c7fda), LICENSE.
## Stripped / never use
- Install scripts (curl|sh / irm|iex), npx/npm fetch, agent-setup paste, MCP server registration, HTTP server crate (TcpListener), Blender bridge subprocess (.blend/.fbx export, BLENDER_BIN), bench/LLM eval scripts, GitHub workflows.
- Production subprocess in upstream is only the Blender bridge; env reads are BLENDER_*/SCULTA_* config, no API keys. WASM strings: format namespaces only.
## Safe use
- Load local WASM file only; never pass a URL source (edge loader can fetch).
- Run sandboxed: `/opt/hatch/bin/run-sandboxed --input ~/workspace/custom-skills/sculta_3d --input render.mjs --input scene.sculta --output out.png -- node render.mjs render scene.sculta out.png 900 iso`
- Python-first pipeline: typed Python generates `.sculta` scenes per frame; small Node glue renders PNG; PIL/ffmpeg compose vertical video. Example: `~/workspace/reborn-wave-house/sculta-buddy-dec30/` (make_buddy.py, compose.py, render.mjs).
- Language: Z-up, `name = box/cyl/sphere/torus/capsule/ellipsoid/cone/text3d(...) | move/rot/mat(color,emissive,metallic)`. Views: iso/front/back/left/right/top/quad, labels=false.
## Limits (tested 2026-12-30)
- CAD/isometric look, white studio background, fixed views (no orbit camera), text3d small/garbled at distance — use clean overlay text instead.
- Good for location sets/props (stage, arch, disco, tables, sofa, bar) + simple Doluruu blob bounce/wave/neon pulse. Not Pixar characters, no rigging/lip-sync; keep character-library for people.
- Buddy test: 72 frames, 6s, 1080x1920, frame-checked.
