# Bloodshot Upstream (stripped install)

Zen approved 2026-12-30: "Install Bloodshot upstream anyway, scan strip
test" after the execution-risk flag on anomalyco/bloodshot.

## What was scanned
- Repo anomalyco/bloodshot, MIT, commit bfb26d3 (2026-12-29), 2,140
  files, 51 MB. Bloodshot 0.1.x early, no backward compatibility
  before 1.0, targets Blood 0.0.23.
- Scripts: no API-key/secret reads (only a compiler LOCK_TOKEN and a
  farm note rejecting credential files). Network only in
  install-toolchain.sh / install-oidn.sh / fetch-instruments.sh
  (curl HTTPS, SHA-256 verified per docs/setup.md). rm -rf only on
  staging/cache dirs inside the checkout. No sudo, no eval found in
  scripts/tools shell/JS/Python.

## What was installed (stripped)
- Official standalone Linux CLI 0.1.1 tarball from Anomaly Releases
  manifest, SHA-256 verified (81e318b5…decb1f), extracted to `bin/`
  with LICENSE + THIRD-PARTY-NOTICES. The curl|sh installer was NOT
  run; `bloodshot update` must not be used (no self-update).
- Upstream skill docs copied: `references/*.md`, `examples/*.blood`,
  LICENSE. Stripped / never copied or run: repo scripts/, tools/,
  .github workflows, farm/SSH transport, installers, MCP, hooks.
- Runtime libs in `lib/` (extracted locally, nothing system-installed):
  FFmpeg 8.1 shared libs (BtbN gpl-shared, sonames .62/.60/.9 the
  binary needs; VM FFmpeg 9 libs are .63 and do not load), libGLU,
  libexif, libOpenGL/libGLX/libGLdispatch (Ubuntu noble debs),
  Mesa llvmpipe Vulkan driver libvulkan_lvp + libLLVM-17, ICD json
  in `vulkan/lvp_icd.json`. VM has no GPU; llvmpipe is CPU Vulkan.

## Run it
```sh
~/workspace/custom-skills/bloodshot_upstream/bin/run-bloodshot.sh --version
~/workspace/custom-skills/bloodshot_upstream/bin/run-bloodshot.sh demo copper_relay --still out.png --at f92
~/workspace/custom-skills/bloodshot_upstream/bin/run-bloodshot.sh project init in.mp4 -o edit.json --rate 30 --size 1080x1920
~/workspace/custom-skills/bloodshot_upstream/bin/run-bloodshot.sh project render edit.json -o out.mp4
~/workspace/custom-skills/bloodshot_upstream/bin/run-bloodshot.sh qa --frames frames-dir --fps 1 --json
~/workspace/custom-skills/bloodshot_upstream/bin/run-bloodshot.sh sheet --in frames-dir --count 8 --cols 4 --tile-w 270 --labels --out sheet.png
```
Wrapper sets LD_LIBRARY_PATH + VK_ICD_FILENAMES only; no PATH/config
changes, no network.

## Verified 2026-12-30 on this VM
- `bloodshot --version` → 0.1.1; `probe --json` OK.
- `demo copper_relay --still f92` rendered 1920×1080 PNG via
  llvmpipe (needs the ICD; without it: "No suitable graphics
  adapter found").
- `demo celadon` path-traced still did not finish in 120 s on CPU —
  3D path tracing is slow here; use low SPP/small size or GPU PC.
- Buddy Pixar test: `project init/validate/render` of the Buddy cast
  film → 12 s 1080×1920 H.264+AAC, `qa` picture passed (0 flash
  violations), `sheet` contact sheet from frames OK.
  `sheet --in file.mp4` fails: Bloodshot calls ffmpeg with `-vsync`,
  removed in VM FFmpeg 9 — extract frames first, sheet the folder.
- Test output: `~/workspace/reborn-wave-house/bloodshot-upstream-dec30/`

## Limits (honest)
- Standalone CLI = viewer/demo/project/qa/sheet/measure/performance.
  Writing new Blood films needs the source build: Blood toolchain
  download + wgpu-native + glslc + FFmpeg 8 dev headers — not
  installed; do that only if Zen wants authoring in Blood.
- Character performance/mocap commands exist but untested here.
- Face safety still applies: original Pixar eyes/mouths, no
  overlays, no cel posterize, frame QA full-size before delivery.
