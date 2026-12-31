#!/usr/bin/env python3
"""Watch a video free/local: frames + contact sheet + audio extract.
Safe equivalent of ScrapeCreators+Supadata+Claude Video Vision stack.
No API keys, no downloads of private/login content: input is a local file
Zen supplied or a public file already fetched by approved tools.
Usage: watch.py VIDEO OUTDIR [--every SECONDS] [--max-frames N]
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True)

def probe(video: Path) -> dict:
    r = run(["ffprobe","-v","error","-show_entries","format=duration","-show_entries","stream=codec_type,width,height","-of","json",str(video)])
    return json.loads(r.stdout or "{}")

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("outdir")
    ap.add_argument("--every", type=float, default=2.0); ap.add_argument("--max-frames", type=int, default=24)
    a = ap.parse_args(); video, out = Path(a.video), Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    if not video.is_file(): print(f"missing {video}"); return 2
    info = probe(video); dur = float(info.get("format",{}).get("duration",0) or 0)
    every = max(a.every, dur / a.max_frames) if dur else a.every
    run(["ffmpeg","-y","-v","error","-i",str(video),"-vf",f"fps=1/{every:.3f},scale=360:-1",str(out/"f%03d.jpg")])
    frames = sorted(out.glob("f*.jpg"))
    # contact sheet 4 cols via ffmpeg tile on extracted frames is complex; use PIL if present
    sheet = None
    try:
        from PIL import Image, ImageDraw
        if frames:
            ims = [Image.open(f).convert("RGB") for f in frames]
            w,h = ims[0].size; cols=4; rows=(len(ims)+cols-1)//cols
            sheet_im = Image.new("RGB",(cols*w, rows*(h+18)),"white"); d=ImageDraw.Draw(sheet_im)
            for i,im in enumerate(ims):
                x,y=(i%cols)*w,(i//cols)*(h+18); sheet_im.paste(im,(x,y+18)); d.text((x+4,y+3),f"{i*every:.1f}s",fill="black")
            sheet = out/"contact-sheet.jpg"; sheet_im.save(sheet,quality=85)
    except Exception as e: print(f"sheet skipped: {e}")
    has_audio = any(s.get("codec_type")=="audio" for s in info.get("streams",[]))
    if has_audio: run(["ffmpeg","-y","-v","error","-i",str(video),"-vn","-ac","1","-ar","16000",str(out/"audio.wav")])
    manifest={"video":str(video),"duration_s":round(dur,2),"every_s":round(every,2),"frames":[f.name for f in frames],
              "contact_sheet":str(sheet) if sheet else None,"audio_wav":str(out/"audio.wav") if has_audio else None,
              "transcript":"use local whisper if installed, else captions/metadata from source page; never paid API without Zen approval"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2)); return 0

if __name__=="__main__": sys.exit(main())
