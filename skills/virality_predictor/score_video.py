#!/usr/bin/env python3
"""Local first-15s hook/hold scorer (free, CPU, ffmpeg only).

Not TRIBE v2 / Higgsfield: measures cuts, motion, brightness/contrast and
audio energy per second as a relative variant filter. Real retention decides.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def probe(path: Path) -> dict:
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", str(path)], text=True)
    return json.loads(out)


def frame_stats(path: Path) -> list[dict]:
    cmd = ["ffmpeg", "-v", "info", "-t", "15", "-i", str(path),
           "-vf", "fps=2,scale=64:114,signalstats,metadata=print",
           "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    frames: list[dict] = []
    cur: dict = {}
    for line in err.splitlines():
        if "frame:" in line and "pts_time:" in line:
            if cur:
                frames.append(cur)
            cur = {"t": float(line.split("pts_time:")[1].split()[0])}
        for key in ("YAVG", "YDIF", "YMIN", "YMAX"):
            if f"lavfi.signalstats.{key}=" in line:
                cur[key] = float(line.rsplit("=", 1)[1])
    if cur:
        frames.append(cur)
    return frames


def audio_rms(path: Path) -> float | None:
    cmd = ["ffmpeg", "-v", "info", "-t", "15", "-i", str(path),
           "-af", "astats=metadata=1:reset=0", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    vals = [float(l.rsplit("=", 1)[1]) for l in err.splitlines()
            if "RMS_level=" in l and "inf" not in l]
    return round(vals[-1], 1) if vals else None


def score(path: Path) -> dict:
    info = probe(path)
    dur = float(info["format"]["duration"])
    frames = frame_stats(path)
    diffs = [f.get("YDIF", 0.0) for f in frames]
    cuts = sum(1 for d in diffs if d > 12)
    motion = sum(diffs) / max(len(diffs), 1)
    contrast = sum(f.get("YMAX", 0) - f.get("YMIN", 0)
                   for f in frames) / max(len(frames), 1)
    hook_motion = sum(diffs[:6]) / max(len(diffs[:6]), 1)
    rms = audio_rms(path)
    hook = min(100, round(35 + hook_motion * 4 + (15 if rms and rms > -35 else 0)))
    hold = min(100, round(30 + cuts * 6 + motion * 3))
    total = round(hook * 0.55 + hold * 0.45)
    peak_t = frames[diffs.index(max(diffs))]["t"] if diffs else 0.0
    return {"file": path.name, "duration_s": round(dur, 1),
            "viral_score_local": total, "hook_score_0_3s": hook,
            "hold_score": hold, "peak_second": peak_t,
            "cuts_first_15s": cuts, "mean_motion": round(motion, 2),
            "mean_contrast": round(contrast, 1), "audio_rms_db": rms,
            "note": "relative local filter only; not TRIBE/Higgsfield, "
                    "real 24-48h retention decides"}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(score(Path(arg)), indent=1))
