"""Cel-shade a character cutout: flat HSV bands + ink outline, face untouched.

Typed Python per Zen's python_agent_coding rule. PIL/numpy only, CPU.
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def _posterize_hsv(rgb: np.ndarray, bands: int = 5) -> np.ndarray:
    """Quantize value into flat bands, boost+quantize saturation, keep hue."""
    flat = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    hsv = np.array([colorsys.rgb_to_hsv(*px) for px in flat], dtype=np.float32)
    # value: hard cel steps, lifted shadows so faces stay bright
    v = hsv[:, 2]
    stepped = np.floor(v * bands) / bands + 0.5 / bands
    hsv[:, 2] = np.clip(stepped * 1.06 + 0.03, 0.0, 1.0)
    # saturation: boost then 4 steps
    s = np.clip(hsv[:, 1] * 1.30, 0.0, 1.0)
    hsv[:, 1] = np.floor(s * 4) / 4 + 0.125
    hsv[:, 1] = np.where(hsv[:, 1] > 1.0, 1.0, hsv[:, 1])
    out = np.array([colorsys.hsv_to_rgb(*px) for px in hsv], dtype=np.float32)
    return (out.reshape(rgb.shape) * 255).astype(np.uint8)


def _edges(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)
    gx[:, 1:-1] = gray[:, 2:].astype(np.float32) - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :].astype(np.float32) - gray[:-2, :]
    return np.hypot(gx, gy)


def cel_shade(src: Path, dst: Path) -> None:
    im = Image.open(src).convert("RGBA")
    alpha = im.split()[3]
    smooth = im.convert("RGB").filter(ImageFilter.MedianFilter(5))
    smooth = smooth.filter(ImageFilter.GaussianBlur(1.2))
    rgb = _posterize_hsv(np.asarray(smooth))
    out = np.dstack([rgb, np.asarray(alpha)]).astype(np.uint8)

    # internal ink: strong luminance edges only, inside the silhouette
    gray = rgb.mean(axis=2)
    edge = (_edges(gray) > 95) & (np.asarray(alpha) > 200)
    edge_img = Image.fromarray((edge * 255).astype(np.uint8)).filter(
        ImageFilter.MaxFilter(3))
    edge = np.asarray(edge_img) > 0
    out[edge, :3] = (out[edge, :3] * 0.35).astype(np.uint8)

    # silhouette ink outline
    sil = Image.fromarray(np.asarray(alpha)).filter(ImageFilter.MaxFilter(7))
    ring = (np.asarray(sil) > 40) & (np.asarray(alpha) <= 200)
    out[ring] = (26, 18, 38, 255)

    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, "RGBA").save(dst)


if __name__ == "__main__":
    lib = Path.home() / "workspace/reborn-wave-house/character-library"
    names = ["kai", "luna", "leo", "mia", "noah", "ruby", "zara", "arif",
             "ravi", "sora", "doluruu"]
    for name in names:
        cel_shade(lib / f"{name}.png", lib / "cell-shaded" / f"{name}.png")
        print("cel", name)
    print("done", len(names))
