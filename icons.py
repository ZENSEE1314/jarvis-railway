"""App icons drawn with the standard library only: a glowing arc-reactor orb on a dark background."""
import math
import struct
import zlib
from functools import lru_cache


def _png(width: int, height: int, rows: bytes) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


@lru_cache(maxsize=8)
def orb_icon(size: int) -> bytes:
    """Square PNG. The orb fills about 60% of the width, which keeps it inside the 'maskable' safe zone."""
    center, radius = (size - 1) / 2, size * 0.30
    rows = bytearray()
    for y in range(size):
        rows.append(0)
        for x in range(size):
            d = math.hypot(x - center, y - center)
            glow = max(0.0, 1 - d / (size * 0.5))
            r, g, b = 10 + 8 * glow, 12 + 40 * glow, 18 + 70 * glow           # dark navy, lighter near the middle
            if d < radius * 1.55:                                              # soft outer glow
                k = 1 - (d - radius) / (radius * 0.55) if d > radius else 1
                k = max(0.0, min(1.0, k)) ** 2
                r, g, b = r + (0 - r) * k * 0.7, g + (150 - g) * k * 0.7, b + (200 - b) * k * 0.7
            if d <= radius:                                                    # the orb: bright core, cyan edge
                t = d / radius
                hx, hy = (x - (center - radius * 0.35)), (y - (center - radius * 0.35))
                spec = max(0.0, 1 - math.hypot(hx, hy) / (radius * 0.7)) ** 2
                r = 0 + 70 * (1 - t) + 255 * spec * 0.55
                g = 120 + 110 * (1 - t) + 255 * spec * 0.55
                b = 190 + 55 * (1 - t) + 255 * spec * 0.55
            ring = abs(d - radius * 1.25)                                      # thin outer ring
            if ring < max(1.0, size * 0.006):
                r, g, b = 0, 200, 235
            rows += bytes((min(255, int(r)), min(255, int(g)), min(255, int(b))))
    return _png(size, size, bytes(rows))
