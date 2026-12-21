#!/usr/bin/env python3
"""Generate tiny valid PNG test images for the r72 vision probe (no deps)."""
import struct, zlib, sys

def png(path, w, h, pixel):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(pixel(x, y, w, h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(sig)
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
        f.write(chunk(b"IEND", b""))

def quad(x, y, w, h):
    # left half pure red, right half pure blue; white horizontal stripe through the middle
    if abs(y - h // 2) < max(2, h // 10):
        return (255, 255, 255)
    return (255, 0, 0) if x < w // 2 else (0, 0, 255)

def circle(x, y, w, h):
    # blue background with a centered red square and yellow dot
    cx, cy = w / 2, h / 2
    r = min(w, h) * 0.35
    if abs(x - cx) < r and abs(y - cy) < r:
        return (255, 0, 0)
    if (x - cx) ** 2 + (y - cy) ** 2 < (r * 0.35) ** 2:
        return (255, 255, 0)
    return (0, 0, 255)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "tools/ref"
    png(out + "/r72_vision_test.png", 896, 896, quad)
    png(out + "/r72_vision_test64.png", 64, 64, quad)
    png(out + "/r72_vision_test_circle.png", 896, 896, circle)
    png(out + "/r72_vision_test_wide.png", 896, 448, quad)
    print("wrote 4 PNGs to", out)
