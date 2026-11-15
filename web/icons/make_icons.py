# Draws the app icons (shapes only, no font): a white speech bubble with three sound bars on the app's green.
# Writes web/icons/icon-192.png, icon-512.png (rounded, for "any"), icon-maskable-512.png (full bleed, content in the safe zone),
# apple-touch-icon.png (180, full bleed: iOS rounds it) and favicon-32.png.
# Usage: pixi run python web/icons/make_icons.py
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
GREEN = (47, 111, 98, 255)   # --accent of the page
WHITE = (255, 255, 255, 255)
SCALE = 4                    # draw large, then shrink, for smooth edges


def draw(size, rounded, content=0.62):
    s = size * SCALE
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if rounded:
        d.rounded_rectangle([0, 0, s - 1, s - 1], radius=int(s * 0.22), fill=GREEN)
    else:
        d.rectangle([0, 0, s - 1, s - 1], fill=GREEN)
    # speech bubble, centred in a box of `content` x the icon size
    box = s * content
    x0, y0 = (s - box) / 2, (s - box * 0.94) / 2  # bubble (0.74) plus tail (0.2) centred together
    bw, bh = box, box * 0.74
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=int(bh * 0.28), fill=WHITE)
    tail = [(x0 + bw * 0.24, y0 + bh - 2), (x0 + bw * 0.24, y0 + bh + box * 0.2), (x0 + bw * 0.46, y0 + bh - 2)]
    d.polygon(tail, fill=WHITE)
    # three sound bars
    bar_w, gap = bw * 0.11, bw * 0.09
    heights = [0.34, 0.56, 0.34]
    total = 3 * bar_w + 2 * gap
    cx, cy = x0 + (bw - total) / 2, y0 + bh / 2
    for i, h in enumerate(heights):
        bx = cx + i * (bar_w + gap)
        half = bh * h / 2
        d.rounded_rectangle([bx, cy - half, bx + bar_w, cy + half], radius=int(bar_w / 2), fill=GREEN)
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    draw(192, rounded=True).save(HERE / "icon-192.png")
    draw(512, rounded=True).save(HERE / "icon-512.png")
    draw(512, rounded=False, content=0.5).save(HERE / "icon-maskable-512.png")  # Android masks to a circle: keep inside 80%
    draw(180, rounded=False, content=0.56).save(HERE / "apple-touch-icon.png")
    draw(32, rounded=True, content=0.7).save(HERE / "favicon-32.png")
    for p in sorted(HERE.glob("*.png")):
        print(p.name, p.stat().st_size, "bytes")
