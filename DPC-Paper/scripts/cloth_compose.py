"""Compose the cloth renders (scripts/blender_cloth.py) into tex/fig/cloth_dress.jpg.

All takes at the same scale (pixels per metre from the logged orthographic extent), feet on
one line, white background, packed as close as the silhouettes allow (shadows may overlap).

    python scripts/cloth_compose.py
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image

PAPER = Path(__file__).resolve().parents[1]
R = PAPER / "renders"
OUT = PAPER / "tex" / "fig" / "cloth_dress.jpg"
GAP = 0.03            # space between the silhouettes, fraction of the tallest figure
WIDTH = 3000          # output width in pixels

extent = {}
for line in (R / "cloth.log").read_text(encoding="utf-8", errors="ignore").splitlines():
    m = re.match(r"wrote (.*?) \|.*\| hor ([\d.]+) ver ([\d.]+)", line)
    if m:
        extent[Path(m.group(1)).name] = (float(m.group(2)), float(m.group(3)))
names = sorted(extent)
assert names, "no renders in the log"

images = []
for name in names:
    im = Image.open(R / "cloth" / name).convert("RGBA")
    hor, ver = extent[name]
    per_metre = im.height / ver if hor <= ver else im.width / hor
    images.append((im, per_metre))
target = min(p for _, p in images)
crops = []
for im, per_metre in images:
    s = target / per_metre
    if s != 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    alpha = im.getchannel("A").point(lambda v: 255 if v > 6 else 0)
    crops.append(im.crop(alpha.getbbox()))

tallest = max(c.height for c in crops)
margin = round(GAP * tallest)


def solid(c):
    """Per row of the common canvas height: leftmost / rightmost opaque pixel (shadows ignored)."""
    a = np.asarray(c.getchannel("A")) > 128
    rows = np.zeros((tallest, a.shape[1]), bool)
    rows[tallest - c.height:] = a
    has = rows.any(1)
    left = np.where(has, rows.argmax(1), 10 ** 9)
    right = np.where(has, a.shape[1] - 1 - rows[:, ::-1].argmax(1), -10 ** 9)
    return left, right


# Each figure moves left until its silhouette is `margin` from the figures before it.
xs, edge = [], np.full(tallest, -10 ** 9)
for c in crops:
    left, right = solid(c)
    x = 0 if not xs else int(max(0, np.max(edge - left) + margin))
    xs.append(x)
    edge = np.maximum(edge, np.where(right > -10 ** 9, right + x, -10 ** 9))
width = max(x + c.width for x, c in zip(xs, crops))
canvas = Image.new("RGBA", (width, tallest), (255, 255, 255, 255))
for x, c in zip(xs, crops):
    canvas.alpha_composite(c, (x, tallest - c.height))         # feet (shadow) on one line
canvas = canvas.convert("RGB")
canvas = canvas.resize((WIDTH, round(canvas.height * WIDTH / canvas.width)), Image.LANCZOS)
canvas.save(OUT, quality=93, optimize=True, dpi=(300, 300))
print("wrote", OUT, canvas.size)
