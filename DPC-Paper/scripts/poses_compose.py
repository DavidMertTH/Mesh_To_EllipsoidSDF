"""Compose renders of one DPC in several animation frames into tex/fig/poses.pdf.

All characters are shown at the same scale: the renders frame each pose on its own height
(blender_teaser.py, view full: image height = 1.08 x posed height), so every image is scaled by
the posed height read from the Blender log.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/poses_compose.py \
        dance_45 dance_150 dance_195 fight_45 fight_95 fight_170
"""
import ast
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
R = PAPER / "renders" / "poses"
INK = "#120C10"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "text.color": INK})
CLIP = {"dance": ("Dancing", "dance.log"), "fight": ("Fight Idle", "fight.log")}

names = sys.argv[1:]
FIELD = R / "errors_field_sq300.json"          # field metric (MAE, mm); scripts/pose_frame_field.py
errors = {k: v["mae"] for k, v in json.loads(FIELD.read_text()).items()} if FIELD.exists() else {}
heights = {}
for clip, (_, log) in CLIP.items():
    if not (R / log).exists():
        continue
    for line in (R / log).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"wrote (.*?) \| primitives: \d+ \| bounds (\(.*?\)) (\(.*?\))", line)
        if m:
            lo, hi = ast.literal_eval(m.group(2)), ast.literal_eval(m.group(3))
            heights[Path(m.group(1)).stem] = hi[2] - lo[2]

imgs = []
for n in names:
    im = plt.imread(R / f"{n}.png")
    scale = 1.08 * heights[n] / im.shape[0]           # metres per pixel
    a = im[..., 3]
    ys, xs = np.flatnonzero(a.max(1) > 0.02), np.flatnonzero(a.max(0) > 0.02)
    im = im[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    imgs.append((n, im[..., :3] * im[..., 3:4] + (1 - im[..., 3:4]), scale))

W, LABEL = 7.0, 0.24
gap = 0.04
total_m = sum(im.shape[1] * s for _, im, s in imgs)          # widths in metres
ipm = (W - gap * (len(imgs) - 1)) / total_m                  # inches per metre
H = max(im.shape[0] * s for _, im, s in imgs) * ipm + LABEL
fig = plt.figure(figsize=(W, H))
x = 0.0
for n, im, s in imgs:
    w, h = im.shape[1] * s * ipm, im.shape[0] * s * ipm
    ax = fig.add_axes([x / W, LABEL / H, w / W, h / H])
    ax.imshow(im, interpolation="lanczos")
    ax.set_axis_off()
    clip, k = n.split("_")
    text = f"{CLIP[clip][0]}, {int(k) / 30:.1f} s"
    if n in errors:
        text += f"\n{errors[n]:.2f} mm"
    fig.text((x + w / 2) / W, (LABEL - 0.03) / H, text, ha="center", va="top", fontsize=6.8, linespacing=1.2)
    x += w + gap
fig.savefig(PAPER / "tex" / "fig" / "poses.pdf", dpi=300)
fig.savefig(PAPER / "renders" / "poses_preview.png", dpi=160)
print("poses", f"{W:.1f} x {H:.2f} in")
