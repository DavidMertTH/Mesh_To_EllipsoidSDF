"""Compose the Blender renders of the animated SMPL-X comparison into tex/fig/anim_gallery.pdf.

Rows: SMPL-X bodies in a preset pose; columns: skinned body and the five methods at budget N,
all fitted in the bind pose and animated (scripts/export_anim_scenes.py).  All images of a row
share one camera.  Under every result: mean distance error (field metric, MAE) in this pose (mm, height 1.80 m).

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/anim_blender_compose.py [N]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
S = PAPER / "renders" / "anim"
INK = "#120C10"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "text.color": INK})
METHODS = ["dpc", "marching_primitives", "light_sq", "morphit", "primitive_anything"]
TITLE = {"input": "Skinned body", "dpc": "DPC (ours)", "marching_primitives": "Marching-Primitives",
         "light_sq": "Light-SQ", "morphit": "MorphIt", "primitive_anything": "PrimitiveAnything",
         "superfit": "SuperFit"}
BODY = {"f_slim": "slim woman", "f_round": "short woman", "m_avg": "average man", "m_heavy": "heavy man"}
POSE = {"Walk": "walking", "Sit": "sitting", "Arms forward": "arms fwd."}

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
meta = json.loads((S / f"labels_{N}.json").read_text(encoding="utf-8"))
labels = meta["labels"]
if all(f"{b}_superfit" in labels for b, _ in meta["rows"]):            # SuperFit: its own count
    METHODS = METHODS + ["superfit"]
W = 7.0
cell_w = W / (1 + len(METHODS))
pad_txt, title_h = 0.16, 0.18

rows = []
for body, pose in meta["rows"]:
    names = [f"{body}_input"] + [f"{body}_{m}" for m in METHODS]
    imgs = [plt.imread(S / "png" / f"{n}.png") for n in names]
    alpha = np.max([im[..., 3] for im in imgs], axis=0)
    ys, xs = np.flatnonzero(alpha.max(1) > 0.02), np.flatnonzero(alpha.max(0) > 0.02)
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    crops = [im[y0:y1, x0:x1] for im in imgs]
    crops = [c[..., :3] * c[..., 3:4] + (1 - c[..., 3:4]) for c in crops]
    h = min(cell_w * (y1 - y0) / (x1 - x0), 1.5)
    rows.append((body, pose, names, crops, h))

H = title_h + sum(h + pad_txt for *_, h in rows)
fig = plt.figure(figsize=(W, H))
y = H - title_h
for j, key in enumerate(["input"] + METHODS):
    fig.text((j + 0.5) * cell_w / W, (H - 0.04) / H, TITLE[key], ha="center", va="top", fontsize=7,
             fontweight="bold" if key == "dpc" else "normal")
for body, pose, names, crops, h in rows:
    y -= h
    vals = [labels[n]["mae"] for n in names[1:]]
    best = min(vals)
    for j, (name, img) in enumerate(zip(names, crops)):
        ar = img.shape[1] / img.shape[0]
        w = min(cell_w, h * ar)
        hh = w / ar
        ax = fig.add_axes([(j * cell_w + (cell_w - w) / 2) / W, (y + (h - hh) / 2) / H, w / W, hh / H])
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        if j == 0:
            text = f"{BODY[body]}, {POSE.get(pose, pose.lower())}"
            weight = "normal"
        else:
            v = vals[j - 1]
            text = f"{v:.1f} mm" + (f" ({labels[name]['count']})" if name.endswith("_superfit") else "")
            weight = "bold" if f"{v:.1f}" == f"{best:.1f}" else "normal"
        fig.text((j + 0.5) * cell_w / W, (y - 0.02) / H, text, ha="center", va="top", fontsize=6.8, fontweight=weight)
    y -= pad_txt
fig.savefig(PAPER / "tex" / "fig" / "anim_gallery.pdf", dpi=300)
fig.savefig(PAPER / "renders" / "anim" / f"gallery_preview_{N}.png", dpi=150)
print("anim_gallery", f"{W:.1f} x {H:.2f} in")
