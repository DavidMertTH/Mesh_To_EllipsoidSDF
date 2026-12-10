"""Compose the Blender renders of the static comparison into tex/fig/static_gallery_blender.pdf.

Rows: test meshes; columns: input and the five methods (budget N, seed 0).  All images of a row
share one camera, so they are cropped to the union of their alpha masks and keep their scale.
Under every result: mean distance error (field metric, MAE) in % of the diagonal, mean over seeds;
the lowest value of a row is bold.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/static_blender_compose.py [N]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
S = PAPER / "renders" / "static"
INK = "#120C10"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "text.color": INK})
ROWS = ["bunny", "tpose", "lion", "mug"]
METHODS = ["ellipsdf_sq", "marching_primitives", "light_sq", "morphit", "primitive_anything"]
TITLE = {"input": "Input", "ellipsdf_sq": "DPC (ours)", "marching_primitives": "Marching-Primitives",
         "light_sq": "Light-SQ", "morphit": "MorphIt", "primitive_anything": "PrimitiveAnything",
         "superfit": "SuperFit"}

N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
labels = json.loads((S / f"labels_{N}.json").read_text(encoding="utf-8"))
if all((S / "png" / f"{m}_superfit.png").exists() for m in ROWS):   # SuperFit: its own count
    METHODS = METHODS + ["superfit"]
W = 7.0
cell_w = W / (1 + len(METHODS))
pad_txt = 0.16                                       # label band under a row (in)
title_h = 0.18

rows = []
for mesh in ROWS:
    names = [f"{mesh}_input"] + [f"{mesh}_{m}" if m == "superfit" else f"{mesh}_{m}_{N}" for m in METHODS]
    imgs = [plt.imread(S / "png" / f"{n}.png") for n in names]
    alpha = np.max([im[..., 3] for im in imgs], axis=0)
    ys, xs = np.flatnonzero(alpha.max(1) > 0.02), np.flatnonzero(alpha.max(0) > 0.02)
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    crops = []
    for im in imgs:
        c = im[y0:y1, x0:x1]
        crops.append(c[..., :3] * c[..., 3:4] + (1 - c[..., 3:4]))
    h = cell_w * (y1 - y0) / (x1 - x0)
    rows.append((mesh, names, crops, min(h, 1.45)))

H = title_h + sum(h + pad_txt for *_, h in rows)
fig = plt.figure(figsize=(W, H))
y = H - title_h
for j, key in enumerate(["input"] + METHODS):
    fig.text((j + 0.5) * cell_w / W, (H - 0.04) / H, TITLE[key], ha="center", va="top", fontsize=7,
             fontweight="bold" if key == "ellipsdf_sq" else "normal")
for mesh, names, crops, h in rows:
    y -= h
    vals = [labels.get(n, {}).get("mae") for n in names[1:]]
    best = np.nanmin([v for v in vals if v is not None])
    for j, (name, img) in enumerate(zip(names, crops)):
        ar = img.shape[1] / img.shape[0]
        w = min(cell_w, h * ar)
        hh = w / ar
        ax = fig.add_axes([(j * cell_w + (cell_w - w) / 2) / W, (y + (h - hh) / 2) / H, w / W, hh / H])
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        if j > 0 and vals[j - 1] is not None:
            v = vals[j - 1]
            txt = f"{v:.2f}" + (f" ({labels[name]['count']})" if name.endswith("_superfit") else "")
            fig.text((j + 0.5) * cell_w / W, (y - 0.02) / H, txt, ha="center", va="top", fontsize=6.8,
                     fontweight="bold" if f"{v:.2f}" == f"{best:.2f}" else "normal")
    y -= pad_txt
fig.savefig(PAPER / "tex" / "fig" / "static_gallery_blender.pdf", dpi=300)
fig.savefig(PAPER / "renders" / "static" / f"gallery_preview_{N}.png", dpi=150)   # tex/fig PNG may be open in a viewer
print("static_gallery_blender", f"{W:.1f} x {H:.2f} in")
