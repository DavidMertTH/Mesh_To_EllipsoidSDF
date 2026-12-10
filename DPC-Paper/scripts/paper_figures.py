"""Paper figures that are composed from the evaluation data.

Run with the EllipSDF virtual environment:

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/paper_figures.py [teaser|pose|cloth|static]
"""
from __future__ import annotations

import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
FIG = PAPER / "tex" / "fig"
EVAL = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")
sys.path.insert(0, str(EVAL))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#120C10"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "text.color": INK})
VMAX = 10.0                      # mm, character scaled to a height of 1.80 m


def _pose_renders(set_name, idx, model_names, rows):
    """Splat images per model: dict name -> (primitives image, skin image)."""
    from common import Setup, animation_poses, pose_target, random_test_poses  # puts the repo on sys.path
    from approx_bench.core.mesh import TriMesh
    from approx_bench.core.meshquery import MeshQuery
    from approx_bench.core.primitives import outer_surface, union_log_g
    from approx_bench.core.sampling import sample_surface
    from evaluate import load_models
    from render import splat

    setup = Setup("final")
    models = load_models(setup)
    if set_name == "random":
        pose = random_test_poses(setup.skeleton, 150)[idx]
    else:
        pose = animation_poses(setup.skeleton, "Fight Idle.fbx" if set_name == "fight" else "Dancing.fbx")[0][idx]
    rng = np.random.default_rng(5)
    target = pose_target(setup, pose, 400000, rng)
    skin = TriMesh(target.vertices, setup.faces)
    skin_pts, skin_faces = sample_surface(skin, 900000, rng)
    skin_n = skin.face_normals()[skin_faces]
    lo, hi = target.vertices.min(0) - 0.03, target.vertices.max(0) + 0.03
    out = {}
    for name in model_names:
        key = name if name in models else sorted(k for k in models if k.startswith(name + "_s"))[0]
        prims = setup.world_primitives(models[key].evaluate(pose), pose)
        surf = outer_surface(prims, subdiv=4)
        pct = 1800.0 / setup.height / VMAX
        images = []
        if "prims" in rows:
            pts, faces = sample_surface(surf, 900000, rng)
            keep = union_log_g(prims, pts) > -2e-3
            pts, normals = pts[keep], surf.face_normals()[faces[keep]]
            d_c2m, _, _ = target.query.closest(pts)
            images.append(splat(pts, normals, d_c2m * pct, lo, hi, width=420))
        if "skin" in rows:
            d_m2c, _, _ = MeshQuery(surf, winding=False).closest(skin_pts)
            images.append(splat(skin_pts, skin_n, d_m2c * pct, lo, hi, width=420))
        out[name] = images
    return out


def _colorbar(fig, rect, label):
    from render import CMAP
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, VMAX))
    cax = fig.add_axes(rect)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6)
    cb.ax.set_title(label, fontsize=6.5, pad=2)


def _crop(img, pad=6):
    """Crop a white-background RGBA image to its content."""
    ink = img[..., :3].min(axis=2) < 0.97
    ys, xs = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return img[max(ys[0] - pad, 0):ys[-1] + pad, max(xs[0] - pad, 0):xs[-1] + pad]


def teaser(out="teaser", left="Rigid bind-pose fit:  Chamfer distance 3.4 mm",
           right="DPC with neural joint functions:  0.97 mm"):
    r = _pose_renders("fight", 57, ["rigid", "njf_direct"], ("prims", "skin"))
    panels = [r["rigid"][0], r["rigid"][1], r["njf_direct"][0], r["njf_direct"][1]]
    panels = [_crop(p) for p in panels]
    titles = ["primitives", "skin", "primitives", "skin"]
    fig = plt.figure(figsize=(7.0, 2.55))
    width = 0.235
    for k, (img, title) in enumerate(zip(panels, titles)):
        x = 0.01 + k * 0.245 + (0.01 if k >= 2 else 0)
        ax = fig.add_axes([x, 0.21, width, 0.68])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, fontsize=7, pad=1)
    fig.text(0.255, 0.95, left, ha="center", fontsize=8)
    fig.text(0.755, 0.95, right, ha="center", fontsize=8)
    fig.add_artist(plt.Line2D([0.503, 0.503], [0.14, 0.92], color="#D9D6D8", lw=0.8))
    _colorbar(fig, [0.3, 0.1, 0.4, 0.03], "distance to the other surface [mm]")
    fig.savefig(FIG / f"{out}.pdf", dpi=300)
    fig.savefig(PAPER / "renders" / f"{out}_preview.png", dpi=150)
    print("teaser")


def pose_visual():
    names = ["rigid", "morph_locked", "njf_direct"]
    r = _pose_renders("random", 54, names, ("skin",))
    titles = ["Rigid", "Morph targets", "Neural JF"]
    fig = plt.figure(figsize=(3.35, 2.35))
    for k, (name, title) in enumerate(zip(names, titles)):
        ax = fig.add_axes([0.005 + k * 0.333, 0.22, 0.32, 0.72])
        ax.imshow(_crop(r[name][0]), interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, fontsize=7, pad=1)
    _colorbar(fig, [0.2, 0.11, 0.6, 0.035], "skin distance to primitives [mm]")
    fig.savefig(FIG / "pose_visual.pdf", dpi=300)
    fig.savefig(FIG / "pose_visual.png", dpi=150)
    print("pose")


def cloth():
    img = plt.imread("C:/Users/dmertens/FrankWolfe++/sim/_sq/sq_mensch_tuch.png")
    h, w = img.shape[:2]
    halves = [img[int(0.08 * h):, : w // 2], img[int(0.08 * h):, w // 2:]]
    halves = [_crop(np.dstack([p[..., :3], np.ones(p.shape[:2])]) if p.shape[-1] == 3 else p) for p in halves]
    fig = plt.figure(figsize=(3.35, 2.1))
    for k, (img_k, title) in enumerate(zip(halves, ["at rest", "animated"])):
        ax = fig.add_axes([0.01 + k * 0.5, 0.02, 0.48, 0.88])
        ax.imshow(img_k, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, fontsize=7, pad=1)
    fig.savefig(FIG / "cloth.pdf", dpi=300)
    fig.savefig(FIG / "cloth.png", dpi=150)
    print("cloth")




def boxes(field=False):
    """Error per pose (mm) for the five pose models on five test sets: Chamfer distance, or with
    field=True the mean signed-distance error in the surface band (pose_eval/field_metric.py)."""
    import csv
    from collections import defaultdict
    csv_path = EVAL / "out" / "final" / ("field_metrics.csv" if field else "metrics_M40000.csv")
    mm = 1.0 if field else 1800.0 / 1.983643889427185
    key = "mae" if field else "chamfer"
    groups = ["rigid", "morph_locked", "jf_keys_locked", "jf_direct", "njf_direct"]
    labels = ["Rigid", "Morph targets", "JF keys", "JF direct", "Neural JF direct"]
    colors = ["#8C8790", "#EE4442", "#E0912F", "#409E70", "#3F6FB3"]
    sets = [("random", "Random poses\n(held out)"), ("systematic", "Morph training\nposes"),
            ("extrapolation", "Full joint range\n(extrapolation)"), ("fight", "Animation:\nFight Idle"),
            ("dance", "Animation:\nDancing")]
    vals = defaultdict(lambda: defaultdict(list))            # (set, group) -> pose -> values over seeds
    for r in csv.DictReader(open(csv_path, newline="", encoding="utf-8")):
        g = r["model"].rsplit("_s", 1)[0] if r["model"].startswith(("jf_direct_s", "njf_direct_s")) else r["model"]
        vals[(r["set"], g)][int(r["pose"])].append(float(r[key]) * mm)

    def pastel(c, t=0.35):
        rgb = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)
        return tuple((255 - t * (255 - rgb)) / 255)

    fig, axes = plt.subplots(1, len(sets), figsize=(7.0, 2.45))
    for ax, (s, title) in zip(axes, sets):
        data = [[np.mean(v) for v in vals[(s, g)].values()] for g in groups]
        bp = ax.boxplot(data, widths=0.62, patch_artist=True, medianprops={"color": INK, "lw": 1.0},
                        flierprops={"marker": "o", "markersize": 2, "markeredgewidth": 0.4},
                        whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
        for k, c in enumerate(colors):
            bp["boxes"][k].set(facecolor=pastel(c), edgecolor=c, lw=1.0)
            bp["fliers"][k].set_markeredgecolor(c)
            for line in (bp["whiskers"][2 * k], bp["whiskers"][2 * k + 1], bp["caps"][2 * k], bp["caps"][2 * k + 1]):
                line.set_color(c)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(1, 6), labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=6.2)
        ax.set_title(title, fontsize=7)
        ax.grid(axis="y", color="#D9D6D8", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("mean distance error per pose [mm]" if field else "Chamfer distance per pose [mm]")
    fig.tight_layout(w_pad=0.5)
    fig.savefig(FIG / "accuracy_by_set.pdf")
    fig.savefig(FIG / "accuracy_by_set.png", dpi=200)
    print("boxes")


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["teaser", "pose", "cloth"]
    for job in jobs:
        {"pose_errors": lambda: teaser("pose_errors", "Rigid bind-pose fit:  mean distance error 3.4 mm",
                                       "DPC with neural joint functions:  1.0 mm"),
         "teaser": teaser, "pose": pose_visual, "cloth": cloth, "boxes": boxes,
         "boxes_field": lambda: boxes(field=True)}[job]()
