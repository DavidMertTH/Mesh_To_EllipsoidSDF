"""Step 6: visual comparison of the pose models in single poses.

Point-splat renderer with a z-buffer (orthographic front view, no OpenGL):
top row the outer surface of the primitive union coloured by its distance to
the skin (protrusions), bottom row the skin coloured by its distance to the
union (gaps).  One sequential colour scale for all panels.

    .venv/Scripts/python.exe pose_eval/render.py <run> <set> <pose index> [...]
"""
from __future__ import annotations

import sys

from common import Setup, animation_poses, pose_target, random_test_poses, extrapolation_poses  # noqa: F401

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from approx_bench.core.mesh import TriMesh  # noqa: E402
from approx_bench.core.meshquery import MeshQuery  # noqa: E402
from approx_bench.core.primitives import outer_surface, union_log_g  # noqa: E402
from approx_bench.core.sampling import sample_surface  # noqa: E402
from evaluate import load_models  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "final"
INK = "#120C10"
# Sequential: one hue (thesis coral red), light -> dark.
CMAP = LinearSegmentedColormap.from_list("err", ["#F4F1F2", "#F9BEBD", "#EE4442", "#7A1716"])
ORDER = ["rigid", "morph_locked", "jf_keys_locked", "jf_direct", "njf_direct"]
TITLE = {"rigid": "Rigid", "morph_locked": "Morph targets", "jf_keys_locked": "JF fit to keys",
         "jf_direct": "JF direct fit", "njf_direct": "Neural JF\ndirect fit"}


def splat(points, normals, values, lo, hi, width=260):
    """Orthographic front view (x right, y up, +z towards the camera) with z-buffer."""
    scale = (width - 1) / (hi[0] - lo[0])
    height = int((hi[1] - lo[1]) * scale) + 1
    u0 = ((points[:, 0] - lo[0]) * scale).astype(int)
    v0 = ((hi[1] - points[:, 1]) * scale).astype(int)
    # Each point covers 2x2 pixels, so sparse regions do not show the background.
    u = np.concatenate([u0, u0 + 1, u0, u0 + 1])
    v = np.concatenate([v0, v0, v0 + 1, v0 + 1])
    points, normals, values = (np.tile(points, (4, 1)), np.tile(normals, (4, 1)), np.tile(values, 4))
    ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[ok], v[ok], points[ok, 2]
    pix = v * width + u
    order = np.lexsort((z, pix))                       # last of each pixel = nearest
    last = np.r_[pix[order][1:] != pix[order][:-1], True]
    pick = order[last]
    image = np.ones((height * width, 4))
    light = np.clip(np.abs(normals[ok][pick] @ np.array([0.3, 0.4, 0.87])), 0.25, 1.0)
    rgba = CMAP(np.clip(values[ok][pick], 0, 1))
    rgba[:, :3] *= (0.55 + 0.45 * light)[:, None]
    image[pix[pick]] = rgba
    return image.reshape(height, width, 4)


def main():
    setup = Setup(RUN)
    models = load_models(setup)
    picks = list(zip(sys.argv[2::2], map(int, sys.argv[3::2]))) or [("random", 0)]
    names = []
    for n in ORDER:
        hit = n if n in models else next((k for k in sorted(models) if k.startswith(n + "_s")), None)
        if hit is not None:
            names.append(hit)
    vmax = 0.6                                             # % of body height
    for set_name, idx in picks:
        if set_name == "random":
            pose = random_test_poses(setup.skeleton, 150)[idx]
        elif set_name == "extrapolation":
            pose = extrapolation_poses(setup.skeleton, 60)[idx]
        elif set_name in ("fight", "dance"):
            pose = animation_poses(setup.skeleton, "Fight Idle.fbx" if set_name == "fight" else "Dancing.fbx")[0][idx]
        else:
            pose = [k.pose for k in setup.library.keys if k.pose is not None][idx]
        rng = np.random.default_rng(5)
        target = pose_target(setup, pose, 400000, rng)
        skin = TriMesh(target.vertices, setup.faces)
        skin_pts, skin_faces = sample_surface(skin, 700000, rng)
        skin_n = skin.face_normals()[skin_faces]
        lo = target.vertices.min(0) - 0.03
        hi = target.vertices.max(0) + 0.03
        fig, axes = plt.subplots(2, len(names), figsize=(1.05 * len(names) + 0.3, 4.6))
        for col, name in enumerate(names):
            prims = setup.world_primitives(models[name].evaluate(pose), pose)
            surf = outer_surface(prims, subdiv=4)
            pts, faces = sample_surface(surf, 700000, rng)
            keep = union_log_g(prims, pts) > -2e-3
            pts, normals = pts[keep], surf.face_normals()[faces[keep]]
            d_c2m, _, _ = target.query.closest(pts)
            d_m2c, _, _ = MeshQuery(surf, winding=False).closest(skin_pts)
            pct = 100 / setup.height / vmax
            top = splat(pts, normals, d_c2m * pct, lo, hi)
            bottom = splat(skin_pts, skin_n, d_m2c * pct, lo, hi)
            for row, img in enumerate((top, bottom)):
                ax = axes[row, col]
                ax.imshow(img, interpolation="nearest")
                ax.set_axis_off()
            axes[0, col].set_title(TITLE[name.split("_s")[0] if name.startswith(("jf_direct", "njf_direct"))
                                         else name], fontsize=7, color=INK)
        axes[0, 0].text(-0.08, 0.5, "Primitives: distance to skin", rotation=90, va="center", ha="right",
                        transform=axes[0, 0].transAxes, fontsize=7, color=INK)
        axes[1, 0].text(-0.08, 0.5, "Skin: distance to primitives", rotation=90, va="center", ha="right",
                        transform=axes[1, 0].transAxes, fontsize=7, color=INK)
        sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, vmax))
        cax = fig.add_axes([0.25, 0.075, 0.5, 0.015])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(f"Distance [% of body height], clipped at {vmax}", fontsize=7, color=INK)
        cb.ax.tick_params(labelsize=6)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.13, wspace=0.02, hspace=0.04)
        out = setup.dir / "figures" / f"visual_{set_name}_{idx}"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out.with_suffix(".png"), dpi=220)
        fig.savefig(out.with_suffix(".pdf"), dpi=220)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
