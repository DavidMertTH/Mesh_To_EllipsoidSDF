"""Static comparison figures and table numbers from the ApproxBench runs.

DPC (EllipSDF, superquadrics) comes from out/approx_bench_ellipsdf_vs_mp (28.11.2026,
after the degenerate-primitive fix, 3 seeds); Marching-Primitives from the same folder
(N <= 64 copied from the base run, N = 128 new); MorphIt, Light-SQ and PrimitiveAnything
from out/approx_static_benchmark (26.11.2026).  Aggregation as in batch_static_plots.load:
mean over seeds per mesh, the better of grid 100 / 256 for MP and Light-SQ, then the mean
over the 12 meshes.  Lengths in % of the bounding-box diagonal.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/static_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF")
sys.path.insert(0, str(REPO))
PAPER = Path(__file__).resolve().parents[1]
FIG = PAPER / "tex" / "fig"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from approx_bench import batch_static_plots as bsp  # noqa: E402

NEW = REPO / "out" / "approx_bench_ellipsdf_vs_mp"
SUPERFIT = REPO / "out" / "approx_bench_superfit"     # pose_eval/bench_superfit.py static (03.12.2026)
BASE = REPO / "out" / "approx_static_benchmark"
INK, GRID = "#120C10", "#D9D6D8"
METHODS = ["ellipsdf_sq", "marching_primitives", "light_sq", "morphit", "primitive_anything"]
LABEL = {"ellipsdf_sq": "DPC (ours)", "marching_primitives": "Marching-Primitives", "light_sq": "Light-SQ",
         "morphit": "MorphIt", "primitive_anything": "PrimitiveAnything"}
COLOR = {"ellipsdf_sq": "#EE4442", "marching_primitives": "#3F6FB3", "light_sq": "#409E70",
         "morphit": "#E0912F", "primitive_anything": "#8C8790"}
MARKER = {"ellipsdf_sq": "o", "marching_primitives": "s", "light_sq": "^", "morphit": "D", "primitive_anything": "v"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.linewidth": 0.6})


def merged():
    new, meshes, _, _ = bsp.load(NEW)
    base, _, _, _ = bsp.load(BASE)
    agg = {}
    for key, val in base.items():
        if key[2] in ("morphit", "light_sq", "primitive_anything"):
            agg[key] = (val, BASE)
    for key, val in new.items():
        if key[2] in ("ellipsdf_sq", "marching_primitives"):
            agg[key] = (val, NEW)
    return agg, meshes


def superfit(meshes):
    """SuperFit chooses its own count: per mesh one run (default parsimony), metrics as in agg."""
    if not (SUPERFIT / "results.jsonl").exists():
        return {}
    sf, _, _, _ = bsp.load(SUPERFIT)
    return {k[0]: v for k, v in sf.items() if k[2] == "superfit" and k[0] in meshes}


def interp_dpc(agg, mesh, n, key="chamfer_l1"):
    """DPC's value at a primitive count n, interpolated log-log between its budgets."""
    pts = [(b, agg[(mesh, b, "ellipsdf_sq")][key]) for b in (8, 16, 32, 64, 128) if (mesh, b, "ellipsdf_sq") in agg]
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.exp(np.interp(np.log(n), x, y)))


def series(agg, meshes, method, key):
    out = []
    for n in (8, 16, 32, 64, 128):
        vals = [agg[(m, n, method)][0][key] for m in meshes if (m, n, method) in agg]
        if len(vals) == len(meshes):
            out.append((n, float(np.mean(vals)), vals))
    return out


def curves(agg, meshes):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    for method in METHODS:
        cd = series(agg, meshes, method, "chamfer_l1")
        par = series(agg, meshes, method, "num_params")
        n = [c[0] for c in cd]
        axes[0].plot(n, [c[1] for c in cd], marker=MARKER[method], color=COLOR[method], lw=1.4 if method ==
                     "ellipsdf_sq" else 1.0, ms=4, label=LABEL[method], mec="white", mew=0.5)
        axes[1].plot([p[1] for p in par], [c[1] for c in cd], marker=MARKER[method], color=COLOR[method],
                     lw=1.4 if method == "ellipsdf_sq" else 1.0, ms=4, mec="white", mew=0.5)
    sf = superfit(meshes)
    if len(sf) == len(meshes):
        n = np.mean([v["num_primitives"] for v in sf.values()])
        cd = np.mean([v["chamfer_l1"] for v in sf.values()])
        par = np.mean([v["num_params"] for v in sf.values()])
        kw = dict(marker="P", color="#4DB6AC", ms=6, mec="white", mew=0.5, ls="none")
        axes[0].plot([n], [cd], label="SuperFit (own count)", **kw)
        axes[1].plot([par], [cd], **kw)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(color=GRID, lw=0.5, which="both")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xticks([8, 16, 32, 64, 128], ["8", "16", "32", "64", "128"])
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel("primitive budget $N$")
    axes[1].set_xlabel("parameters actually used (mean over meshes)")
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel("Chamfer distance [% of diagonal]")
    axes[0].set_title("(a) error vs. budget", fontsize=7, loc="left")
    axes[1].set_title("(b) error vs. parameters", fontsize=7, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "static_curves.pdf")
    fig.savefig(FIG / "static_curves.png", dpi=200)
    plt.close(fig)


def gallery(agg, budget=32, rows=("bunny", "tpose", "lion", "mug")):
    from approx_bench.batch_static import MESHES
    from approx_bench.core.mesh import load_input_mesh
    from approx_bench.core.primitives import PrimitiveSet, primitive_colors, tessellate
    cols = ["input"] + METHODS
    rows = [r for r in rows if r in MESHES]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(7.0, 1.2 * len(rows) + 0.25))
    for i, mesh_key in enumerate(rows):
        inp = load_input_mesh(str(REPO / MESHES[mesh_key][0]))
        up = np.eye(3)[{"y": 1, "z": 2}[MESHES[mesh_key][1]]]
        lo, hi = inp.mesh.bounds()
        center, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
        for j, col in enumerate(cols):
            ax = axes[i, j]
            ax.axis("off")
            if col == "input":
                rgb = np.tile([0.80, 0.80, 0.82], (inp.mesh.n_faces, 1))
                img = bsp._render(inp.mesh.vertices, inp.mesh.faces, rgb, center, radius, up)
                text = ""
            else:
                entry = agg.get((mesh_key, budget, col))
                if entry is None:
                    continue
                val, folder = entry
                grid = val.get("grid")
                p = folder / "runs" / f"{mesh_key}_{budget}_{col}{'_g256' if grid == 256 else ''}_s0.json"
                if not p.exists():
                    continue
                prims = PrimitiveSet.from_dict(json.loads(p.read_text(encoding="utf-8"))["result"]["primitives"])
                tm, owner = tessellate(prims, 3)
                colors = primitive_colors(len(prims))[:, :3]
                img = bsp._render(tm.vertices, tm.faces, colors[owner[tm.faces[:, 0]]], center, radius, up)
                text = f"{val['chamfer_l1']:.2f}"
            ax.imshow(img)
            if text:
                ax.text(0.5, 0.0, text, transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
            if i == 0:
                ax.set_title("Input" if col == "input" else LABEL[col], fontsize=7)
    plt.subplots_adjust(left=0.0, right=1.0, top=0.93, bottom=0.04, wspace=0.0, hspace=0.18)
    fig.savefig(FIG / "static_gallery.pdf", dpi=300)
    fig.savefig(FIG / "static_gallery.png", dpi=150)
    plt.close(fig)


def table(agg, meshes):
    lines = []
    for n in (16, 64, 128):
        for method in METHODS:
            keys = [(m, n, method) for m in meshes]
            if not all(k in agg for k in keys):
                continue
            v = {k: np.mean([agg[x][0][k] for x in keys]) for k in
                 ("chamfer_l1", "rms", "hausdorff95", "iou", "normal_consistency", "fscore", "num_primitives",
                  "num_params", "fit_time")}
            wins = None
            lines.append(f"{n:4d} {LABEL[method]:22s} CD {v['chamfer_l1']:.3f} RMS {v['rms']:.3f} "
                         f"H95 {v['hausdorff95']:.3f} IoU {v['iou']:.3f} NC {v['normal_consistency']:.3f} "
                         f"F {v['fscore']:.3f} prims {v['num_primitives']:.1f} params {v['num_params']:.0f} "
                         f"t {v['fit_time']:.1f}")
    sf = superfit(meshes)
    if sf:
        v = {k: np.mean([x[k] for x in sf.values()]) for k in
             ("chamfer_l1", "rms", "hausdorff95", "iou", "normal_consistency", "fscore", "num_primitives",
              "num_params", "fit_time")}
        lines.append(f"own  SuperFit ({len(sf)} meshes)    CD {v['chamfer_l1']:.3f} RMS {v['rms']:.3f} "
                     f"H95 {v['hausdorff95']:.3f} IoU {v['iou']:.3f} NC {v['normal_consistency']:.3f} "
                     f"F {v['fscore']:.3f} prims {v['num_primitives']:.1f} params {v['num_params']:.0f} "
                     f"t {v['fit_time']:.1f}")
        dpc = {m: interp_dpc(agg, m, sf[m]["num_primitives"]) for m in sf}
        wins = sum(dpc[m] < sf[m]["chamfer_l1"] for m in sf)
        lines.append(f"SuperFit vs DPC at SuperFit's count: SuperFit CD {np.mean([sf[m]['chamfer_l1'] for m in sf]):.3f}, "
                     f"DPC (interpolated) CD {np.mean(list(dpc.values())):.3f}, DPC better on {wins} of {len(sf)} meshes; "
                     + ", ".join(f"{m} n={sf[m]['num_primitives']:.0f} SF {sf[m]['chamfer_l1']:.2f}/DPC {dpc[m]:.2f}" for m in sf))
    # Chamfer wins per budget among the methods present at that budget.
    for n in (8, 16, 32, 64):
        wins = {m: 0 for m in METHODS}
        for mesh in meshes:
            best = min((agg[(mesh, n, m)][0]["chamfer_l1"], m) for m in METHODS if (mesh, n, m) in agg)
            wins[best[1]] += 1
        lines.append(f"wins N={n}: " + ", ".join(f"{LABEL[m]} {w}" for m, w in wins.items()))
    text = "\n".join(lines)
    (PAPER / "scripts" / "static_table.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def curves_field(agg, meshes):
    """Like curves(), with the field metric: mean |signed-distance error| in the surface band."""
    import field_tables as ft
    fa = ft.static_agg()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    for method in METHODS:
        pts = []
        for n in (8, 16, 32, 64, 128):
            keys = [(m, n, method) for m in meshes]
            if all(k in fa for k in keys) and all(k in agg for k in keys):
                pts.append((n, np.mean([fa[k]["mae"] for k in keys]), np.mean([agg[k][0]["num_params"] for k in keys])))
        if not pts:
            continue
        kw = dict(marker=MARKER[method], color=COLOR[method], lw=1.4 if method == "ellipsdf_sq" else 1.0, ms=4,
                  mec="white", mew=0.5)
        axes[0].plot([p[0] for p in pts], [p[1] for p in pts], label=LABEL[method], **kw)
        axes[1].plot([p[2] for p in pts], [p[1] for p in pts], **kw)
    sf = {k[0]: v for k, v in fa.items() if k[2] == "superfit" and k[0] in meshes}
    if sf:
        n = np.mean([v["primitives"] for v in sf.values()])
        kw = dict(marker="P", color="#4DB6AC", ms=6, mec="white", mew=0.5, ls="none")
        axes[0].plot([n], [np.mean([v["mae"] for v in sf.values()])], label=f"SuperFit ({len(sf)} meshes)", **kw)
        axes[1].plot([n * 14], [np.mean([v["mae"] for v in sf.values()])], **kw)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(color=GRID, lw=0.5, which="both")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xticks([8, 16, 32, 64, 128], ["8", "16", "32", "64", "128"])
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel("primitive budget $N$")
    axes[1].set_xlabel("parameters actually used (mean over meshes)")
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel("mean |distance error| [% of diagonal]")
    axes[0].set_title("(a) error vs. budget", fontsize=7, loc="left")
    axes[1].set_title("(b) error vs. parameters", fontsize=7, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "static_curves.pdf")
    fig.savefig(PAPER / "renders" / "static_curves_preview.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    agg, meshes = merged()
    print("meshes:", meshes)
    table(agg, meshes)
    if "--field" in sys.argv:
        curves_field(agg, meshes)
    else:
        curves(agg, meshes)
    if "--no-gallery" not in sys.argv and "--field" not in sys.argv:
        gallery(agg)
