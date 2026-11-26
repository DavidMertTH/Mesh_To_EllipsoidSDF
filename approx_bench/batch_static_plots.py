"""Overview figures for the static benchmark (``batch_static.py``).

usage::

    .venv\\Scripts\\python.exe -m approx_bench.batch_static_plots --out out/approx_static_benchmark

Reads ``results.jsonl`` and ``runs/`` and writes PNG + PDF figures to
``<out>/figures``.  Lengths are in % of the bounding-box diagonal; each
(mesh, budget, method) value is the mean over its seeds.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Method order, label, colour (reference categorical palette, fixed slots), marker, line style.
METHODS = [
    ("ellipsdf_sq", "EllipSDF · superquadric", "#257de0", "s", "-"),
    ("ellipsdf_ell", "EllipSDF · ellipsoid", "#00b894", "o", "-"),
    ("ellipsdf_sph", "EllipSDF · sphere", "#6a4ce2", "^", "-"),
    ("morphit", "MorphIt · sphere", "#f47230", "^", "--"),
    ("marching_primitives", "Marching-Primitives · SQ (best grid)", "#f2a600", "s", "--"),
    ("light_sq", "Light-SQ · SQ (best grid)", "#ee7fac", "s", ":"),
    ("primitive_anything", "PrimitiveAnything · mixed", "#008a17", "D", "--"),
]
MKEYS = [m[0] for m in METHODS]
LABEL = {m[0]: m[1] for m in METHODS}
COLOR = {m[0]: m[2] for m in METHODS}
MARKER = {m[0]: m[3] for m in METHODS}
LINE = {m[0]: m[4] for m in METHODS}
MESH_LABEL = {"bunny": "Bunny", "tpose": "T-Pose", "giraffe": "Giraffe", "horse": "Horse",
              "fish": "Fish", "bird": "Bird", "lion": "Lion", "teapot": "Teapot", "mug": "Mug",
              "boot": "Boot", "school_bus": "School bus", "toaster": "Toaster"}

# Shell-like objects (thin walls / thin solid parts everywhere): EllipSDF collapses on them.
THIN_WALLED = {"mug", "boot", "school_bus"}

INK, INK2, GRID ="#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})

PCT_DIAG = {"chamfer_l1", "dist_approx_to_gt", "dist_gt_to_approx", "rms", "hausdorff",
            "hausdorff95", "signed_bias"}


def load(out: Path):
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8-sig").splitlines()
            if l.strip()]
    latest = {(r["mesh"], r["budget"], r["method"], r.get("seed", 0)): r for r in rows}  # re-runs: last wins
    groups = defaultdict(list)
    for r in latest.values():
        groups[(r["mesh"], r["budget"], r["method"])].append(r)
    agg = {}
    for key, rs in groups.items():
        a = {}
        for k in rs[0]:
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
            if len(vals) == len(rs):
                v = np.array(vals, float)
                if k in PCT_DIAG:
                    v = 100 * v / np.array([r["diagonal"] for r in rs])
                a[k] = float(v.mean())
                a[k + "_sd"] = float(v.std())
        a["seeds"] = len(rs)
        agg[key] = a
    # Marching-Primitives / Light-SQ: the better of grid 100 and grid 256 per mesh and budget.
    for base in ("marching_primitives", "light_sq"):
        for (me, b) in {(k[0], k[1]) for k in agg}:
            cands = [(agg[(me, b, k)]["chamfer_l1"], g, agg[(me, b, k)])
                     for k, g in ((base, 100), (base + "_g256", 256)) if (me, b, k) in agg]
            if cands:
                _, g, best = min(cands, key=lambda c: c[0])
                agg[(me, b, base)] = dict(best, grid=g)
            agg.pop((me, b, base + "_g256"), None)
    meshes = [m for m in MESH_LABEL if any(k[0] == m for k in agg)]
    budgets = sorted({k[1] for k in agg})
    methods = [m for m in MKEYS if any(k[2] == m for k in agg)]
    return agg, meshes, budgets, methods


def complete_meshes(agg, meshes, budgets, methods):
    """Meshes with a result for every budget and method (fair means)."""
    return [m for m in meshes if all((m, b, k) in agg for b in budgets for k in methods)]


def save(fig, out: Path, name: str):
    (out / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{name}.{ext}")
    plt.close(fig)


def legend_below(fig, methods, ncol=4, y=-0.02):
    handles = [plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], ls=LINE[m], lw=2, ms=6)
               for m in methods]
    fig.legend(handles, [LABEL[m] for m in methods], loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, y), fontsize=8.5)


# ── figures ──────────────────────────────────────────────────────────────────

def _plain_log_ticks(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    def minor(v, _):
        if v <= 0:
            return ""
        lead = int(round(v / 10 ** np.floor(np.log10(v))))
        return f"{v:g}" if lead in (2, 5) else ""
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(minor))


def fig_curves(agg, meshes, budgets, methods, out, reduce=np.mean, name="01_accuracy_vs_budget",
               title=None):
    metrics = [("chamfer_l1", "Chamfer-L1 [% diag]  ↓", True), ("hausdorff95", "Hausdorff-95 [% diag]  ↓", True),
               ("iou", "Volume IoU  ↑", False), ("fscore", "F-score (τ = 1 % diag)  ↑", False),
               ("num_primitives", "Primitives actually used", True)]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4))
    axes[-1].plot(budgets, budgets, color=INK2, lw=0.8, ls=(0, (2, 2)))
    axes[-1].text(budgets[-1], budgets[-1], " budget", color=INK2, fontsize=8, va="center")
    for ax, (key, panel_title, log) in zip(axes, metrics):
        for m in methods:
            ys = [reduce([agg[(me, b, m)][key] for me in meshes]) for b in budgets]
            ax.plot(budgets, ys, color=COLOR[m], marker=MARKER[m], ls=LINE[m], lw=2, ms=6,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.minorticks_off()
        if log:
            ax.set_yscale("log")
            _plain_log_ticks(ax)
        if key == "num_primitives":
            ax.set_yscale("log", base=2)
            ax.set_yticks(budgets, [str(b) for b in budgets])
            ax.minorticks_off()
        ax.set_title(panel_title, loc="left", fontsize=10)
        ax.set_xlabel("primitive budget N")
    fig.suptitle(title or f"Mean over {len(meshes)} meshes, same primitive budget for every method",
                 x=0.01, ha="left", y=1.03, fontsize=11)
    legend_below(fig, methods, ncol=7, y=-0.02)
    save(fig, out, name)


def fig_heatmaps(agg, meshes, budgets, methods, out, key="chamfer_l1"):
    fig, axes = plt.subplots(1, len(budgets), figsize=(3.3 * len(budgets) + 1.2, 0.36 * len(meshes) + 2.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "seqblue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    norm = matplotlib.colors.LogNorm(1.0, 8.0)
    for ax, b in zip(axes, budgets):
        val = np.full((len(meshes), len(methods)), np.nan)
        for i, me in enumerate(meshes):
            for j, m in enumerate(methods):
                if (me, b, m) in agg:
                    val[i, j] = agg[(me, b, m)][key]
        best = np.nanmin(val, axis=1, keepdims=True)
        ratio = val / best
        im = ax.imshow(np.clip(ratio, 1, 8), cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(meshes)):
            for j in range(len(methods)):
                if np.isnan(val[i, j]):
                    continue
                dark = ratio[i, j] > 2.8
                ax.text(j, i, f"{val[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if dark else INK,
                        fontweight="bold" if ratio[i, j] == 1 else "normal")
        ax.set_xticks(range(len(methods)), [LABEL[m].replace(" · ", "\n") for m in methods],
                      rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(meshes)), [MESH_LABEL[m] for m in meshes])
        ax.grid(False)
        ax.set_title(f"N = {b}", loc="left", fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("× best on this mesh (colour)")
    cb.set_ticks([1, 2, 4, 8], labels=["1×", "2×", "4×", "≥8×"])
    fig.suptitle("Chamfer-L1 [% diag] per mesh (numbers); bold = best", x=0.01, ha="left", fontsize=11)
    save(fig, out, "02_chamfer_heatmap")


def fig_ranks(agg, meshes, budgets, methods, out, key="chamfer_l1"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
    width = 0.8 / len(methods)
    x = np.arange(len(budgets))
    for j, m in enumerate(methods):
        ranks, wins = [], []
        for b in budgets:
            r, w = [], 0
            for me in meshes:
                vals = {k: agg[(me, b, k)][key] for k in methods if (me, b, k) in agg}
                order = sorted(vals, key=vals.get)
                r.append(order.index(m) + 1)
                w += order[0] == m
            ranks.append(np.mean(r))
            wins.append(w)
        ax1.bar(x + (j - (len(methods) - 1) / 2) * width, ranks, width * 0.9, color=COLOR[m])
        ax2.bar(x + (j - (len(methods) - 1) / 2) * width, wins, width * 0.9, color=COLOR[m])
    for ax, title in ((ax1, "Mean rank by Chamfer-L1  ↓ (1 = best)"),
                      (ax2, f"Meshes won (of {len(meshes)})  ↑")):
        ax.set_xticks(x, [f"N = {b}" for b in budgets])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    ax1.set_ylim(0, len(methods) + 0.5)
    legend_below(fig, methods, ncol=7, y=-0.02)
    save(fig, out, "03_ranks_and_wins")


def fig_time(agg, meshes, budgets, methods, out):
    fig, axes = plt.subplots(1, len(budgets), figsize=(3.4 * len(budgets), 3.4), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), budgets):
        for m in methods:
            t = [agg[(me, b, m)]["fit_time"] for me in meshes]
            c = [agg[(me, b, m)]["chamfer_l1"] for me in meshes]
            ax.scatter(t, c, s=14, color=COLOR[m], marker=MARKER[m], alpha=0.35, linewidths=0)
            ax.scatter([np.exp(np.mean(np.log(t)))], [np.exp(np.mean(np.log(c)))], s=70,
                       color=COLOR[m], marker=MARKER[m], edgecolors="white", linewidths=1.5, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log_ticks(ax)
        ax.set_title(f"N = {b}", loc="left", fontsize=10)
        ax.set_xlabel("fit time [s]")
    np.atleast_1d(axes)[0].set_ylabel("Chamfer-L1 [% diag]")
    fig.suptitle("Accuracy vs fit time (small: one mesh, large: geometric mean)",
                 x=0.01, ha="left", y=1.02, fontsize=11)
    legend_below(fig, methods, ncol=7, y=-0.02)
    save(fig, out, "04_error_vs_time")


def fig_volume(agg, meshes, budgets, methods, out):
    """Where the error comes from: volume missed vs volume added."""
    fig, axes = plt.subplots(1, len(budgets), figsize=(3.4 * len(budgets), 3.5), sharex=True, sharey=True)
    for ax, b in zip(np.atleast_1d(axes), budgets):
        for m in methods:
            miss = [100 * (1 - agg[(me, b, m)]["vol_covered"]) for me in meshes]
            extra = [100 * agg[(me, b, m)]["vol_outside"] for me in meshes]
            ax.scatter(miss, extra, s=14, color=COLOR[m], marker=MARKER[m], alpha=0.35, linewidths=0)
            ax.scatter([np.mean(miss)], [np.mean(extra)], s=70, color=COLOR[m], marker=MARKER[m],
                       edgecolors="white", linewidths=1.5, zorder=3)
        ax.set_title(f"N = {b}", loc="left", fontsize=10)
        ax.set_xlabel("input volume not covered [%]")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("symlog", linthresh=1)
    np.atleast_1d(axes)[0].set_ylabel("approximation volume outside [%]")
    fig.suptitle("Under- vs over-approximation (small: one mesh, large: mean)",
                 x=0.01, ha="left", y=1.02, fontsize=11)
    legend_below(fig, methods, ncol=7, y=-0.02)
    save(fig, out, "05_volume_miss_vs_excess")


def fig_metric_table(agg, meshes, budgets, methods, out):
    """Small multiples of more metrics, mean over meshes."""
    metrics = [("dist_gt_to_approx", "input → approx [% diag] ↓"), ("dist_approx_to_gt", "approx → input [% diag] ↓"),
               ("hausdorff", "Hausdorff [% diag] ↓"), ("normal_consistency", "normal consistency ↑"),
               ("signed_bias", "signed bias [% diag] (0 best, + = too small)"), ("volume_ratio", "volume ratio (1 best)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        for m in methods:
            ys = [np.mean([agg[(me, b, m)][key] for me in meshes]) for b in budgets]
            ax.plot(budgets, ys, color=COLOR[m], marker=MARKER[m], ls=LINE[m], lw=2, ms=5,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=9.5)
        if key in ("signed_bias",):
            ax.axhline(0, color=INK2, lw=0.8)
        if key == "volume_ratio":
            ax.axhline(1, color=INK2, lw=0.8)
    for ax in axes[1]:
        ax.set_xlabel("primitives")
    legend_below(fig, methods, ncol=7, y=0.0)
    save(fig, out, "06_more_metrics")


# ── gallery (Warp ray casting) ──────────────────────────────────────────────

def _render(vertices, faces, face_rgb, center, radius, up, size=(260, 260), azim=35.0, elev=18.0):
    import warp as wp
    from .core.meshquery import _ensure_init
    device = _ensure_init()
    up = np.asarray(up, float)
    side = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    fwd0 = np.cross(up, side)
    a, e = np.radians(azim), np.radians(elev)
    horiz = np.cos(a) * fwd0 + np.sin(a) * side
    d = -(np.cos(e) * horiz + np.sin(e) * up)            # view direction (towards the object)
    right = np.cross(d, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, d)
    h, w = size
    us = (np.arange(w) + 0.5) / w * 2 - 1
    vs = 1 - (np.arange(h) + 0.5) / h * 2
    U, V = np.meshgrid(us, vs)
    origins = (center[None] - 3 * radius * d[None] + radius * 1.05 * (U.reshape(-1, 1) * right + V.reshape(-1, 1) * cam_up))
    light = -d + 0.6 * cam_up + 0.3 * right
    light /= np.linalg.norm(light)

    @wp.kernel
    def cast(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), direction: wp.vec3,
             out_face: wp.array(dtype=wp.int32), out_n: wp.array(dtype=wp.vec3)):
        tid = wp.tid()
        q = wp.mesh_query_ray(mesh, origins[tid], direction, 1.0e6)
        if q.result:
            out_face[tid] = q.face
            out_n[tid] = q.normal
        else:
            out_face[tid] = -1

    pts = wp.array(np.asarray(vertices, np.float32), dtype=wp.vec3, device=device)
    idx = wp.array(np.asarray(faces, np.int32).ravel(), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=pts, indices=idx)
    n = len(origins)
    o = wp.array(origins.astype(np.float32), dtype=wp.vec3, device=device)
    f = wp.empty(n, dtype=wp.int32, device=device)
    nn = wp.empty(n, dtype=wp.vec3, device=device)
    wp.launch(cast, dim=n, inputs=[mesh.id, o, wp.vec3(*d.astype(np.float32)), f, nn], device=device)
    face, normal = f.numpy(), nn.numpy()
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(normal @ light)
    img = np.ones((n, 3))
    hit = face >= 0
    img[hit] = face_rgb[face[hit]] * shade[hit, None]
    return img.reshape(h, w, 3)


def fig_gallery(agg, out, budget, gallery_meshes, methods):
    from .batch_static import MESHES, REPO
    from .core.mesh import load_input_mesh
    from .core.primitives import PrimitiveSet, primitive_colors, tessellate
    rows = [m for m in gallery_meshes if (out / "runs" / f"{m}_{budget}_{methods[0]}_s0.json").exists()]
    if not rows:
        return
    cols = ["input"] + methods
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.75 * len(cols), 1.75 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, mesh_key in enumerate(rows):
        inp = load_input_mesh(str(REPO / MESHES[mesh_key][0]))
        up = np.eye(3)[{"y": 1, "z": 2}[MESHES[mesh_key][1]]]
        lo, hi = inp.mesh.bounds()
        center, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
        for j, col in enumerate(cols):
            ax = axes[i, j]
            ax.axis("off")
            if col == "input":
                rgb = np.tile([0.78, 0.80, 0.84], (inp.mesh.n_faces, 1))
                img = _render(inp.mesh.vertices, inp.mesh.faces, rgb, center, radius, up)
            else:
                grid = agg.get((mesh_key, budget, col), {}).get("grid")
                p = out / "runs" / f"{mesh_key}_{budget}_{col}{'_g256' if grid == 256 else ''}_s0.json"
                if not p.exists():
                    continue
                prims = PrimitiveSet.from_dict(json.loads(p.read_text(encoding="utf-8"))["result"]["primitives"])
                tm, owner = tessellate(prims, 3)
                colors = primitive_colors(len(prims))[:, :3]
                rgb = colors[owner[tm.faces[:, 0]]]
                img = _render(tm.vertices, tm.faces, rgb, center, radius, up)
            ax.imshow(img)
            if i == 0:
                ax.set_title("Input" if col == "input" else LABEL[col].replace(" · ", "\n"), fontsize=8)
            if j == 0:
                ax.text(-0.05, 0.5, MESH_LABEL[mesh_key], transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=9)
    fig.suptitle(f"N = {budget} primitives (seed 0)", x=0.01, ha="left", fontsize=11)
    plt.subplots_adjust(wspace=0.02, hspace=0.02)
    save(fig, out, f"07_gallery_N{budget}")


def write_table(agg, meshes, budgets, methods, out):
    lines = ["budget,method," + ",".join(["chamfer_l1_pct", "hausdorff95_pct", "iou", "fscore",
                                           "normal_consistency", "fit_time_s", "num_primitives"])]
    for b in budgets:
        for m in methods:
            v = [np.mean([agg[(me, b, m)][k] for me in meshes]) for k in
                 ("chamfer_l1", "hausdorff95", "iou", "fscore", "normal_consistency", "fit_time", "num_primitives")]
            lines.append(f"{b},{m}," + ",".join(f"{x:.4f}" for x in v))
    (out / "figures" / "summary_mean_over_meshes.csv").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/approx_static_benchmark")
    ap.add_argument("--gallery", nargs="*",
                    default=["tpose", "giraffe", "horse", "bunny", "teapot", "fish", "mug", "school_bus"])
    ap.add_argument("--gallery-budgets", nargs="*", type=int, default=[16, 64])
    args = ap.parse_args(argv)
    out = Path(args.out)
    agg, meshes, budgets, methods = load(out)
    full = complete_meshes(agg, meshes, budgets, methods)
    print(f"{len(meshes)} meshes, {len(full)} complete; budgets {budgets}; methods {methods}")
    (out / "figures").mkdir(exist_ok=True)
    fig_curves(agg, full, budgets, methods, out)
    fig_curves(agg, full, budgets, methods, out, reduce=np.median, name="01b_accuracy_vs_budget_median",
               title=f"Median over {len(full)} meshes (robust to single failures)")
    solid = [m for m in full if m not in THIN_WALLED]
    thin = [m for m in full if m in THIN_WALLED]
    if solid:
        fig_curves(agg, solid, budgets, methods, out, name="01c_accuracy_vs_budget_solid",
                   title=f"Mean over {len(solid)} solid meshes ({', '.join(MESH_LABEL[m] for m in solid)})")
    if thin:
        fig_curves(agg, thin, budgets, methods, out, name="01d_accuracy_vs_budget_thin_walled",
                   title=f"Mean over {len(thin)} thin-walled meshes ({', '.join(MESH_LABEL[m] for m in thin)})")
    fig_heatmaps(agg, meshes, budgets, methods, out)
    fig_ranks(agg, full, budgets, methods, out)
    fig_time(agg, full, budgets, methods, out)
    fig_volume(agg, full, budgets, methods, out)
    fig_metric_table(agg, full, budgets, methods, out)
    write_table(agg, full, budgets, methods, out)
    for b in args.gallery_budgets:
        fig_gallery(agg, out, b, args.gallery, methods)


if __name__ == "__main__":
    main()
