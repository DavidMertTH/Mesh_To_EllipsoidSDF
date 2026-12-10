"""Figures and numbers of the SMPL-X benchmarks (pose_eval/bench_smplx.py, bench_collision.py).

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/bench_figures.py

Writes tex/fig/anim_bench.pdf (bind / animated error and fit time against the budget),
tex/fig/quality_time.pdf (animated error against fit time) and tex/fig/collision_memory.pdf
(signed-distance error against memory), and prints the numbers used in the text to
scripts/bench_numbers.txt.  Marching-Primitives and Light-SQ: per body and budget the grid with
the lower bind-pose error (as in Table 2); its time is the time of that run.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
FIG = PAPER / "tex" / "fig"
B = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval/out/bench_smplx")
INK, GRID = "#120C10", "#D9D6D8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.linewidth": 0.6})
BODIES = ["f_slim", "f_round", "m_avg", "m_heavy"]
BUDGETS = [16, 32, 64, 128, 200]
STYLE = {  # key: (label, color, linestyle, marker)
    "dpc_mlp": ("DPC (ours), neural JF", "#EE4442", "-", "o"),
    "dpc_rigid": ("DPC (ours), rigid", "#EE4442", "--", "o"),
    "ellipsdf_sq": ("DPC fit without skeleton", "#E89A98", ":", "o"),
    "marching_primitives": ("Marching-Primitives", "#3F6FB3", "-", "s"),
    "light_sq": ("Light-SQ", "#409E70", "-", "^"),
    "morphit": ("MorphIt", "#E0912F", "-", "D"),
    "primitive_anything": ("PrimitiveAnything", "#8C8790", "-", "v"),
}
ORDER = list(STYLE)
lines_out = []


def say(text):
    print(text)
    lines_out.append(text)


def load_anim():
    with open(B / "animated_M20000.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    acc = defaultdict(lambda: defaultdict(list))         # (body, method, N) -> {"bind": [...], "pose": [...]}
    for r in rows:
        key = (r["body"], r["method"], int(r["budget"]))
        acc[key]["bind" if int(r["pose"]) == -1 else "pose"].append(float(r["chamfer"]))
    return {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in acc.items()}


def load_times():
    t = {}
    for line in (B / "static" / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        t[(r["mesh"], r["method"], r["budget"])] = float(r["wall_time"])
    for body in BODIES:
        for n in BUDGETS:
            d = B / "dpc" / f"{body}_N{n}"
            if not (d / "fit_timing.json").exists():
                continue
            f = json.loads((d / "fit_timing.json").read_text())
            j = json.loads((d / "njf_timing_s100.json").read_text())
            base = f["sdf_seconds"] + f["base_seconds"]
            t[(body, "dpc_rigid", n)] = base
            t[(body, "dpc_mlp", n)] = base + j["njf_seconds"]
    return t


def resolve(anim, times):
    """Per method and budget: mean over bodies of bind error, animated error and fit time."""
    out = {}
    for method in ORDER:
        for n in BUDGETS:
            vals = []
            for body in BODIES:
                key = method
                if method in ("marching_primitives", "light_sq"):
                    cands = [m for m in (method, method + "_g256") if (body, m, n) in anim]
                    if not cands:
                        continue
                    key = min(cands, key=lambda m: anim[(body, m, n)]["bind"])
                if (body, key, n) in anim and (body, key, n) in times:
                    a = anim[(body, key, n)]
                    vals.append((a["bind"], a["pose"], times[(body, key, n)]))
            if vals:
                v = np.asarray(vals)
                out[(method, n)] = {"bind": v[:, 0].mean(), "pose": v[:, 1].mean(), "time": v[:, 2].mean(),
                                    "time_min": v[:, 2].min(), "time_max": v[:, 2].max(), "bodies": len(v)}
    return out


def plain_log_ticks(axis, values):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def style_axis(ax, xlabel, ylabel, logx=True, logy=True, yticks=None):
    if logx:
        ax.set_xscale("log", base=2 if xlabel.startswith("primitive") else 10)
    if logy:
        ax.set_yscale("log")
        if yticks:
            plain_log_ticks(ax.yaxis, yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def anim_figure(res):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15))
    for method in ORDER:
        label, color, ls, mk = STYLE[method]
        ns = [n for n in BUDGETS if (method, n) in res]
        if not ns:
            continue
        kw = dict(color=color, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label)
        if method != "dpc_rigid":
            axes[0].plot(ns, [res[(method, n)]["bind"] for n in ns], **kw)
        axes[1].plot(ns, [res[(method, n)]["pose"] for n in ns], **kw)
        axes[2].plot(ns, [res[(method, n)]["time"] for n in ns], **kw)
    ticks = [2, 3, 5, 10, 20, 40]
    style_axis(axes[0], "primitive budget N", "Chamfer distance [mm]", yticks=ticks)
    style_axis(axes[1], "primitive budget N", "Chamfer distance [mm]", yticks=ticks)
    style_axis(axes[2], "primitive budget N", "fit time [s]", yticks=[2, 5, 10, 20, 50, 100, 200])
    lo = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    hi = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes[:2]:
        ax.set_ylim(lo, hi)
    for ax, title in zip(axes, ("(a) bind pose", "(b) random body poses", "(c) fit time")):
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(n) for n in BUDGETS])
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2)
    fig.savefig(FIG / "anim_bench.pdf")
    fig.savefig(FIG / "anim_bench.png", dpi=170)
    plt.close(fig)


def quality_time_figure(res):
    fig, ax = plt.subplots(figsize=(3.33, 2.9))
    for method in ORDER:
        if method == "dpc_rigid":
            continue
        label, color, ls, mk = STYLE[method]
        ns = [n for n in BUDGETS if (method, n) in res]
        if not ns:
            continue
        x = [res[(method, n)]["time"] for n in ns]
        y = [res[(method, n)]["pose"] for n in ns]
        ax.plot(x, y, color=color, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label)
        if method == "dpc_mlp":
            for n, xi, yi in zip(ns, x, y):  # budget labels
                ax.annotate(f"N={n}", (xi, yi), textcoords="offset points", xytext=(4, 3), fontsize=6, color=color)
    style_axis(ax, "fit time [s] (bind-pose fit + pose model)", "Chamfer distance, random poses [mm]",
               yticks=[3, 5, 10, 20, 40])
    plain_log_ticks(ax.xaxis, [2, 5, 10, 20, 50, 100, 200])
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(FIG / "quality_time.pdf")
    fig.savefig(FIG / "quality_time.png", dpi=170)
    plt.close(fig)


def collision_figure():
    path = B / "collision" / "collision.csv"
    if not path.exists():
        return
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["rep"], int(r["param"]) if r["rep"] != "mesh" else int(r["param"]) // 100 * 100)
        phase = "bind" if int(r["pose"]) == -1 else "pose"
        for col in ("mae", "p95", "sign", "bytes", "bytes_animated", "bake_s"):
            agg[(key, phase)][col].append(float(r[col]))
    reps = {"voxel": ("voxel SDF (16³–256³)", "#3F6FB3", "s"),
            "mesh": ("reduced mesh SDF (500–5000 triangles)", "#409E70", "^"),
            "dpc_static": ("DPC (ours), rigid (N = 16–128)", "#EE4442", "o"),
            "dpc_dynamic": ("DPC (ours), neural JF", "#EE4442", "o")}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for phase, ax in zip(("bind", "pose"), axes):
        for rep, (label, color, mk) in reps.items():
            if phase == "bind" and rep == "dpc_dynamic":
                continue
            keys = sorted({k for (k, ph) in agg if k[0] == rep and ph == phase}, key=lambda k: k[1])
            if not keys:
                continue
            mem_col = "bytes" if phase == "bind" or rep == "dpc_static" else "bytes_animated"
            x = [np.mean(agg[(k, phase)][mem_col]) for k in keys]
            y = [np.mean(agg[(k, phase)]["mae"]) for k in keys]
            ls = "--" if rep == "dpc_static" and phase == "pose" else "-"
            if phase == "bind" and rep == "dpc_static":
                label = "DPC (ours), N = 16–128"
            if phase == "pose" and rep == "voxel":
                label = "voxel SDF, re-baked every frame"
            if phase == "pose" and rep == "mesh":
                label = "reduced mesh, skinned"
            ax.plot(x, y, color=color, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label)
            for k, xi, yi in zip(keys, x, y):
                say(f"collision {phase} {rep} {k[1]}: {xi / 1024:.1f} KiB, MAE {yi:.2f} mm, "
                    f"p95 {np.mean(agg[(k, phase)]['p95']):.2f} mm, sign errors {100 * np.mean(agg[(k, phase)]['sign']):.2f} %"
                    + (f", bake {np.mean(agg[(k, phase)]['bake_s']) * 1000:.0f} ms" if rep == "voxel" else ""))
        style_axis(ax, "memory", "mean |signed distance error| [mm]", yticks=[0.2, 0.5, 1, 2, 5, 10, 20])
        from matplotlib.ticker import FixedLocator, NullLocator
        ax.xaxis.set_major_locator(FixedLocator([1024, 10240, 102400, 1048576, 10485760]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: {1024: "1 KiB", 10240: "10 KiB", 102400: "100 KiB", 1048576: "1 MiB", 10485760: "10 MiB"}.get(int(round(v)), "")))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title("(a) bind pose" if phase == "bind" else "(b) random body poses", fontsize=7.5)
        ax.legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "collision_memory.pdf")
    fig.savefig(FIG / "collision_memory.png", dpi=170)
    plt.close(fig)


def main():
    anim, times = load_anim(), load_times()
    res = resolve(anim, times)
    for (method, n), v in sorted(res.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1])):
        say(f"{method:20s} N={n:3d}: bind {v['bind']:6.2f} mm, poses {v['pose']:6.2f} mm "
            f"(x{v['pose'] / v['bind']:.2f}), time {v['time']:7.1f} s [{v['time_min']:.1f}-{v['time_max']:.1f}] "
            f"({v['bodies']} bodies)")
    anim_figure(res)
    quality_time_figure(res)
    collision_figure()
    (PAPER / "scripts" / "bench_numbers.txt").write_text("\n".join(lines_out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
