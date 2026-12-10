"""Animated SMPL-X comparison after the review (animated_v2_M20000.csv): figures, table, numbers.

Every static method is animated with DPC's own blended four-bone attachment (Eq. 8); the
dominant-bone variant (``<method>@dom``) is reported in the text.  DPC's joint functions are
trained on the joints the test poses move (``dpc_mlp_body``), the variant trained on all joints
(``dpc_mlp``) is reported in the text.  SuperFit appears at the primitive counts it chooses.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/bench_anim.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

import bench_figures as bf
from bench_figures import B, BUDGETS, BODIES, FIG, plt, say, style_axis, plain_log_ticks

MAIN_MLP = "dpc_mlp"
STYLE = {  # key: (label, color, linestyle, marker)
    MAIN_MLP: ("DPC (ours), neural JF", "#EE4442", "-", "o"),
    "dpc_rigid": ("DPC (ours), rigid", "#EE4442", "--", "o"),
    "ellipsdf_sq": ("DPC fit without skeleton", "#E89A98", ":", "o"),
    "marching_primitives": ("Marching-Primitives", "#3F6FB3", "-", "s"),
    "light_sq": ("Light-SQ", "#409E70", "-", "^"),
    "morphit": ("MorphIt", "#E0912F", "-", "D"),
    "primitive_anything": ("PrimitiveAnything", "#8C8790", "-", "v"),
    "superfit": ("SuperFit (own count)", "#4DB6AC", "-", "P"),
}
ORDER = list(STYLE)
PARSIMONY = [1e-3, 2.5e-4]


def load():
    with open(B / "animated_v2_M20000.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["body"], r["method"], int(r["budget"]))
        phase = "bind" if int(r["pose"]) == -1 else "pose"
        acc[key][phase].append(float(r["chamfer"]))
        if phase == "pose":
            acc[key]["h95"].append(float(r["hd95"]))
            acc[key]["p999"].append(float(r["c2m_p999"]))
            acc[key]["max"].append(float(r["c2m_max"]))
    out = {}
    for k, d in acc.items():
        out[k] = {"bind": float(np.mean(d["bind"])), "pose": float(np.mean(d["pose"])), "h95": float(np.mean(d["h95"])),
                  "p999": float(np.mean(d["p999"])), "max": float(np.max(d["max"])),
                  "max_median": float(np.median(d["max"]))}
    return out


def times():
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
            base = f["sdf_seconds"] + f["base_seconds"]
            t[(body, "dpc_rigid", n)] = base
            for tag, name in (("", "dpc_mlp"), ("_body", "dpc_mlp_body")):
                p = d / f"njf_timing{tag}_s100.json"
                if p.exists():
                    t[(body, name, n)] = base + json.loads(p.read_text())["njf_seconds"]
    sf = {}
    for body in BODIES:
        for p in PARSIMONY:
            f = B / "superfit" / f"{body}_p{p:g}.npz"
            if f.exists():
                with np.load(f) as d:
                    n = int(np.count_nonzero(d["prim_fcount"]))
                    t[(body, "superfit", n)] = float(d["fit_time"])
                    sf[(body, p)] = n
    return t, sf


def resolve(anim, t, sf, suffix=""):
    """Mean over bodies per method and budget (SuperFit: per parsimony weight, x = mean count)."""
    out = {}
    for method in ORDER:
        if method == "superfit":
            for p in PARSIMONY:
                vals = [(anim[(b, "superfit" + suffix, sf[(b, p)])], t[(b, "superfit", sf[(b, p)])], sf[(b, p)])
                        for b in BODIES if (b, p) in sf and (b, "superfit" + suffix, sf[(b, p)]) in anim]
                if vals:
                    out[(method, p)] = {**{k: float(np.mean([v[0][k] for v in vals])) for k in ("bind", "pose", "h95", "p999")},
                                        "max": float(np.max([v[0]["max"] for v in vals])),
                                        "time": float(np.mean([v[1] for v in vals])),
                                        "count": float(np.mean([v[2] for v in vals])), "bodies": len(vals)}
            continue
        for n in BUDGETS:
            vals = []
            for body in BODIES:
                key = method + (suffix if method not in (MAIN_MLP, "dpc_mlp", "dpc_rigid") else "")
                if method in ("marching_primitives", "light_sq"):
                    cands = [m + suffix for m in (method, method + "_g256") if (body, m + suffix, n) in anim]
                    if not cands:
                        continue
                    key = min(cands, key=lambda m: anim[(body, m, n)]["bind"])
                tkey = (body, key.replace(suffix, "") if suffix else key, n)
                if (body, key, n) in anim and tkey in t:
                    a = anim[(body, key, n)]
                    vals.append((a["bind"], a["pose"], a["p999"], a["max"], t[tkey], a["h95"]))
            if vals:
                v = np.asarray(vals)
                out[(method, n)] = {"bind": v[:, 0].mean(), "pose": v[:, 1].mean(), "p999": v[:, 2].mean(),
                                    "max": v[:, 3].max(), "time": v[:, 4].mean(), "h95": v[:, 5].mean(),
                                    "count": n, "bodies": len(v)}
    return out


def best_attachment(blend, dom):
    """Every method without a skeleton with the better of its two attachments (lower mean error
    in the random poses), chosen per budget; DPC rows come from ``blend`` (they have one)."""
    out, choice = {}, {}
    for key, v in blend.items():
        d = dom.get(key)
        if key[0] in (MAIN_MLP, "dpc_mlp_body", "dpc_rigid") or d is None or v["pose"] <= d["pose"]:
            out[key], choice[key] = v, "blended"
        else:
            out[key], choice[key] = d, "dominant bone"
    return out, choice


def xs_ys(res, method, key):
    if method == "superfit":
        pts = sorted((res[(method, p)]["count"], res[(method, p)][key]) for p in PARSIMONY if (method, p) in res)
    else:
        pts = [(n, res[(method, n)][key]) for n in BUDGETS if (method, n) in res]
    return [p[0] for p in pts], [p[1] for p in pts]


def anim_figure(res):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for method in ORDER:
        label, color, ls, mk = STYLE[method]
        kw = dict(color=color, ls=ls, marker=mk, ms=3.4, lw=1.1, label=label)
        x, y = xs_ys(res, method, "bind")
        if not x:
            continue
        if method != "dpc_rigid":
            axes[0].plot(x, y, **kw)
        axes[1].plot(*xs_ys(res, method, "pose"), **kw)
        axes[2].plot(*xs_ys(res, method, "time"), **dict(kw, label=None))
    ticks = [1, 2, 3, 5, 10, 20, 40]
    style_axis(axes[0], "primitive budget N", "Chamfer distance [mm]", yticks=ticks)
    style_axis(axes[1], "primitive budget N", "Chamfer distance [mm]", yticks=ticks)
    style_axis(axes[2], "primitive budget N", "fit time [s]", yticks=[2, 5, 10, 20, 50, 100, 200, 500, 1000])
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
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.2)
    fig.savefig(FIG / "anim_bench.pdf")
    fig.savefig(B / "anim_bench_preview.png", dpi=170)
    plt.close(fig)


def quality_time_figure(res):
    fig, ax = plt.subplots(figsize=(3.33, 2.95))
    offsets = {16: (5, 2), 32: (5, -9), 64: (5, 3), 128: (5, -9)}
    for method in ORDER:
        if method == "dpc_rigid":
            continue
        label, color, ls, mk = STYLE[method]
        if method == "superfit":
            keys = [p for p in PARSIMONY if (method, p) in res]
        else:
            keys = [n for n in BUDGETS if (method, n) in res]
        if not keys:
            continue
        pts = sorted((res[(method, k)]["time"], res[(method, k)]["pose"], k) for k in keys)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls, marker=mk, ms=3.4, lw=1.1, label=label)
        if method == MAIN_MLP:
            for x, y, n in pts:
                ax.annotate(f"N={n}", (x, y), textcoords="offset points", xytext=offsets.get(n, (4, 3)),
                            fontsize=6, color=color)
    style_axis(ax, "fit time [s] (bind-pose fit + pose model)", "Chamfer distance, random poses [mm]",
               yticks=[2, 3, 5, 10, 20, 40])
    plain_log_ticks(ax.xaxis, [2, 5, 10, 20, 50, 100, 200, 500, 1000])
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(FIG / "quality_time.pdf")
    fig.savefig(B / "quality_time_preview.png", dpi=170)
    plt.close(fig)


def table(res, budget=64):
    """LaTeX rows: bind, poses, ratio, protrusion tail and time at one budget (SuperFit: both weights)."""
    rows = []
    for method in ORDER:
        keys = [(method, p) for p in PARSIMONY] if method == "superfit" else [(method, budget)]
        for k in keys:
            if k not in res:
                continue
            v = res[k]
            label = STYLE[method][0]
            if method == "superfit":
                label = f"SuperFit ($\\approx${v['count']:.0f} prim.)"
            rows.append(f"        {label} & {v['bind']:.2f} & {v['pose']:.2f} & {v['pose'] / v['bind']:.1f} & "
                        f"{v['h95']:.0f} & {v['time']:.0f} \\\\")
    head = [r"\begin{tabular}{@{}lrrrrr@{}}", r"    \toprule",
            r"    Method & Bind & Poses & Ratio & H95 & Time [s] \\", r"    \midrule"]
    tail = [r"    \bottomrule", r"\end{tabular}"]
    (bf.PAPER / "scripts" / f"anim_table_N{budget}.tex").write_text("\n".join(head + rows + tail) + "\n",
                                                                   encoding="utf-8")
    return rows


def table_two(res, budgets):
    """One LaTeX table with two budgets side by side: poses, ratio to the bind pose, H95; time at
    the larger budget.  SuperFit (own counts) in its own rows."""
    rows = []
    for method in ORDER:
        if method == "superfit":
            for p in PARSIMONY:
                if (method, p) in res:
                    v = res[(method, p)]
                    rows.append(f"    SuperFit ($n \\approx {v['count']:.0f}$) & \\multicolumn{{3}}{{c}}{{"
                                f"{v['pose']:.2f} / {v['pose'] / v['bind']:.1f} / {v['h95']:.0f}}} & & & & {v['time']:.0f} \\\\")
            continue
        cells = []
        for n in budgets:
            v = res.get((method, n))
            cells += ["--"] * 3 if v is None else [f"{v['pose']:.2f}", f"{v['pose'] / v['bind']:.1f}", f"{v['h95']:.0f}"]
        tv = res.get((method, budgets[-1]))
        rows.append(f"    {STYLE[method][0]} & " + " & ".join(cells) + f" & {tv['time']:.0f} \\\\" if tv else "")
    head = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"    \toprule",
            rf"    & \multicolumn{{3}}{{c}}{{$N = {budgets[0]}$}} & \multicolumn{{3}}{{c}}{{$N = {budgets[1]}$}} & \\",
            r"    \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"    Method & Poses & Ratio & H95 & Poses & Ratio & H95 & Time [s] \\", r"    \midrule"]
    tail = [r"    \bottomrule", r"\end{tabular}"]
    (bf.PAPER / "scripts" / "anim_table.tex").write_text("\n".join(head + [r for r in rows if r] + tail) + "\n",
                                                        encoding="utf-8")


def main():
    anim = load()
    t, sf = times()
    blend = resolve(anim, t, sf)
    dom = resolve(anim, t, sf, suffix="@dom")
    res, choice = best_attachment(blend, dom)
    say("== animated v2: every method with its better attachment (blended four-bone or dominant bone)")
    for key in sorted(res, key=lambda k: (ORDER.index(k[0]), k[1])):
        v = res[key]
        b, d = blend.get(key), dom.get(key)
        say(f"{key[0]:20s} {key[1]!s:7s} n={v['count']:6.1f}: bind {v['bind']:6.2f}, poses {v['pose']:6.2f} "
            f"(x{v['pose'] / v['bind']:.2f}), H95 {v['h95']:5.1f}, p99.9 {v['p999']:5.1f}, max {v['max']:5.1f} mm, "
            f"time {v['time']:7.1f} s [{choice[key]}]"
            + (f" | blended {b['pose']:6.2f} / dominant {d['pose']:6.2f}" if b and d else ""))
    for n in BUDGETS:
        a = [anim[(bd, "dpc_mlp_body", n)]["pose"] for bd in BODIES if (bd, "dpc_mlp_body", n) in anim]
        if a:
            say(f"dpc_mlp_body (body joints trained) N={n}: poses {np.mean(a):.2f}")
    anim_figure(res)
    quality_time_figure(res)
    for n in (64, 128, 200):
        table(res, n)
    table_two(res, (64, 200))
    (bf.PAPER / "scripts" / "bench_anim_numbers.txt").write_text("\n".join(bf.lines_out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
