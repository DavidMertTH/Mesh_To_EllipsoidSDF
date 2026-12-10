"""Animated SMPL-X comparison with the field metric (pose_eval/out/bench_smplx/animated_field.csv).

Same protocol as bench_anim.py (every method with the better of its two attachments, chosen by
the mean error in the random poses; DPC with neural joint functions trained on all joints), but
MAE / RMS of the signed-distance error in the surface band and the contact-normal error.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/bench_anim_field.py
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

import bench_anim as ba
import bench_figures as bf
from bench_figures import B, BUDGETS, BODIES, FIG, plt, say, style_axis, plain_log_ticks

KEYS = ("mae", "rms", "ne", "e95", "sign")


def load():
    rows = list(csv.DictReader(open(B / "animated_field.csv", newline="", encoding="utf-8")))
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["set"], r["model"], int(r["budget"]))
        phase = "bind" if int(r["pose"]) == -1 else "pose"
        for k in KEYS:
            acc[key][f"{phase}_{k}"].append(float(r[k]))
    return {k: {x: float(np.mean(v)) for x, v in d.items()} for k, d in acc.items()}


def resolve(anim, t, sf, suffix=""):
    out = {}
    for method in ba.ORDER:
        if method == "superfit":
            for p in ba.PARSIMONY:
                vals = [(anim[(b, "superfit" + suffix, sf[(b, p)])], t[(b, "superfit", sf[(b, p)])], sf[(b, p)])
                        for b in BODIES if (b, p) in sf and (b, "superfit" + suffix, sf[(b, p)]) in anim]
                if vals:
                    out[(method, p)] = {**{k: float(np.mean([v[0][k] for v in vals])) for k in vals[0][0]},
                                        "time": float(np.mean([v[1] for v in vals])),
                                        "count": float(np.mean([v[2] for v in vals])), "bodies": len(vals)}
            continue
        for n in BUDGETS + [160]:
            vals = []
            for body in BODIES:
                key = method + (suffix if method not in (ba.MAIN_MLP, "dpc_rigid") else "")
                if method in ("marching_primitives", "light_sq"):
                    cands = [m + suffix for m in (method, method + "_g256") if (body, m + suffix, n) in anim]
                    if not cands:
                        continue
                    key = min(cands, key=lambda m: anim[(body, m, n)]["bind_mae"])
                tkey = (body, key.replace(suffix, "") if suffix else key, n)
                if (body, key, n) in anim:
                    vals.append((anim[(body, key, n)], t.get(tkey, np.nan)))
            if vals:
                out[(method, n)] = {**{k: float(np.mean([v[0][k] for v in vals])) for k in vals[0][0]},
                                    "time": float(np.nanmean([v[1] for v in vals])), "count": n, "bodies": len(vals)}
    return out


def best(blend, dom):
    out, choice = {}, {}
    for key, v in blend.items():
        d = dom.get(key)
        if key[0] in (ba.MAIN_MLP, "dpc_rigid") or d is None or v["pose_mae"] <= d["pose_mae"]:
            out[key], choice[key] = v, "blended"
        else:
            out[key], choice[key] = d, "dominant bone"
    return out, choice


def xs_ys(res, method, key):
    if method == "superfit":
        pts = sorted((res[(method, p)]["count"], res[(method, p)][key]) for p in ba.PARSIMONY if (method, p) in res)
    else:
        pts = [(n, res[(method, n)][key]) for n in sorted({k[1] for k in res if k[0] == method}) if (method, n) in res]
    return [p[0] for p in pts], [p[1] for p in pts]


def figure(res):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.15))
    for method in ba.ORDER:
        label, color, ls, mk = ba.STYLE[method]
        kw = dict(color=color, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label)
        x, y = xs_ys(res, method, "bind_mae")
        if not x:
            continue
        if method != "dpc_rigid":
            axes[0].plot(x, y, **kw)
        axes[1].plot(*xs_ys(res, method, "pose_mae"), **kw)
        axes[2].plot(*xs_ys(res, method, "pose_ne"), **dict(kw, label=None))
        axes[3].plot(*xs_ys(res, method, "time"), **dict(kw, label=None))
    ticks = [1, 2, 3, 5, 10, 20, 40]
    style_axis(axes[0], "primitive budget N", "mean |distance error| [mm]", yticks=ticks)
    style_axis(axes[1], "primitive budget N", "mean |distance error| [mm]", yticks=ticks)
    style_axis(axes[2], "primitive budget N", "normal error [deg]", logy=False)
    style_axis(axes[3], "primitive budget N", "fit time [s]", yticks=[2, 5, 10, 20, 50, 100, 200, 500, 1000])
    lo = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    hi = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes[:2]:
        ax.set_ylim(lo, hi)
    for ax, title in zip(axes, ("(a) bind pose", "(b) random body poses", "(c) normals, random poses", "(d) fit time")):
        ax.set_title(title, fontsize=7.2)
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(n) for n in BUDGETS], fontsize=5.8)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.8)
    fig.savefig(FIG / "anim_bench.pdf")
    fig.savefig(B / "anim_bench_field_preview.png", dpi=170)
    plt.close(fig)


def quality_time(res):
    fig, ax = plt.subplots(figsize=(3.33, 2.95))
    for method in ba.ORDER:
        if method == "dpc_rigid":
            continue
        label, color, ls, mk = ba.STYLE[method]
        keys = [k for k in res if k[0] == method and k[1] != 160]
        if not keys:
            continue
        pts = sorted((res[k]["time"], res[k]["pose_mae"], k[1]) for k in keys if np.isfinite(res[k]["time"]))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls, marker=mk, ms=3.4, lw=1.1, label=label)
        if method == ba.MAIN_MLP:
            for x, y, n in pts:
                left = n == 32
                ax.annotate(f"N={n}", (x, y), textcoords="offset points", xytext=(-5 if left else 5, -3),
                            ha="right" if left else "left", fontsize=6, color=color)
    style_axis(ax, "fit time [s] (bind-pose fit + pose model)", "MAE in random poses [mm]",
               yticks=[1, 2, 3, 5, 10, 20, 40])
    plain_log_ticks(ax.xaxis, [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(FIG / "quality_time.pdf")
    fig.savefig(B / "quality_time_field_preview.png", dpi=170)
    plt.close(fig)


def table(res, budgets=(64, 200)):
    rows = []
    for method in ba.ORDER:
        if method == "superfit":
            for p in ba.PARSIMONY:
                if (method, p) in res:
                    v = res[(method, p)]
                    rows.append(f"    SuperFit ($n \\approx {v['count']:.0f}$) & \\multicolumn{{3}}{{c}}{{{v['pose_mae']:.2f} / "
                                f"{v['pose_rms']:.1f} / {v['pose_ne']:.0f}}} & & & & {v['time']:.0f} \\\\")
            continue
        cells = []
        for n in budgets:
            v = res.get((method, n))
            cells += ["--"] * 3 if v is None else [f"{v['pose_mae']:.2f}", f"{v['pose_rms']:.1f}", f"{v['pose_ne']:.0f}"]
        tv = res.get((method, budgets[-1]))
        rows.append(f"    {ba.STYLE[method][0]} & " + " & ".join(cells) + f" & {tv['time']:.0f} \\\\")
    head = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"    \toprule",
            rf"    & \multicolumn{{3}}{{c}}{{$N = {budgets[0]}$}} & \multicolumn{{3}}{{c}}{{$N = {budgets[1]}$}} & \\",
            r"    \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"    Method & MAE & RMS & NE & MAE & RMS & NE & Time [s] \\", r"    \midrule"]
    (bf.PAPER / "scripts" / "anim_table.tex").write_text("\n".join(head + rows + [r"    \bottomrule", r"\end{tabular}"]) + "\n",
                                                        encoding="utf-8")


def main():
    anim = load()
    t, sf = ba.times()
    res, choice = best(resolve(anim, t, sf), resolve(anim, t, sf, "@dom"))
    say("== animated, field metric (MAE / RMS mm, NE deg; best attachment per method)")
    for key in sorted(res, key=lambda k: (ba.ORDER.index(k[0]), k[1])):
        v = res[key]
        say(f"{key[0]:20s} {key[1]!s:7s} n={v['count']:6.1f}: bind MAE {v['bind_mae']:5.2f} NE {v['bind_ne']:4.1f} | "
            f"poses MAE {v['pose_mae']:6.2f} RMS {v['pose_rms']:6.2f} NE {v['pose_ne']:4.1f} sign {100 * v['pose_sign']:4.1f}% "
            f"| time {v['time']:6.1f} s [{choice[key]}]")
    for tag in ("_nozones",):
        for n in (128,):
            a = [anim[(b, f"dpc_mlp{tag}", n)] for b in BODIES if (b, f"dpc_mlp{tag}", n) in anim]
            if a:
                say(f"dpc_mlp{tag} N={n}: bind MAE {np.mean([x['bind_mae'] for x in a]):.2f}, "
                    f"poses MAE {np.mean([x['pose_mae'] for x in a]):.2f} NE {np.mean([x['pose_ne'] for x in a]):.1f}")
    figure(res)
    quality_time(res)
    table(res)
    (bf.PAPER / "scripts" / "bench_anim_field_numbers.txt").write_text("\n".join(bf.lines_out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
