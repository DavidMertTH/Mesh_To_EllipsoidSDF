"""Step 5: tables (Markdown) and figures (PDF/PNG) of the pose-model evaluation.

    .venv/Scripts/python.exe pose_eval/report.py <run> [M]
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REGIONS  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "tpose200"
M = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
DIR = Path(__file__).resolve().parent / "out" / RUN
FIG = DIR / "figures"
FIG.mkdir(exist_ok=True)

# Thesis palette (farbpalette.md), slightly deepened so that the four
# categorical slots pass the colour validator; "rigid" is the neutral baseline.
INK, GRID = "#120C10", "#D9D6D8"
# The key fits with free centres ("morph", "jf_keys") are left out: their key
# pipeline is defective (see ERGEBNISSE.md, Sec. 4).  The morph targets and the
# joint functions fitted to keys are the variants with locked centres.
ALL_GROUPS = ["rigid", "morph_locked", "jf_keys_locked", "jf_direct", "njf_direct"]
GROUPS = list(ALL_GROUPS)           # narrowed to the models present in main()
LABEL = {"rigid": "Rigid (no change)", "morph_locked": "Morph targets", "jf_keys_locked": "JF fit to keys",
         "jf_direct": "JF direct fit", "njf_direct": "Neural JF direct fit"}
SHORT = {"rigid": "Rigid", "morph_locked": "Morph targets", "jf_keys_locked": "JF keys",
         "jf_direct": "JF direct", "njf_direct": "Neural JF direct"}
COLOR = {"rigid": "#8C8790", "morph_locked": "#EE4442", "jf_keys_locked": "#E0912F",
         "jf_direct": "#409E70", "njf_direct": "#3F6FB3"}
HATCH = {}
DASH = {}
MARKER = {"rigid": "o", "morph_locked": "s", "jf_keys_locked": "^", "jf_direct": "D", "njf_direct": "v"}
SETS = ["bind", "random", "systematic", "extrapolation", "fight", "dance"]
SET_LABEL = {"bind": "Bind pose", "random": "Random poses (held out)",
             "systematic": "Systematic poses (morph training poses)",
             "extrapolation": "Full joint range (extrapolation)", "fight": "Animation: Fight Idle",
             "dance": "Animation: Dancing"}
HEIGHT = 1.983643889427185          # body height in normalized units (bind pose)
UNIT = 1e3                          # tables in 10^-3 normalized units

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "text.color": INK, "axes.linewidth": 0.6})


def pastel(hex_color, t=0.35):
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], float)
    return tuple((255 - t * (255 - c)) / 255)


def group_of(model: str) -> str:
    for g in ("jf_direct", "njf_direct"):
        if model.startswith(g + "_s"):
            return g
    return model


def load_rows():
    with open(DIR / f"metrics_M{M}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_pose(rows, metric):
    """{set: {group: {seed_model: {pose: value}}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in rows:
        out[r["set"]][group_of(r["model"])][r["model"]][int(r["pose"])] = float(r[metric])
    return out


def seed_matrix(data):
    """(models, poses) array per group, poses aligned."""
    models = sorted(data)
    poses = sorted(set.intersection(*(set(data[m]) for m in models)))
    return np.array([[data[m][p] for p in poses] for m in models]), poses


def summary(rows, metric):
    pp = per_pose(rows, metric)
    table = {}
    for s in SETS:
        for g in GROUPS:
            if g not in pp.get(s, {}):
                continue
            mat, _ = seed_matrix(pp[s][g])
            per_seed = mat.mean(axis=1)
            table[s, g] = (float(per_seed.mean()), float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
                           len(per_seed), mat.shape[1])
    return table, pp


def bootstrap_diff(a, b, n=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(np.mean(d < 0))


def fmt(mean, std):
    return f"{mean * UNIT:.2f}" + (f" ± {std * UNIT:.2f}" if std is not None else "")


def markdown_tables(rows):
    lines = []
    for metric, title in (("chamfer", "Chamfer distance d_CD"), ("rms", "RMS distance d_RMS"),
                          ("completeness", "Skin → composition (gaps)"),
                          ("accuracy", "Composition → skin (protrusions)"), ("hd95", "95th percentile distance")):
        table, _ = summary(rows, metric)
        lines.append(f"\n### {title} (10⁻³ normalized units; mean over poses, ± std over 3 seeds)\n")
        lines.append("| Test set | " + " | ".join(LABEL[g] for g in GROUPS) + " |")
        lines.append("|---|" + "---:|" * len(GROUPS))
        for s in SETS:
            cells = []
            best = min((table[s, g][0] for g in GROUPS if (s, g) in table and g != "rigid"), default=None)
            for g in GROUPS:
                if (s, g) not in table:
                    cells.append("–")
                    continue
                m, sd, _, n = table[s, g]
                cell = fmt(m, sd)
                cells.append(f"**{cell}**" if best is not None and m == best else cell)
            n = next((table[s, g][3] for g in GROUPS if (s, g) in table), 0)
            if n == 0:
                continue
            lines.append(f"| {SET_LABEL[s]} ({n}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired(rows):
    _, pp = summary(rows, "chamfer")
    lines = ["\n### Paired comparisons of d_CD (seed-averaged per pose; 95 % bootstrap CI; share of poses where A < B)\n",
             "| Test set | A vs. B | mean(A − B) [10⁻³] | 95 % CI | A better in |", "|---|---|---:|---|---:|"]
    pairs = [("morph_locked", "rigid"), ("jf_keys_locked", "morph_locked"), ("jf_direct", "morph_locked"),
             ("jf_direct", "jf_keys_locked"), ("njf_direct", "jf_direct")]
    for s in ("random", "systematic", "extrapolation", "fight", "dance"):
        for a, b in pairs:
            if a not in pp[s] or b not in pp[s]:
                continue
            ma, pa = seed_matrix(pp[s][a])
            mb, pb = seed_matrix(pp[s][b])
            common = sorted(set(pa) & set(pb))
            va = ma.mean(0)[[pa.index(p) for p in common]]
            vb = mb.mean(0)[[pb.index(p) for p in common]]
            mean, lo, hi, win = bootstrap_diff(va, vb)
            lines.append(f"| {SET_LABEL[s]} | {LABEL[a]} vs. {LABEL[b]} | {mean * UNIT:+.2f} | "
                         f"[{lo * UNIT:+.2f}, {hi * UNIT:+.2f}] | {100 * win:.0f} % |")
    return "\n".join(lines)


def region_table(rows, set_name="random"):
    acc = defaultdict(lambda: np.zeros((len(REGIONS), 4)))
    for r in rows:
        if r["set"] != set_name:
            continue
        g = group_of(r["model"])
        for k in range(len(REGIONS)):
            acc[g][k] += [float(r[f"r{k}_sum_m2c"]), float(r[f"r{k}_n_m2c"]),
                          float(r[f"r{k}_sum_c2m"]), float(r[f"r{k}_n_c2m"])]
    out = {}
    for g, a in acc.items():
        out[g] = 0.5 * (a[:, 0] / np.maximum(a[:, 1], 1) + a[:, 2] / np.maximum(a[:, 3], 1))
    return out


def fig_sets(rows):
    _, pp = summary(rows, "chamfer")
    panels = [s for s in ("random", "systematic", "extrapolation", "fight", "dance") if s in pp]
    fig, axes = plt.subplots(1, len(panels), figsize=(1.45 * len(panels) + 0.5, 3.1), sharey=False,
                             squeeze=False)
    axes = axes[0]
    for ax, s in zip(axes, panels):
        data, labels, colors = [], [], []
        for g in GROUPS:
            if g in pp[s]:
                mat, _ = seed_matrix(pp[s][g])
                data.append(mat.mean(0) * UNIT)
                labels.append(SHORT[g])
                colors.append(COLOR[g])
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        medianprops={"color": INK, "linewidth": 1.0},
                        flierprops={"marker": "o", "markersize": 2, "markeredgewidth": 0.4},
                        whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7})
        for patch, c, g in zip(bp["boxes"], colors, [g for g in GROUPS if g in pp[s]]):
            patch.set_facecolor(pastel(c))
            patch.set_edgecolor(c)
            patch.set_linewidth(1.0)
            if g in HATCH:
                patch.set_hatch(HATCH[g])
        for flier, c in zip(bp["fliers"], colors):
            flier.set_markeredgecolor(c)
        for i, (w1, w2, c1, c2) in enumerate(zip(bp["whiskers"][::2], bp["whiskers"][1::2],
                                                  bp["caps"][::2], bp["caps"][1::2])):
            for line in (w1, w2, c1, c2):
                line.set_color(colors[i])
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=6.2, rotation=55, ha="right",
                      rotation_mode="anchor")
        ax.set_title(SET_LABEL[s].replace(" (", "\n("), fontsize=7)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("$d_{CD}$ per pose [10$^{-3}$]")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "accuracy_by_set.pdf")
    fig.savefig(FIG / "accuracy_by_set.png", dpi=200)
    plt.close(fig)


def fig_regions(rows):
    reg = region_table(rows)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    y = np.arange(len(REGIONS))[::-1]
    offsets = np.linspace(-0.28, 0.28, len(GROUPS))
    for off, g in zip(offsets, GROUPS):
        if g not in reg:
            continue
        ax.scatter(reg[g] * UNIT, y + off, s=22, marker=MARKER[g], color=COLOR[g], label=LABEL[g],
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_yticks(y, REGIONS)
    ax.set_xlim(left=0)
    ax.set_xlabel("Chamfer distance $d_{CD}$ in the region [10$^{-3}$] (random held-out poses)")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    for yy in y[:-1]:
        ax.axhline(yy - 0.5, color=GRID, linewidth=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_by_region.pdf")
    fig.savefig(FIG / "accuracy_by_region.png", dpi=200)
    plt.close(fig)
    return reg


def fig_time(temporal):
    clips = [c for c in ("fight", "dance") if c in temporal["animations"]]
    if not clips:
        return
    fig, axes = plt.subplots(len(clips), 1, figsize=(5.6, 1.9 * len(clips) + 0.6), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, clip in zip(axes, clips):
        a = temporal["animations"][clip]
        t = np.arange(a["frames"]) * a["dt"]
        for g in GROUPS:
            name = g if g in a["series"] else next((k for k in a["series"] if k.startswith(g + "_s")), None)
            if name is None:
                continue
            series = np.asarray(a["series"][name])
            ax.plot(t, series, color=COLOR[g], linewidth=1.2 if g != "rigid" else 1.0, label=LABEL[g],
                    linestyle=DASH.get(g, "-"))
        ax.set_title(SET_LABEL[clip], fontsize=7, loc="left")
        ax.set_ylabel("Mean skin error\n[% of body height]")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, t[-1])
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("Time [s] (30 fps; direct fits: seed 100)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(FIG / "animation_error_over_time.pdf")
    fig.savefig(FIG / "animation_error_over_time.png", dpi=200)
    plt.close(fig)


def cost_table(temporal, info, timing, rows):
    table, _ = summary(rows, "chamfer")
    lines = ["\n### Cost, memory and temporal behaviour\n",
             "| Model | Training (wall time) | Stored floats | Multiply-adds / eval | Eval time (Python ref.) [ms] "
             "| Jitter Fight [10⁻⁶] | Jitter Dance [10⁻⁶] | d_CD bind pose [10⁻³] |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS + ["morph_locked_smooth"]:
        names = [k for k in temporal["models"] if group_of(k) == g]
        if not names:
            continue
        mod = [temporal["models"][k] for k in names]
        floats = np.mean([m["floats"] for m in mod])
        macs = np.mean([m["macs"] for m in mod])
        ms = np.mean([m.get("eval_ms", np.nan) for m in mod])
        jit = {c: np.mean([temporal["animations"][c]["stats"][k]["jitter_mean"] for k in names])
               for c in ("fight", "dance") if c in temporal["animations"]}
        if g == "rigid":
            train = "–"
        elif g.startswith("morph"):
            secs = timing["keys_runs_seconds"][1 if "locked" in g else 0]
            train = f"{secs:.0f} s (63 pose fits)"
        elif g.startswith("jf_keys"):
            secs = timing["keys_runs_seconds"][1 if "locked" in g else 0]
            train = f"{secs:.0f} s + {info[g]['total_seconds']:.1f} s"
        else:
            secs = [info[k]["seconds"] for k in names if k in info]
            steps = [info[k]["steps"] for k in names if k in info]
            train = f"{np.mean(secs):.0f} s ({np.mean(steps):.0f} steps)"
        bind = table.get(("bind", g), (np.nan,))[0]
        label = LABEL.get(g, LABEL.get(g.removesuffix("_smooth"), g) + ", weights smoothed (T = 0.12 s)")
        lines.append(f"| {label} | {train} | {floats:,.0f} | {macs:,.0f} | {ms:.2f} | "
                     f"{jit.get('fight', np.nan) * 1e6:.2f} | {jit.get('dance', np.nan) * 1e6:.2f} | "
                     f"{bind * UNIT if np.isfinite(bind) else float('nan'):.2f} |")
    return "\n".join(lines)


def main():
    global GROUPS
    rows = load_rows()
    present = {group_of(r["model"]) for r in rows}
    GROUPS = [g for g in ALL_GROUPS if g in present]
    temporal = json.loads((DIR / "temporal.json").read_text()) if (DIR / "temporal.json").exists() else None
    info = json.loads((DIR / "model_info.json").read_text()) if (DIR / "model_info.json").exists() else {}
    timing = json.loads((DIR / "fit_timing.json").read_text())
    parts = [f"# Pose-model evaluation ({RUN}, M = {M})",
             f"Body height = {HEIGHT:.3f} normalized units, so 1·10⁻³ = {100e-3 / HEIGHT:.3f} % of the height "
             f"(≈ {1.8e3 * 1e-3 / HEIGHT:.2f} mm for a 1.80 m character).", markdown_tables(rows), paired(rows)]
    reg = fig_regions(rows)
    parts.append("\n### d_CD per body region, random held-out poses [10⁻³]\n")
    parts.append("| Region | " + " | ".join(LABEL[g] for g in GROUPS if g in reg) + " |")
    parts.append("|---|" + "---:|" * len([g for g in GROUPS if g in reg]))
    for k, name in enumerate(REGIONS):
        parts.append(f"| {name} | " + " | ".join(f"{reg[g][k] * UNIT:.2f}" for g in GROUPS if g in reg) + " |")
    fig_sets(rows)
    if temporal:
        fig_time(temporal)
        parts.append(cost_table(temporal, info, timing, rows))
        parts.append("\nAnimation error (mean skin error, % height, every frame):\n")
        for c, a in temporal["animations"].items():
            parts.append(f"- {c}: " + ", ".join(f"{k} {v['error_mean_pct']:.4f} (max {v['error_max_pct']:.3f})"
                                               for k, v in a["stats"].items()
                                               if group_of(k) in GROUPS or k == "morph_locked_smooth"))
    buried = np.mean([float(r["buried"]) for r in rows if r["set"] == "random"])
    parts.append(f"\nBuried skin left out (random set): {100 * buried:.1f} % of the skin samples.")
    (DIR / "report.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
