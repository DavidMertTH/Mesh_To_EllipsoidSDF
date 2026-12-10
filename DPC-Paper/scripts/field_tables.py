"""LaTeX tables and numbers from the field metric (pose_eval/field_eval.py, field_metric.py).

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/field_tables.py

Metric: MAE and RMS of the signed-distance error in the surface band (mm for the characters,
% of the bounding-box diagonal for the static meshes) and the mean contact-normal error (deg).
Writes tex/tables/*.tex (tabular environments) and scripts/field_numbers.txt.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
REPO = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF")
OUT = REPO / "pose_eval" / "out"
TAB = PAPER / "tex" / "tables"
lines = []


def say(t):
    print(t)
    lines.append(t)


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tabular(spec, head, rows, mid=None):
    body = [rf"\begin{{tabular}}{{{spec}}}", r"    \toprule"] + [f"    {h}" for h in head] + [r"    \midrule"]
    for r in rows:
        body.append("    " + r if r != "MIDRULE" else r"    \midrule")
    return "\n".join(body + [r"    \bottomrule", r"\end{tabular}"]) + "\n"


def bold_min(vals, fmt):
    """Format a row, bold the smallest value (ties by the formatted text)."""
    txt = [fmt(v) if v is not None else "--" for v in vals]
    nums = [float(fmt(v).split("\\")[0]) for v in vals if v is not None]
    best = fmt(min(v for v in vals if v is not None)) if nums else None
    return [rf"\textbf{{{t}}}" if t == best else t for t in txt]


# ── Mixamo character: pose models × test sets ────────────────────────────────

def mixamo():
    f = OUT / "final" / "field_metrics.csv"
    if not f.exists():
        return
    rows = read(f)
    acc = defaultdict(list)                        # (set, model) -> [row]
    for r in rows:
        acc[(r["set"], r["model"])].append(r)

    def mean(set_, model, key="mae"):
        rs = acc.get((set_, model))
        return float(np.mean([float(r[key]) for r in rs])) if rs else None

    def seeds(set_, base, key="mae"):
        vals = [mean(set_, f"{base}_s{s}", key) for s in (100, 200, 300)]
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

    sets = [("bind", "Bind pose (1)"), ("random", "Random, held out (150)"), ("systematic", "Morph training poses (63)"),
            ("extrapolation", "Extrapolation (60)"), ("fight", "Fight Idle (76)"), ("dance", "Dancing (82)")]
    out = []
    for key, label in sets:
        vals = [mean(key, "rigid"), mean(key, "morph_locked"), mean(key, "jf_keys_locked")]
        jf, jfs = seeds(key, "jf_direct")
        nj, njs = seeds(key, "njf_direct")
        cells = bold_min(vals + [jf, nj], lambda v: f"{v:.2f}")
        cells[3] += rf"\,$\pm$\,{jfs:.2f}".replace("0.", ".") if jfs is not None else ""
        cells[4] += rf"\,$\pm$\,{njs:.2f}".replace("0.", ".") if njs is not None else ""
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
        say(f"mixamo {key:14s} rigid {vals[0]:.2f} morph {vals[1]:.2f} jfkeys {vals[2]:.2f} jf {jf:.2f}±{jfs:.2f} njf {nj:.2f}±{njs:.2f}")
    out.append("MIDRULE")
    for k, lab, fmt in (("rms", "RMS, random poses", "{:.1f}"), ("ne", r"Normal error, random [$^\circ$]", "{:.1f}"),
                        ("e95", "95th percentile, random", "{:.1f}")):
        vals = [mean("random", "rigid", k), mean("random", "morph_locked", k), mean("random", "jf_keys_locked", k),
                seeds("random", "jf_direct", k)[0], seeds("random", "njf_direct", k)[0]]
        out.append(f"{lab} & " + " & ".join(bold_min(vals, lambda v, fmt=fmt: fmt.format(v))) + r" \\")
        say(f"mixamo random {k}: " + " ".join(f"{v:.2f}" for v in vals))
    (TAB / "pose_field.tex").write_text(tabular("@{}lrrrrr@{}", [
        r"Test set (poses) & Rigid & Morph & JF keys & JF direct & Neural JF \\"], out), encoding="utf-8")

    # direct-fit ablation (polynomial JF, seed 100)
    ab = []
    for model, label in (("morph_locked", "Morph targets (63 key fits)"), ("abl_sys63", "Direct, the 63 morph poses"),
                         ("abl_rand63", "Direct, 63 random poses"), ("abl_nocentre", "Direct, 1000 poses, centers fixed"),
                         ("jf_direct_s100", "Direct, 1000 poses (default)")):
        vals = [mean(s, model) for s in ("random", "extrapolation", "fight", "dance", "systematic")]
        ab.append((label, vals))
        say(f"jf-ablation {model:16s} " + " ".join("--" if v is None else f"{v:.2f}" for v in vals))
    cols = list(zip(*[v for _, v in ab]))
    best = [min(c for c in col if c is not None) for col in cols]
    rows = []
    for label, vals in ab:
        cells = [("--" if v is None else (rf"\textbf{{{v:.2f}}}" if f"{v:.2f}" == f"{b:.2f}" else f"{v:.2f}"))
                 for v, b in zip(vals, best)]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    (TAB / "jf_ablation_field.tex").write_text(tabular("@{}lrrrrr@{}", [
        r"Training & Random & Extrap. & Fight & Dancing & Morph poses \\"], rows), encoding="utf-8")

    # regions, random poses
    names = ["Head and neck", "Torso", "Shoulder and upper arm", "Forearm and elbow", "Hand", "Thigh and hip",
             "Shin and knee", "Foot"]
    reg = []
    for r_i, name in enumerate(names):
        vals = []
        for models in (["rigid"], ["morph_locked"], [f"njf_direct_s{s}" for s in (100, 200, 300)]):
            tot = sum(float(r[f"r{r_i}_sum"]) for m in models for r in acc.get(("random", m), []))
            cnt = sum(float(r[f"r{r_i}_n"]) for m in models for r in acc.get(("random", m), []))
            vals.append(tot / cnt if cnt else None)
        reg.append(f"{name} & " + " & ".join(bold_min(vals, lambda v: f"{v:.2f}")) + r" \\")
        say(f"region {name:24s} " + " ".join(f"{v:.2f}" for v in vals))
    (TAB / "regions_field.tex").write_text(tabular("@{}lrrr@{}", [
        r"Region & Rigid & Morph targets & Neural JF direct \\"], reg), encoding="utf-8")


# ── base-fit ablation ────────────────────────────────────────────────────────

def ablation():
    f = OUT / "base_ablation_field.json"
    if not f.exists():
        return
    a = json.loads(f.read_text())
    groups = [("Full", ["final", "abl_full2", "abl_full3"]), ("Equal gap/prot.\\ weights", ["abl_sym", "abl_sym_r2", "abl_sym_r3"]),
              ("No normal term", ["abl_nonormal", "abl_nonormal_r2", "abl_nonormal_r3"]),
              ("No maintenance", ["abl_nomaint", "abl_nomaint_r2", "abl_nomaint_r3"]),
              ("No detail zones", ["abl_nozones", "abl_nozones_r2", "abl_nozones_r3"]),
              ("No bone-aware fitting", ["abl_nomotion", "abl_nomotion_r2", "abl_nomotion_r3"])]
    rows = []
    for label, runs in groups:
        runs = [r for r in runs if r in a]
        if not runs:
            continue

        def ms(phase, key, d=2):
            v = np.array([a[r][phase][key] for r in runs])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            sd_txt = f"{sd:.{d}f}"
            sd_txt = sd_txt[1:] if sd_txt.startswith("0.") else sd_txt
            return rf"${v.mean():.{d}f} \pm {sd_txt}$"
        n = int(np.mean([a[r]["primitives"] for r in runs]))
        rows.append(f"{label} & {ms('bind', 'mae')} & {ms('bind', 'ne', 1)} & {ms('bind', 'hand_mae')} & "
                    f"{ms('random', 'mae')} & {ms('random', 'rms', 1)} & {ms('random', 'ne', 1)} \\\\")
        say(f"ablation {label:28s} n {n}: bind mae {np.mean([a[r]['bind']['mae'] for r in runs]):.2f} "
            f"ne {np.mean([a[r]['bind']['ne'] for r in runs]):.1f} hands {np.mean([a[r]['bind']['hand_mae'] for r in runs]):.2f} | "
            f"random mae {np.mean([a[r]['random']['mae'] for r in runs]):.2f} rms {np.mean([a[r]['random']['rms'] for r in runs]):.2f} "
            f"ne {np.mean([a[r]['random']['ne'] for r in runs]):.1f}")
    (TAB / "ablation_field.tex").write_text(tabular("@{}lrrrrrr@{}", [
        r"& \multicolumn{3}{c}{Bind pose} & \multicolumn{3}{c}{Random poses} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Variant & MAE & NE & hands & MAE & RMS & NE \\"], rows), encoding="utf-8")


# ── static benchmark ─────────────────────────────────────────────────────────

LABEL = {"ellipsdf_sq": "DPC (ours)", "marching_primitives": "Marching-Primitives", "light_sq": "Light-SQ",
         "morphit": "MorphIt", "primitive_anything": "PrimitiveAnything", "superfit": "SuperFit"}


def static_agg():
    """(mesh, budget, method) -> mean over seeds; MP / Light-SQ: better grid by MAE."""
    rows = read(REPO / "out" / "static_field.csv")
    # IoU, volume outside the input and fit time of the same runs (ApproxBench results)
    extra = {}
    for folder, methods in (("approx_bench_ellipsdf_vs_mp", ("ellipsdf_sq", "marching_primitives",
                                                             "marching_primitives_g256")),
                            ("approx_static_benchmark", ("light_sq", "light_sq_g256", "morphit", "primitive_anything"))):
        for line in (REPO / "out" / folder / "results.jsonl").read_text().splitlines():
            j = json.loads(line)
            if j["method"] in methods and "iou" in j:
                extra[(j["mesh"], str(j["budget"]), j["method"], str(j["seed"]))] = j
    acc = defaultdict(list)
    for r in rows:
        j = extra.get((r["set"], r["budget"], r["model"], r["seed"]), {})
        r = {**r, "iou": j.get("iou", np.nan), "time": j.get("fit_time", np.nan), "outside": j.get("vol_outside", np.nan)}
        acc[(r["set"], int(r["budget"]), r["model"])].append(r)
    agg = {k: {x: float(np.mean([float(r[x]) for r in v]))
               for x in ("mae", "rms", "ne", "sign", "primitives", "iou", "time", "outside")}
           for k, v in acc.items()}
    for base in ("marching_primitives", "light_sq"):
        for (me, b) in {(k[0], k[1]) for k in agg}:
            c = [agg[k] for k in ((me, b, base), (me, b, base + "_g256")) if k in agg]
            if c:
                agg[(me, b, base)] = min(c, key=lambda v: v["mae"])
            agg.pop((me, b, base + "_g256"), None)
    return agg


def static():
    if not (REPO / "out" / "static_field.csv").exists():
        return
    agg = static_agg()
    meshes = sorted({k[0] for k in agg})
    rows = []
    for n in (16, 64, 128):
        block = []
        for m in ("ellipsdf_sq", "marching_primitives", "light_sq", "morphit", "primitive_anything"):
            keys = [(me, n, m) for me in meshes]
            if not all(k in agg for k in keys):
                continue
            v = {x: np.mean([agg[k][x] for k in keys]) for x in ("mae", "rms", "ne", "sign", "primitives", "iou", "time")}
            out = [100 * agg[k]["outside"] for k in keys]
            block.append((m, v))
            say(f"static N={n:3d} {m:22s} MAE {v['mae']:.3f} RMS {v['rms']:.3f} NE {v['ne']:.1f} sign {100 * v['sign']:.1f}% "
                f"n {v['primitives']:.1f} IoU {v['iou']:.3f} t {v['time']:.1f} outside {np.nanmin(out):.1f}-"
                f"{np.nanmax(out):.1f}% (median {np.nanmedian(out):.1f})")
        if not block:
            continue
        best = {x: min(v[x] for _, v in block) for x in ("mae", "rms", "ne")}
        best["iou"] = max(v["iou"] for _, v in block)
        for i, (m, v) in enumerate(block):
            cells = []
            for x, fmt in (("mae", "{:.2f}"), ("rms", "{:.2f}"), ("ne", "{:.1f}"), ("iou", "{:.2f}")):
                t = fmt.format(v[x])
                cells.append(rf"\textbf{{{t}}}" if t == fmt.format(best[x]) else t)
            rows.append(f"{n if i == 0 else ''} & {LABEL[m]} & " + " & ".join(cells) +
                        f" & {v['primitives']:.1f} & {v['time']:.1f} \\\\")
        rows.append("MIDRULE")
    rows = rows[:-1]
    # wins and ranks at each budget
    for n in (8, 16, 32, 64, 128):
        methods = [m for m in LABEL if m != "superfit" and all((me, n, m) in agg for me in meshes)]
        if len(methods) < 2:
            continue
        wins = defaultdict(int)
        ranks = defaultdict(list)
        for me in meshes:
            order = sorted(methods, key=lambda m: agg[(me, n, m)]["mae"])
            wins[order[0]] += 1
            for r, m in enumerate(order):
                ranks[m].append(r + 1)
        say(f"static wins N={n}: " + ", ".join(f"{LABEL[m]} {wins[m]} (rank {np.mean(ranks[m]):.2f})" for m in methods))
    (TAB / "static_field.tex").write_text(tabular("@{}rlrrrrrr@{}", [
        r"$N$ & Method & MAE & RMS & NE [$^\circ$] & IoU & $n$ & $t$ [s] \\"], rows), encoding="utf-8")
    # SuperFit at its own count against DPC interpolated at the same count
    sf = {k[0]: v for k, v in agg.items() if k[2] == "superfit"}
    if sf:
        def interp(me, n, key="mae"):
            pts = [(b, agg[(me, b, "ellipsdf_sq")][key]) for b in (8, 16, 32, 64, 128) if (me, b, "ellipsdf_sq") in agg]
            return float(np.exp(np.interp(np.log(n), np.log([p[0] for p in pts]), np.log([p[1] for p in pts]))))
        for me, v in sf.items():
            say(f"superfit {me:10s} n={v['primitives']:.0f}: SuperFit MAE {v['mae']:.3f} NE {v['ne']:.1f} | "
                f"DPC at same n: MAE {interp(me, v['primitives']):.3f} NE {interp(me, v['primitives'], 'ne'):.1f}")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    mixamo()
    ablation()
    static()
    (PAPER / "scripts" / "field_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
