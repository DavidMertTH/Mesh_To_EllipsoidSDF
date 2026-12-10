"""Adds the field-metric MAE (pose_eval/field_metric.py) to the gallery label files.

static: renders/static/labels_<N>.json, MAE in % of the diagonal, mean over seeds of
        out/static_field.csv (same grid as the rendered run; SuperFit: its single run).
anim:   renders/anim/labels_<N>.json, MAE in mm (height 1.80 m) in the preset pose of each row,
        same posed primitives as scripts/export_anim_scenes.py / export_superfit_scenes.py.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/gallery_field_labels.py static|anim [N]
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
REPO = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF")
sys.path.insert(0, str(REPO / "pose_eval"))


def static(n):
    import static_figures as sf
    path = PAPER / "renders" / "static" / f"labels_{n}.json"
    labels = json.loads(path.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(REPO / "out" / "static_field.csv", newline="", encoding="utf-8")))
    agg, meshes = sf.merged()
    for name in labels:
        if name.endswith("_superfit"):
            mesh = name[: -len("_superfit")]
            vals = [float(r["mae"]) for r in rows if r["set"] == mesh and r["model"] == "superfit"]
        else:
            mesh = max((m for m in meshes if name.startswith(m + "_")), key=len)
            method = name[len(mesh) + 1: -len(f"_{n}")]
            val, _ = agg[(mesh, n, method)]
            key = method + ("_g256" if val.get("grid") == 256 else "")
            vals = [float(r["mae"]) for r in rows if r["set"] == mesh and r["model"] == key and int(r["budget"]) == n]
        if vals:
            labels[name]["mae"] = float(np.mean(vals))
            print(name, f"{labels[name]['mae']:.3f}", len(vals))
    path.write_text(json.dumps(labels, indent=1), encoding="utf-8")


def anim(n, parsimony=1e-3):
    import bench_smplx as bs
    import bench_superfit as bsf
    from approx_bench.core.primitives import PrimitiveSet
    from common import OUT_ROOT, Setup
    from export_anim_scenes import best_grid
    from field_metric import MeshUnionField, PrimitiveField, field_metrics, field_target
    from primitive_set_io import load_primitive_set
    from skeleton import Pose
    path = PAPER / "renders" / "anim" / f"labels_{n}.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    with open(bs.OUT / "animated_M20000.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    numbers = PAPER / "scripts" / "bench_anim_field_numbers.txt"
    m = re.search(r"superfit\s+" + re.escape(str(parsimony)) + r".*\[(blended|dominant bone)\]",
                  numbers.read_text() if numbers.exists() else "")
    attach = m.group(1) if m else "dominant bone"
    for body, pose_label in meta["rows"]:
        d = Setup((bs.OUT / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
        preset = next(p for p in d.rig.poses if p.name == pose_label)
        detail = {i for i, b in enumerate(d.skeleton.bones) if re.search(bs.DETAIL_BONES, b.name)}
        pose = Pose(name=preset.name, bone_locals={i: x for i, x in preset.bone_locals.items() if i not in detail})
        target = field_target(d, pose, 8000, np.random.default_rng(3))
        skin = d.skeleton.compute_skin_matrices(pose)
        curves = load_primitive_set(d.rig, d.dir / "model_njf_direct_s100.json").curves
        fields = {"dpc": PrimitiveField(d.world_primitives(curves.evaluate(pose), pose))}
        for method in ("marching_primitives", "light_sq", "morphit", "primitive_anything"):
            key = best_grid(rows, body, n, method) if method in ("marching_primitives", "light_sq") else method
            run = bs.OUT / "static" / "runs" / f"{body}_{n}_{key}_s0.json"
            prims = PrimitiveSet.from_dict(json.loads(run.read_text(encoding="utf-8"))["result"]["primitives"])
            fields[method] = PrimitiveField(bs.pose_rigid(prims, bs.assign_bones(prims, d.rig), skin))
        sfp = bsf.OUT / f"{body}_p{parsimony:g}.npz"
        if f"{body}_superfit" in meta["labels"] and sfp.exists():
            with np.load(sfp) as z:
                meshes = bsf.split_primitives({k: z[k] for k in z.files})
            if attach == "blended":
                bb, bw = bs.attach_blended(bsf._Centers(meshes), d.rig)
                posed = bsf.pose_meshes_blended(meshes, bb, bw, skin)
            else:
                posed = bsf.pose_meshes(meshes, bsf.assign_mesh_bones(meshes, d.rig), skin)
            fields["superfit"] = MeshUnionField(posed, 0.5 * d.h)
        for method, psi in fields.items():
            name = f"{body}_{method}"
            if name in meta["labels"]:
                meta["labels"][name]["mae"] = field_metrics(target, psi)["mae"]
        print(body, pose_label, {k: round(v.get("mae", np.nan), 2) for k, v in meta["labels"].items()
                                 if k.startswith(body)}, flush=True)
    path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    {"static": static, "anim": anim}[sys.argv[1]](n)
