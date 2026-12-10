"""Export animated SMPL-X scenes of all methods for the Blender renderer (figure anim_gallery).

Every body in one of SMPL-X's preset poses (smplx_body: walk, sit, arms forward; fingers, jaw and
eyes in the bind pose as in the evaluation); the skinned body
and every method's composition at budget N, fitted in the bind pose and animated as in
pose_eval/bench_smplx.py (DPC: neural joint functions; others: rigid per dominant bone).
Marching-Primitives and Light-SQ use the grid with the lower bind-pose error, as in Table 2.
Colors are computed once on the bind-pose primitives, so a primitive keeps its color.
Writes renders/anim/<body>_<method>.npz (z up) and labels.json (Chamfer mm in this pose).

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/export_anim_scenes.py [N]
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "scripts"))
sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

import bench_smplx as bs  # noqa: E402
from common import OUT_ROOT, Setup, composition_metrics, pose_target  # noqa: E402
from export_static_scenes import colors_for, z_up  # noqa: E402

from approx_bench.core.primitives import PrimitiveSet, tessellate  # noqa: E402
from primitive_set_io import load_primitive_set  # noqa: E402
from skeleton import Pose  # noqa: E402

ROWS = [("f_slim", "Walk"), ("m_heavy", "Sit"), ("f_round", "Arms forward"), ("m_avg", "Sit")]
OUT = PAPER / "renders" / "anim"


def best_grid(rows, body, n, method):
    """The grid (100 or 256) with the lower mean bind-pose Chamfer distance."""
    cands = {}
    for m in (method, method + "_g256"):
        vals = [float(r["chamfer"]) for r in rows if r["body"] == body and r["method"] == m
                and int(r["budget"]) == n and int(r["pose"]) == -1]
        if vals:
            cands[m] = np.mean(vals)
    return min(cands, key=cands.get)


def save(name, prims, colors, mm, labels, value):
    tm, owner = tessellate(prims, 5)
    np.savez_compressed(OUT / f"{name}.npz", vertices=z_up(tm.vertices, "y").astype(np.float32),
                        faces=np.asarray(tm.faces, np.int32), owner=np.asarray(owner, np.int32),
                        colors=np.array(colors))
    labels[name] = {"chamfer": value, "count": len(prims)}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    OUT.mkdir(parents=True, exist_ok=True)
    with open(bs.OUT / "animated_M20000.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    labels = {}
    for body, pose_label in ROWS:
        d = Setup((bs.OUT / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
        mm = 1800.0 / d.height
        preset = next(p for p in d.rig.poses if p.name == pose_label)
        # fingers, jaw and eyes in the bind pose, as in the evaluation (bench_smplx.body_poses)
        detail = {i for i, b in enumerate(d.skeleton.bones) if re.search(bs.DETAIL_BONES, b.name)}
        pose = Pose(name=preset.name, bone_locals={i: m for i, m in preset.bone_locals.items() if i not in detail})
        target = pose_target(d, pose, 20000, np.random.default_rng(3))
        skin = d.skeleton.compute_skin_matrices(pose)
        v = d.skinned(pose)
        np.savez_compressed(OUT / f"{body}_input.npz", vertices=z_up(v, "y").astype(np.float32),
                            faces=np.asarray(d.faces, np.int32))
        curves = load_primitive_set(d.rig, d.dir / "model_njf_direct_s100.json").curves
        bind = d.world_primitives(d.base, d.base_pose)
        posed = d.world_primitives(curves.evaluate(pose), pose)
        value = composition_metrics(d, target, posed, 20000, np.random.default_rng(7))["chamfer"] * mm
        save(f"{body}_dpc", posed, colors_for(bind), mm, labels, value)
        for method in ("marching_primitives", "light_sq", "morphit", "primitive_anything"):
            m = best_grid(rows, body, n, method) if method in ("marching_primitives", "light_sq") else method
            run = bs.OUT / "static" / "runs" / f"{body}_{n}_{m}_s0.json"
            prims = PrimitiveSet.from_dict(json.loads(run.read_text(encoding="utf-8"))["result"]["primitives"])
            bones = bs.assign_bones(prims, d.rig)
            p = bs.pose_rigid(prims, bones, skin)
            value = composition_metrics(d, target, p, 20000, np.random.default_rng(7))["chamfer"] * mm
            save(f"{body}_{method}", p, colors_for(prims), mm, labels, value)
        print(body, pose_label, {k: round(v["chamfer"], 2) for k, v in labels.items() if k.startswith(body)},
              flush=True)
    (OUT / f"labels_{n}.json").write_text(json.dumps({"rows": ROWS, "budget": n, "labels": labels}, indent=1),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
