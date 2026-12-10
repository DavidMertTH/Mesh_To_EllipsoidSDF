"""Protrusion of a posed DPC model over the frames of an animation (mm, 1.80 m character).

Per frame: the largest distance by which the union's outer surface leaves the skinned mesh
(99.9th percentile over the surface points), and for one chosen frame the primitives that
protrude most.  Used to pick the teaser frame and to find pose-model artifacts.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/pose_protrusion.py \
        <run> <model json name> <fbx> [frame to detail] [stride]
"""
from __future__ import annotations

import sys

sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from common import Setup, animation_poses  # noqa: E402

from approx_bench.core.primitives import tessellate, union_log_g  # noqa: E402
from primitive_set_io import load_primitive_set  # noqa: E402

run, model_name, fbx = sys.argv[1:4]
detail = int(sys.argv[4]) if len(sys.argv) > 4 else -1
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 3
s = Setup(run)
curves = load_primitive_set(s.rig, s.dir / model_name).curves
poses, _ = animation_poses(s.skeleton, fbx)
names = [b.name.split(":")[-1] for b in s.skeleton.bones]
bind_h = float(np.ptp(s.skinned(s.base_pose)[:, 1]))
mm = 1800.0 / bind_h


def protrusion(pose, models):
    v = s.skinned(pose)
    s.sdf.set_mesh(v.astype(np.float32), s.faces.astype(np.int32))
    out = {}
    for key, local in models.items():
        prims = s.world_primitives(local, pose)
        mesh, owner = tessellate(prims, 3)
        pts = np.asarray(mesh.vertices, float)
        outer = union_log_g(prims, pts, owner=owner) > -1e-4
        sd = s.sdf.query_points(pts.astype(np.float32)) * mm
        out[key] = (sd, owner, outer)
    return out


frames = list(range(0, len(poses), stride))
if detail >= 0 and detail not in frames:
    frames.append(detail)
rows = []
for k in sorted(frames):
    pose = poses[k]
    res = protrusion(pose, {"njf": curves.evaluate(pose), "rigid": s.base})
    line = [k]
    for key in ("njf", "rigid"):
        sd, owner, outer = res[key]
        line.append(np.percentile(np.maximum(sd[outer], 0), 99.9))
        line.append(sd[outer].max())
    rows.append(line)
    if k == detail:
        sd, owner, outer = res["njf"]
        per = []
        for i in range(owner.max() + 1):
            sel = (owner == i) & outer
            if sel.any():
                per.append((sd[sel].max(), i))
        per.sort(reverse=True)
        print(f"frame {k}: worst primitives (max mm outside the mesh, NJF)")
        for val, i in per[:12]:
            print(f"  {i:4d} {names[s.base.bone_assignments[i]]:16s} {val:6.1f}  radii mm "
                  + " ".join(f"{x * mm:5.1f}" for x in np.sort(s.base.local_radii[i])))
print("frame  njf p99.9  njf max  rigid p99.9  rigid max")
for k, a, b, c, d in rows:
    print(f"{k:5d}  {a:8.1f}  {b:7.1f}  {c:10.1f}  {d:9.1f}")
