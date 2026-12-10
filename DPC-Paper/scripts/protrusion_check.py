"""Per-primitive protrusion of a base fit in the bind pose (mm for a 1.80 m character).

For every primitive, the points of its surface that lie on the union's outer surface are
tested against the skinned mesh; reported is the 99th-percentile distance outside the mesh.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/protrusion_check.py sq300 [bone regex]
"""
from __future__ import annotations

import re
import sys

sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from common import Setup  # noqa: E402

from approx_bench.core.primitives import tessellate, union_log_g  # noqa: E402

run = sys.argv[1]
pattern = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
s = Setup(run)
pose = s.base_pose
v = s.skinned(pose)
s.sdf.set_mesh(v.astype(np.float32), s.faces.astype(np.int32))
mm = 1800.0 / float(np.ptp(v[:, 1]))
prims = s.world_primitives(s.base, pose)
mesh, owner = tessellate(prims, 4)
pts = np.asarray(mesh.vertices, float)
outer = union_log_g(prims, pts, owner=owner) > -1e-4
sd = s.sdf.query_points(pts.astype(np.float32)) * mm
bones = s.base.bone_assignments
names = [b.name.split(":")[-1] for b in s.skeleton.bones]
rows = []
for k in range(len(prims)):
    sel = (owner == k) & outer
    if not sel.any():
        continue
    out = np.maximum(sd[sel], 0)
    rows.append((np.percentile(out, 99), out.mean(), sel.sum() / (owner == k).sum(), k, names[bones[k]],
                 np.sort(prims.radii[k]) * mm, prims.eps[k]))
rows.sort(key=lambda r: -r[0])
print("prim  bone               p99 out  mean out  visible   radii (mm)            eps")
for p99, mean, vis, k, name, rad, eps in rows:
    if pattern and not pattern.search(name):
        continue
    print(f"{k:4d}  {name:18s} {p99:7.2f}  {mean:8.2f}  {vis:6.0%}   {rad[0]:5.1f} {rad[1]:6.1f} {rad[2]:6.1f}   "
          f"{eps[0]:.2f} {eps[1]:.2f}")
    if not pattern and p99 < 2.0:
        break
