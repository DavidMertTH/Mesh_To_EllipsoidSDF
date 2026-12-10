"""Bind-pose Chamfer error per body region (mm for a 1.80 m character) of base fits.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/region_check.py final sq300
"""
from __future__ import annotations

import sys

sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from common import REGIONS, Setup, pose_target  # noqa: E402

from approx_bench.core.meshquery import MeshQuery  # noqa: E402
from approx_bench.core.primitives import outer_surface, union_log_g  # noqa: E402
from approx_bench.core.sampling import sample_surface  # noqa: E402

M = 60000
rows = {}
for run in sys.argv[1:]:
    s = Setup(run)
    pose = s.base_pose
    tgt = pose_target(s, pose, M, np.random.default_rng(3))
    height = float(np.ptp(tgt.vertices[:, 1]))
    mm = 1800.0 / height
    prims = s.world_primitives(s.base, pose)
    surf = outer_surface(prims, subdiv=4)
    q = MeshQuery(surf, winding=False)
    d_m2c, _, _ = q.closest(tgt.mesh_points)
    pts, faces = sample_surface(surf, int(M * 1.3), np.random.default_rng(4))
    keep = union_log_g(prims, pts) > -2e-3
    pts = pts[keep][:M]
    d_c2m, f_m, _ = tgt.query.closest(pts)
    reg_c = s.face_region[f_m]
    row = {}
    for k, name in enumerate(REGIONS):
        a, b = d_m2c[tgt.mesh_regions == k], d_c2m[reg_c == k]
        row[name] = 0.5 * (a.mean() + b.mean()) * mm if len(a) and len(b) else float("nan")
        row[name + " H95"] = max(np.percentile(a, 95), np.percentile(b, 95)) * mm if len(a) and len(b) else float("nan")
    row["all"] = 0.5 * (d_m2c.mean() + d_c2m.mean()) * mm
    rows[run] = (len(prims.eps), row)

names = [n for n in REGIONS] + ["all"]
print(f"{'region':22s}" + "".join(f"{r + ' (' + str(n) + ')':>18s}" for r, (n, _) in rows.items()))
for name in names:
    print(f"{name:22s}" + "".join(f"{row[name]:18.2f}" for _, row in rows.values()))
for name in ("Hand", "Foot"):
    print(f"{name + ' H95':22s}" + "".join(f"{row[name + ' H95']:18.2f}" for _, row in rows.values()))
