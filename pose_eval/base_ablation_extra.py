"""Bind-pose normal consistency and hand-region error of the base-fit ablations.

Normal consistency: mean |n_c . n_m| between the normal of the union's outer surface
at a sample and the normal of the closest mesh triangle (both directions averaged).
Hand error: Chamfer distance restricted to the hand region (dominant skin bone).

    .venv/Scripts/python.exe pose_eval/base_ablation_extra.py run1 run2 ...
"""
from __future__ import annotations

import json
import sys

from common import OUT_ROOT, Setup, pose_target, write_json

import numpy as np  # noqa: E402

from approx_bench.core.mesh import TriMesh  # noqa: E402
from approx_bench.core.meshquery import MeshQuery  # noqa: E402
from approx_bench.core.primitives import outer_surface, union_log_g  # noqa: E402
from approx_bench.core.sampling import sample_surface  # noqa: E402

M = 60000
path = OUT_ROOT / "base_ablation_extra.json"
result = json.loads(path.read_text()) if path.exists() else {}
for run in sys.argv[1:]:
    s = Setup(run)
    pose = s.base_pose
    tgt = pose_target(s, pose, M, np.random.default_rng(3))
    mesh = TriMesh(tgt.vertices, s.faces)
    mesh_n = mesh.face_normals()
    prims = s.world_primitives(s.base, pose)
    surf = outer_surface(prims, subdiv=4)
    surf_n = surf.face_normals()
    q = MeshQuery(surf, winding=False)
    d_m2c, f_c, _ = q.closest(tgt.mesh_points)
    _, f_m_pts, _ = tgt.query.closest(tgt.mesh_points)
    nc1 = np.abs(np.sum(mesh_n[f_m_pts] * surf_n[f_c], axis=1))
    pts, faces = sample_surface(surf, int(M * 1.3), np.random.default_rng(4))
    keep = union_log_g(prims, pts) > -2e-3
    pts, faces = pts[keep][:M], faces[keep][:M]
    d_c2m, f_m, _ = tgt.query.closest(pts)
    nc2 = np.abs(np.sum(surf_n[faces] * mesh_n[f_m], axis=1))
    hand_m = tgt.mesh_regions == 4
    hand_c = s.face_region[f_m] == 4
    row = {"nc": float(0.5 * (nc1.mean() + nc2.mean())),
           "angle_err_deg_median": float(np.degrees(np.arccos(np.clip(np.concatenate([nc1, nc2]), 0, 1))).mean()),
           "hand_cd": float(0.5 * (d_m2c[hand_m].mean() + d_c2m[hand_c].mean())),
           "body_cd": float(0.5 * (d_m2c.mean() + d_c2m.mean()))}
    result[run] = row
    print(run, json.dumps(row), flush=True)
    write_json(path, result)
