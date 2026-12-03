"""Collision representations on the SMPL-X bodies: memory against signed-distance error.

    .venv/Scripts/python.exe pose_eval/bench_collision.py decimate     # Blender, reduced meshes
    .venv/Scripts/python.exe pose_eval/bench_collision.py eval [poses]  # bind pose + body poses

Representations (all in the rig frame, errors in mm for a body of height 1.80 m):

* voxel SDF, n = 16 ... 256 voxels along the longest side, trilinear interpolation, float32.
  Bind pose: baked once.  Animated: a grid cannot follow the skeleton; it is baked again for
  every pose from the full skinned mesh, so its memory includes that mesh and its skin weights.
* reduced mesh SDF: the body decimated to 500 ... 5000 triangles (Blender, edge collapse),
  exact point-triangle distance with winding-number sign.  Animated: skinned by linear blend
  skinning with the weights of the nearest original vertex (memory includes them).
* DPC static: the bone-aware base fit, primitives moved rigidly with their bones.
* DPC dynamic: the same base with the neural joint functions (MLP); memory includes the network.
  Distance: the estimate d = (beta - 1) / |grad beta| of the paper, minimum over primitives.

Query points: area-uniform samples of the true (posed) skin, moved along the outward normal by
a uniform offset in [-20, +50] mm, the band in which a collision solver needs the distance.
Reference: exact signed distance to the full skinned mesh (winding number sign).
Memory: float32 positions/values, int32 triangle indices, 4 x (int16 bone + float32 weight)
skin weights per vertex, 11 float32 + 1 int16 bone index per primitive, float32 network weights.
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

from common import OUT_ROOT, Setup, load_rig

import numpy as np  # noqa: E402

from bench_smplx import BODIES, BUDGETS, body_poses  # noqa: E402

OUT = OUT_ROOT / "bench_smplx" / "collision"
VOXELS = [16, 32, 64, 128, 256]
FACES = [500, 1000, 2000, 5000]
BLENDER = "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
DECIMATE = "C:/Users/dmertens/DPC-Paper/scripts/blender_decimate.py"
SKIN_BYTES = 4 * (2 + 4)


def decimate():
    (OUT / "meshes").mkdir(parents=True, exist_ok=True)
    src = OUT_ROOT / "bench_smplx" / "meshes"
    for body in BODIES:
        for f in FACES:
            out = OUT / "meshes" / f"{body}_{f}.obj"
            if out.exists():
                continue
            r = subprocess.run([BLENDER, "--background", "--factory-startup", "--python", DECIMATE, "--",
                                "--in", str(src / f"{body}.obj"), "--out", str(out), "--faces", str(f)],
                               capture_output=True, text=True)
            print(body, f, [line for line in r.stdout.splitlines() if line.startswith("decimated")])


def read_obj(path):
    v, f = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def nearest(src, dst, chunk=4096):
    import torch
    s = torch.tensor(src, dtype=torch.float32)
    out = []
    for i in range(0, len(dst), chunk):
        d = torch.cdist(torch.tensor(dst[i:i + chunk], dtype=torch.float32), s)
        out.append(d.argmin(1).numpy())
    return np.concatenate(out)


def dpc_distance(prims, pts, chunk=2048):
    """min_i (beta_i - 1) / |grad beta_i|, beta = F^(eps1/2) (Section 3)."""
    import torch
    c = torch.tensor(prims.centers, dtype=torch.float64)
    R = torch.tensor(prims.rotation_matrices(), dtype=torch.float64)
    r = torch.tensor(prims.radii, dtype=torch.float64)
    e1 = torch.tensor(prims.eps[:, 0], dtype=torch.float64)
    e2 = torch.tensor(prims.eps[:, 1], dtype=torch.float64)
    out = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        p = torch.tensor(pts[i:i + chunk], dtype=torch.float64)
        local = torch.einsum("qnj,njk->qnk", p[:, None, :] - c[None], R).detach().requires_grad_(True)
        q = local.abs() / r + 1e-12
        F = (q[..., 0] ** (2 / e2) + q[..., 1] ** (2 / e2)) ** (e2 / e1) + q[..., 2] ** (2 / e1)
        beta = F ** (e1 / 2)
        (g,) = torch.autograd.grad(beta.sum(), local)
        d = (beta - 1.0) / g.norm(dim=-1).clamp_min(1e-12)
        out[i:i + chunk] = d.min(dim=1).values.detach().numpy()
    return out


class Grid:
    def __init__(self, vertices, n, margin=0.1):
        lo, hi = vertices.min(0), vertices.max(0)
        pad = margin * (hi - lo).max()
        self.lo = lo - pad
        self.dx = float((hi - lo).max() + 2 * pad) / (n - 1)
        self.shape = tuple(int(np.ceil((hi - lo + 2 * pad)[k] / self.dx)) + 1 for k in range(3))

    def points(self):
        axes = [self.lo[k] + self.dx * np.arange(self.shape[k]) for k in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def sample(self, values, pts):
        g = values.reshape(self.shape)
        u = (pts - self.lo) / self.dx
        i0 = np.clip(np.floor(u).astype(np.int64), 0, np.array(self.shape) - 2)
        t = np.clip(u - i0, 0.0, 1.0)
        out = np.zeros(len(pts))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1])
                         * (t[:, 2] if dz else 1 - t[:, 2]))
                    out += w * g[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        return out


def query_points(s, v_posed, mm, Q, rng):
    from approx_bench.core.mesh import TriMesh
    from approx_bench.core.sampling import sample_surface
    mesh = TriMesh(v_posed, s.faces)
    pts, faces = sample_surface(mesh, Q, rng)
    normals = mesh.face_normals()[faces] * s.face_sign[faces, None]
    t = rng.uniform(-20.0, 50.0, len(pts)) / mm
    return pts + normals * t[:, None]


def errors(pred, ref, mm):
    return {"mae": float(np.mean(np.abs(pred - ref)) * mm),
            "p95": float(np.percentile(np.abs(pred - ref), 95) * mm),
            "sign": float(np.mean(np.sign(pred) != np.sign(ref)))}


def mlp_coefficients(run_dir):
    text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    m = re.findall(r"([\d,]+) coefficients", text)
    return int(m[-1].replace(",", "")) if m else 0


def evaluate(n_poses=10, Q=40000):
    from sdf_compute import SdfComputer
    from primitive_set_io import load_primitive_set
    from skeleton import Pose
    from skinning import deform_mesh
    path = OUT / "collision.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for body in BODIES:
        s = Setup((OUT_ROOT / "bench_smplx" / "dpc" / f"{body}_N{BUDGETS[0]}").relative_to(OUT_ROOT).as_posix())
        mm = 1800.0 / s.height
        rig = s.rig
        V, F = len(s.vertices), len(s.faces)
        full_mesh_bytes = V * (12 + SKIN_BYTES) + F * 12
        poses = [Pose.t_pose()] + body_poses(s.skeleton, n_poses)
        reduced = []
        for f in FACES:
            v, fc = read_obj(OUT / "meshes" / f"{body}_{f}.obj")
            near = nearest(s.vertices, v)
            reduced.append((f, v, fc, near))
        dpc = []
        for n in BUDGETS:
            d = Setup((OUT_ROOT / "bench_smplx" / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
            curves = load_primitive_set(d.rig, d.dir / "model_njf_direct_s100.json").curves
            dpc.append((n, d, curves, mlp_coefficients(d.dir)))
        ref_sdf = SdfComputer(winding_sign=True)
        aux = SdfComputer(winding_sign=True)
        for k, pose in enumerate(poses):
            skin = s.skeleton.compute_skin_matrices(pose)
            vp = np.asarray(deform_mesh(s.vertices, np.asarray(rig.skin_joints), np.asarray(rig.skin_weights), skin),
                            np.float64)
            pts = query_points(s, vp, mm, Q, np.random.default_rng(500 + k))
            ref_sdf.set_mesh(vp.astype(np.float32), s.faces.astype(np.int32))
            ref = ref_sdf.query_points(pts.astype(np.float32)).astype(np.float64)
            base = {"body": body, "pose": k - 1}
            # voxel SDF: baked from this pose's full mesh (bind pose: once; animated: every frame)
            for n in VOXELS:
                grid = Grid(vp, n)
                t0 = time.perf_counter()
                gp = grid.points()
                values = np.concatenate([ref_sdf.query_points(gp[i:i + 2_000_000].astype(np.float32))
                                         for i in range(0, len(gp), 2_000_000)]).astype(np.float64)
                bake = time.perf_counter() - t0
                cells = int(np.prod(grid.shape))
                rows.append({**base, "rep": "voxel", "param": n, "bytes": cells * 4,
                             "bytes_animated": cells * 4 + full_mesh_bytes, "bake_s": bake,
                             **errors(grid.sample(values, pts), ref, mm)})
            for f, v, fc, near in reduced:
                vr = np.asarray(deform_mesh(v, np.asarray(rig.skin_joints)[near], np.asarray(rig.skin_weights)[near],
                                            skin), np.float64)
                aux.set_mesh(vr.astype(np.float32), fc.astype(np.int32))
                pred = aux.query_points(pts.astype(np.float32)).astype(np.float64)
                rows.append({**base, "rep": "mesh", "param": len(fc), "bytes": len(v) * 12 + len(fc) * 12,
                             "bytes_animated": len(v) * (12 + SKIN_BYTES) + len(fc) * 12, "bake_s": 0.0,
                             **errors(pred, ref, mm)})
            for n, d, curves, coeffs in dpc:
                count = d.base.num_ellipsoids
                static_bytes = count * (11 * 4 + 2)
                rigid = d.world_primitives(d.base, pose)
                rows.append({**base, "rep": "dpc_static", "param": n, "bytes": static_bytes,
                             "bytes_animated": static_bytes, "bake_s": 0.0,
                             **errors(dpc_distance(rigid, pts), ref, mm)})
                mlp = d.world_primitives(curves.evaluate(pose), pose)
                rows.append({**base, "rep": "dpc_dynamic", "param": n, "bytes": static_bytes,
                             "bytes_animated": static_bytes + coeffs * 4, "bake_s": 0.0,
                             **errors(dpc_distance(mlp, pts), ref, mm)})
            print(f"{body} pose {k}: done", flush=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "decimate":
        decimate()
    elif sys.argv[1] == "eval":
        evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
