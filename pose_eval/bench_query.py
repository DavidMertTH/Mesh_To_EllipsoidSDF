"""GPU cost per frame of signed-distance queries for an animated body (Warp micro-benchmark).

    .venv/Scripts/python.exe pose_eval/bench_query.py [body] [queries]

Per frame, Q query points (the band of bench_collision.py: -20 ... +50 mm around the skin) ask:

* DPC, N primitives: the estimate d = (1 - 1/beta) / |grad log beta| of Section 3 in its
  overflow-safe log form, minimum over all primitives (no broad phase); the primitive update of
  a frame (rigid motion, 11 floats each) is uploaded once per frame.
* skinned reduced mesh: linear blend skinning of the vertices on the GPU, BVH refit
  (wp.Mesh.refit), closest point with winding-number sign (robust to the self-intersections of
  skinning) and, for reference, with the normal sign.
* voxel grid: trilinear lookup in a 128^3 float32 grid (it is not re-baked here; baking per
  frame is reported by bench_collision.py).

Times: median over 50 frames after 10 warm-up frames, CUDA-synchronized wall clock, one RTX 5080.
"""
from __future__ import annotations

import json
import sys
import time

from common import OUT_ROOT, Setup

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import bench_collision as bc  # noqa: E402
import bench_smplx as bs  # noqa: E402


@wp.func
def lse2(a: float, b: float):
    m = wp.max(a, b)
    return m + wp.log(wp.exp(a - m) + wp.exp(b - m))


@wp.kernel
def dpc_query(points: wp.array(dtype=wp.vec3), centers: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
              radii: wp.array(dtype=wp.vec3), eps: wp.array(dtype=wp.vec2), n: int, out: wp.array(dtype=float)):
    t = wp.tid()
    p = points[t]
    best = float(1.0e9)
    for i in range(n):
        x = wp.transpose(rot[i]) * (p - centers[i])
        r = radii[i]
        e1 = eps[i][0]
        e2 = eps[i][1]
        ax = wp.max(wp.abs(x[0]), 1.0e-9)
        ay = wp.max(wp.abs(x[1]), 1.0e-9)
        az = wp.max(wp.abs(x[2]), 1.0e-9)
        a = 2.0 / e2 * wp.log(ax / r[0])
        b = 2.0 / e2 * wp.log(ay / r[1])
        s01 = lse2(a, b)
        c = e2 / e1 * s01
        z = 2.0 / e1 * wp.log(az / r[2])
        lf = lse2(c, z)
        lb = 0.5 * e1 * lf
        wc = wp.exp(c - lf)
        gx = wc * wp.exp(a - s01) / ax
        gy = wc * wp.exp(b - s01) / ay
        gz = wp.exp(z - lf) / az
        d = (1.0 - wp.exp(-lb)) / wp.sqrt(gx * gx + gy * gy + gz * gz)
        best = wp.min(best, d)
    out[t] = best


@wp.kernel
def skin_vertices(rest: wp.array(dtype=wp.vec3), joints: wp.array2d(dtype=int), weights: wp.array2d(dtype=float),
                  mats: wp.array(dtype=wp.mat44), out: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    v = wp.vec4(rest[t][0], rest[t][1], rest[t][2], 1.0)
    acc = wp.vec3(0.0, 0.0, 0.0)
    for k in range(4):
        m = mats[joints[t, k]] * v
        acc += weights[t, k] * wp.vec3(m[0], m[1], m[2])
    out[t] = acc


@wp.kernel
def mesh_query_winding(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    t = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, points[t], 1.0e6)
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        out[t] = q.sign * wp.length(points[t] - cp)


@wp.kernel
def mesh_query_normal(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    t = wp.tid()
    q = wp.mesh_query_point_sign_normal(mesh, points[t], 1.0e6)
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        out[t] = q.sign * wp.length(points[t] - cp)


@wp.kernel
def grid_query(grid: wp.array3d(dtype=float), lo: wp.vec3, inv_dx: float, points: wp.array(dtype=wp.vec3),
               out: wp.array(dtype=float)):
    t = wp.tid()
    u = (points[t] - lo) * inv_dx
    i = wp.clamp(int(wp.floor(u[0])), 0, grid.shape[0] - 2)
    j = wp.clamp(int(wp.floor(u[1])), 0, grid.shape[1] - 2)
    k = wp.clamp(int(wp.floor(u[2])), 0, grid.shape[2] - 2)
    fx = wp.clamp(u[0] - float(i), 0.0, 1.0)
    fy = wp.clamp(u[1] - float(j), 0.0, 1.0)
    fz = wp.clamp(u[2] - float(k), 0.0, 1.0)
    c00 = grid[i, j, k] * (1.0 - fx) + grid[i + 1, j, k] * fx
    c10 = grid[i, j + 1, k] * (1.0 - fx) + grid[i + 1, j + 1, k] * fx
    c01 = grid[i, j, k + 1] * (1.0 - fx) + grid[i + 1, j, k + 1] * fx
    c11 = grid[i, j + 1, k + 1] * (1.0 - fx) + grid[i + 1, j + 1, k + 1] * fx
    out[t] = (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz


def timed(fn, frames=50, warmup=10):
    for f in range(warmup):
        fn(f)
    wp.synchronize()
    times = []
    for f in range(frames):
        t0 = time.perf_counter()
        fn(f)
        wp.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000.0


def main():
    body = sys.argv[1] if len(sys.argv) > 1 else "m_avg"
    Q = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    wp.init()
    s = Setup((bs.OUT / "dpc" / f"{body}_N16").relative_to(OUT_ROOT).as_posix())
    mm = 1800.0 / s.height
    poses = bs.body_poses(s.skeleton, 10)
    skins = [np.asarray(s.skeleton.compute_skin_matrices(p), np.float32) for p in poses]
    pts = bc.query_points(s, s.skinned(poses[0]), mm, Q, np.random.default_rng(1)).astype(np.float32)
    points = wp.array(pts, dtype=wp.vec3)
    out = wp.zeros(Q, dtype=float)
    res = {"body": body, "queries": Q}

    for n in bs.BUDGETS:
        d = Setup((bs.OUT / "dpc" / f"{body}_N{n}").relative_to(OUT_ROOT).as_posix())
        frames = [d.world_primitives(d.base, p) for p in poses]
        bufs = []
        for pr in frames:
            bufs.append((wp.array(pr.centers.astype(np.float32), dtype=wp.vec3),
                         wp.array(pr.rotation_matrices().astype(np.float32), dtype=wp.mat33),
                         wp.array(pr.radii.astype(np.float32), dtype=wp.vec3),
                         wp.array(pr.eps.astype(np.float32), dtype=wp.vec2)))
        host = [(pr.centers.astype(np.float32), pr.rotation_matrices().astype(np.float32)) for pr in frames]
        c_dev, r_dev, rad, ep = bufs[0]

        def frame(f, n_prim=len(frames[0].centers), host=host, c_dev=c_dev, r_dev=r_dev, rad=rad, ep=ep):
            c, R = host[f % len(host)]
            c_dev.assign(c)                       # per-frame upload of the moved primitives
            r_dev.assign(R)
            wp.launch(dpc_query, dim=Q, inputs=[points, c_dev, r_dev, rad, ep, n_prim, out])
        res[f"dpc_N{n}_ms"] = timed(frame)
        # correctness: same estimate as the reference implementation of bench_collision.py
        frame(0)
        wp.synchronize()
        ref = bc.dpc_distance(frames[0], pts[:4000].astype(np.float64))
        res[f"dpc_N{n}_max_abs_diff_mm"] = float(np.max(np.abs(out.numpy()[:4000] - ref)) * mm)

    joints_all = np.asarray(s.rig.skin_joints, np.int32)
    weights_all = np.asarray(s.rig.skin_weights, np.float32)
    mats = [wp.array(m, dtype=wp.mat44) for m in skins]
    meshes = [(f, *bc.read_obj(bc.OUT / "meshes" / f"{body}_{f}.obj")) for f in bc.FACES]
    meshes.append(("full", s.vertices, s.faces))
    for label, v, f in meshes:
        near = bc.nearest(s.vertices, v) if label != "full" else np.arange(len(v))
        rest = wp.array(v.astype(np.float32), dtype=wp.vec3)
        cur = wp.array(v.astype(np.float32), dtype=wp.vec3)
        jj = wp.array(joints_all[near], dtype=int)
        ww = wp.array(weights_all[near], dtype=float)
        mesh = wp.Mesh(points=cur, indices=wp.array(np.asarray(f, np.int32).ravel(), dtype=int))
        for kernel, name in ((mesh_query_winding, "winding"), (mesh_query_normal, "normal")):
            def frame(fr, kernel=kernel, mesh=mesh, rest=rest, cur=cur, jj=jj, ww=ww):
                wp.launch(skin_vertices, dim=len(v), inputs=[rest, jj, ww, mats[fr % len(mats)], cur])
                mesh.refit()
                wp.launch(kernel, dim=Q, inputs=[mesh.id, points, out])
            res[f"mesh_{label}_{name}_ms"] = timed(frame)

    grid = bc.Grid(s.vertices, 128)
    values = np.zeros(int(np.prod(grid.shape)), np.float32)
    g = wp.array(values.reshape(grid.shape), dtype=float)

    def frame(fr):
        wp.launch(grid_query, dim=Q, inputs=[g, wp.vec3(*grid.lo.astype(np.float32)), 1.0 / grid.dx, points, out])
    res["grid128_ms"] = timed(frame)
    print(json.dumps(res, indent=1))
    (bs.OUT / f"query_cost_{body}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
