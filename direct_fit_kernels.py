"""Fused Warp kernels of the direct joint-function fit (``direct_morph_fit``).

The torch version of the superquadric union writes every intermediate of
``sq_signed_distance`` for all points × candidates to memory (~60 kernels per
pass), which made the candidate scan, the candidate refresh and the
validation memory-bound.  These kernels evaluate the same distance in
registers:

* ``candidate_argmin``: the winning candidate of every point (training and
  validation).  Only the selection comes from here; the value and its
  gradient are computed by torch for the winner alone, so the loss is the
  torch formula exactly.
* ``distance_matrix``: every point against every primitive (candidate refresh,
  followed by ``torch.topk``).
* ``multi_mesh_sdf``: exact mesh SDF of points of several posed meshes in one
  launch.  The winding-number query is occupancy-bound (18k points cost
  nearly as much as 36k), so batching poses is much cheaper than one query
  per pose.  ``multi_mesh_closest`` also returns the closest mesh points (the
  skin anchors of the tip samples).
* ``ray_distances``: first hit along many rays (the inward rays of the
  rest-mesh feature thickness, ``direct_morph_fit.face_thickness``).

Primitives are packed per row as ``centre (3), unit xyzw quaternion (4),
radii (3), exponents (2)``.  All launches go to torch's current stream, so the
kernels are ordered with the surrounding torch work and can be captured in a
CUDA graph.
"""

from __future__ import annotations

import warp as wp

from superquadric_geometry import EPS_MAX, EPS_MIN

wp.set_module_options({"enable_backward": False})

PACKED = 12


@wp.func
def _logaddexp(a: float, b: float):
    m = wp.max(a, b)
    return m + wp.log(1.0 + wp.exp(-wp.abs(a - b)))


@wp.func
def _sq_distance(p: wp.vec3, c: wp.vec3, q: wp.quat, r_in: wp.vec3, e_in: wp.vec2, floor: float):
    """``direct_morph_fit.sq_signed_distance`` of world point *p* to one posed primitive."""
    local = wp.quat_rotate_inv(q, p - c)
    r = wp.vec3(wp.max(r_in[0], 1.0e-9), wp.max(r_in[1], 1.0e-9), wp.max(r_in[2], 1.0e-9))
    e1 = wp.clamp(e_in[0], EPS_MIN, EPS_MAX)
    e2 = wp.clamp(e_in[1], EPS_MIN, EPS_MAX)
    s0 = wp.max(wp.abs(local[0]), r[0] * floor)
    s1 = wp.max(wp.abs(local[1]), r[1] * floor)
    s2 = wp.max(wp.abs(local[2]), r[2] * floor)
    log_x = (2.0 / e2) * (wp.log(s0) - wp.log(r[0]))
    log_y = (2.0 / e2) * (wp.log(s1) - wp.log(r[1]))
    log_z = (2.0 / e1) * (wp.log(s2) - wp.log(r[2]))
    log_a = _logaddexp(log_x, log_y)
    log_xy = (e2 / e1) * log_a
    log_f = _logaddexp(log_xy, log_z)
    log_beta = 0.5 * e1 * log_f
    w_xy = wp.exp(log_xy - log_f)
    w_z = wp.exp(log_z - log_f)
    gx = w_xy * wp.exp(log_x - log_a) * local[0] / (s0 * s0)
    gy = w_xy * wp.exp(log_y - log_a) * local[1] / (s1 * s1)
    gz = w_z * local[2] / (s2 * s2)
    grad_sq = gx * gx + gy * gy + gz * gz
    r_min = wp.min(r[0], wp.min(r[1], r[2]))
    metric = 1.0e-8 / r_min
    d = float(0.0)
    if log_beta >= 0.0:
        out_lb = wp.min(log_beta, 80.0)
        d = (1.0 - wp.exp(-out_lb)) / wp.sqrt(grad_sq + metric * metric)
    else:
        in_beta = wp.exp(wp.max(log_beta, -80.0))
        gate = wp.max((1.0e-4 - in_beta) / 1.0e-4, 0.0) / r_min
        d = (in_beta - 1.0) / wp.sqrt(in_beta * in_beta * grad_sq + gate * gate + metric * metric)
    return d


@wp.func
def _packed_distance(x: wp.vec3, prims: wp.array3d(dtype=float), b: int, i: int, floor: float):
    c = wp.vec3(prims[b, i, 0], prims[b, i, 1], prims[b, i, 2])
    q = wp.quat(prims[b, i, 3], prims[b, i, 4], prims[b, i, 5], prims[b, i, 6])
    r = wp.vec3(prims[b, i, 7], prims[b, i, 8], prims[b, i, 9])
    e = wp.vec2(prims[b, i, 10], prims[b, i, 11])
    return _sq_distance(x, c, q, r, e, floor)


@wp.kernel
def _candidate_argmin_kernel(points: wp.array3d(dtype=float), prims: wp.array3d(dtype=float),
                             candidates: wp.array3d(dtype=wp.int16), floor: float,
                             winner: wp.array2d(dtype=wp.int32)):
    b, p = wp.tid()
    x = wp.vec3(points[b, p, 0], points[b, p, 1], points[b, p, 2])
    best = float(1.0e30)
    arg = int(candidates[b, p, 0])
    for k in range(candidates.shape[2]):
        i = int(candidates[b, p, k])
        d = _packed_distance(x, prims, b, i, floor)
        if d < best:
            best = d
            arg = i
    winner[b, p] = arg


@wp.kernel
def _distance_matrix_kernel(points: wp.array3d(dtype=float), prims: wp.array3d(dtype=float), floor: float,
                            out: wp.array3d(dtype=float)):
    b, p, i = wp.tid()
    x = wp.vec3(points[b, p, 0], points[b, p, 1], points[b, p, 2])
    out[b, p, i] = _packed_distance(x, prims, b, i, floor)


@wp.kernel
def _multi_mesh_sdf_kernel(meshes: wp.array(dtype=wp.uint64), points: wp.array(dtype=wp.vec3),
                           per_mesh: int, mesh_count: int, use_winding: int, out: wp.array(dtype=float)):
    tid = wp.tid()
    mesh = meshes[(tid // per_mesh) % mesh_count]
    p = points[tid]
    if use_winding == 1:
        q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6, 2.0, 0.5)
    else:
        q = wp.mesh_query_point(mesh, p, 1.0e6)
    if q.result == 0:
        out[tid] = 1.0e6
        return
    closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = wp.length(p - closest)
    s = -1.0 if q.sign < 0.0 else 1.0
    out[tid] = d * s


@wp.kernel
def _multi_mesh_closest_kernel(meshes: wp.array(dtype=wp.uint64), points: wp.array(dtype=wp.vec3),
                               per_mesh: int, mesh_count: int, use_winding: int, out: wp.array(dtype=float),
                               closest_out: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    mesh = meshes[(tid // per_mesh) % mesh_count]
    p = points[tid]
    if use_winding == 1:
        q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6, 2.0, 0.5)
    else:
        q = wp.mesh_query_point(mesh, p, 1.0e6)
    if q.result == 0:
        out[tid] = 1.0e6
        closest_out[tid] = p
        return
    closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = wp.length(p - closest)
    s = -1.0 if q.sign < 0.0 else 1.0
    out[tid] = d * s
    closest_out[tid] = closest


@wp.kernel
def _ray_kernel(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                max_t: float, out: wp.array(dtype=float)):
    tid = wp.tid()
    q = wp.mesh_query_ray(mesh, origins[tid], directions[tid], max_t)
    if q.result:
        out[tid] = q.t
    else:
        out[tid] = -1.0


_STREAMS: dict = {}


def available(device) -> bool:
    """True when the kernels can run for torch *device*."""
    return str(device).startswith("cuda") and wp.is_cuda_available()


def _stream(torch):
    """The Warp wrapper of torch's current stream (cached per stream handle)."""
    current = torch.cuda.current_stream()
    key = (current.device_index, current.cuda_stream)
    stream = _STREAMS.get(key)
    if stream is None:
        stream = _STREAMS[key] = wp.stream_from_torch(current)
    return stream


def candidate_argmin(torch, points, packed, candidates, floor: float = 1e-4):
    """Winning primitive ``(B, P)`` int32 of ``points (B, P, 3)`` among ``candidates (B, P, K)`` int16.

    ``packed`` ``(B, N, 12)`` holds the posed primitives (see the module notes).
    """
    B, P = int(points.shape[0]), int(points.shape[1])
    winner = torch.empty((B, P), dtype=torch.int32, device=points.device)
    if B * P:
        wp.launch(_candidate_argmin_kernel, dim=(B, P),
                  inputs=[wp.from_torch(points.contiguous()), wp.from_torch(packed.detach().contiguous()),
                          wp.from_torch(candidates.contiguous()), float(floor)],
                  outputs=[wp.from_torch(winner)], stream=_stream(torch))
    return winner


def distance_matrix(torch, points, packed, floor: float = 1e-4):
    """Signed distance ``(B, P, N)`` of every point to every packed primitive."""
    B, P, N = int(points.shape[0]), int(points.shape[1]), int(packed.shape[1])
    out = torch.empty((B, P, N), dtype=torch.float32, device=points.device)
    if B * P * N:
        wp.launch(_distance_matrix_kernel, dim=(B, P, N),
                  inputs=[wp.from_torch(points.contiguous()), wp.from_torch(packed.detach().contiguous()),
                          float(floor)],
                  outputs=[wp.from_torch(out)], stream=_stream(torch))
    return out


def multi_mesh_sdf(torch, mesh_ids, points, per_mesh: int, use_winding: bool):
    """Mesh SDF of ``points (M, 3)``: consecutive blocks of *per_mesh* points belong to
    ``mesh_ids[0]``, ``mesh_ids[1]``, … and wrap around after the last mesh."""
    out = torch.empty(int(points.shape[0]), dtype=torch.float32, device=points.device)
    if len(out):
        # A torch tensor (not a Warp array): torch frees it stream-ordered, after the launch ran.
        ids = torch.tensor([int(i) - (1 << 64) if int(i) >= 1 << 63 else int(i) for i in mesh_ids],
                           dtype=torch.int64).to(points.device)
        wp.launch(_multi_mesh_sdf_kernel, dim=len(out),
                  inputs=[wp.from_torch(ids, dtype=wp.uint64), wp.from_torch(points.contiguous(), dtype=wp.vec3),
                          int(per_mesh), len(mesh_ids), int(bool(use_winding))],
                  outputs=[wp.from_torch(out)], stream=_stream(torch))
    return out


def multi_mesh_closest(torch, mesh_ids, points, per_mesh: int, use_winding: bool):
    """``multi_mesh_sdf`` plus the closest mesh point of every point ``(M, 3)``."""
    out = torch.empty(int(points.shape[0]), dtype=torch.float32, device=points.device)
    closest = torch.empty((int(points.shape[0]), 3), dtype=torch.float32, device=points.device)
    if len(out):
        ids = torch.tensor([int(i) - (1 << 64) if int(i) >= 1 << 63 else int(i) for i in mesh_ids],
                           dtype=torch.int64).to(points.device)
        wp.launch(_multi_mesh_closest_kernel, dim=len(out),
                  inputs=[wp.from_torch(ids, dtype=wp.uint64), wp.from_torch(points.contiguous(), dtype=wp.vec3),
                          int(per_mesh), len(mesh_ids), int(bool(use_winding))],
                  outputs=[wp.from_torch(out), wp.from_torch(closest, dtype=wp.vec3)], stream=_stream(torch))
    return out, closest


def ray_distances(vertices, faces, origins, directions, max_t: float, device="cuda"):
    """Distance to the first hit of *vertices*/*faces* along each ray (NumPy in and out).

    *directions* are unit vectors; rays without a hit within *max_t* give NaN.
    Runs on the CPU when CUDA is not available.
    """
    import numpy as np
    dev = str(device) if available(device) else "cpu"
    v = np.ascontiguousarray(vertices, np.float32)
    f = np.ascontiguousarray(faces, np.int32).reshape(-1)
    o = np.ascontiguousarray(origins, np.float32).reshape(-1, 3)
    d = np.ascontiguousarray(directions, np.float32).reshape(-1, 3)
    if not len(o):
        return np.zeros(0, np.float32)
    mesh = wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=dev), indices=wp.array(f, dtype=wp.int32, device=dev))
    out = wp.empty(len(o), dtype=float, device=dev)
    wp.launch(_ray_kernel, dim=len(o), device=dev,
              inputs=[mesh.id, wp.array(o, dtype=wp.vec3, device=dev), wp.array(d, dtype=wp.vec3, device=dev),
                      float(max_t)],
              outputs=[out])
    hits = out.numpy()
    return np.where(hits >= 0, hits, np.nan).astype(np.float32)
