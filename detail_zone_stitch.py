"""Seam refit after detail zones are merged into the main fit.

The main fit and every zone fit are trained against different targets (the
main fit sees the mesh with the zone cores carved out, a zone sees its crop),
so each ends a little before its artificial cut.  Even with a generous
overlap, the merged union shows small steps, waists and bulges where the two
meet (wrist, ball of the foot).

This stage refits only the primitives that touch a seam against the exact
signed distance of the full mesh; every other primitive is frozen but stays
part of the union.  It runs in two parts:

* ``prepare`` (GUI thread: needs the mesh-distance query) picks, per seam,
  the trainable primitives (bounding sphere hits the seam window), the frozen
  primitives around them, and samples with exact distances over the window
  and the full extent of every trainable primitive (so a long forearm
  primitive is fitted along its whole length, not only at the seam).
  Mirror-paired seams are solved once and reflected.
* ``solve`` (any thread: torch only) runs Adam on centers, radii and
  rotations.  Shape exponents and bend stay fixed.  Trust regions keep every
  centre within one voxel and every radius within a factor of 1.5; without
  them single primitives could turn into needles outside the sampled domain.

The distance of a superquadric is the radial approximation
``|l| (1 - F^(-e1/2))`` in the primitive frame after undoing the bend, with
``F`` the inside-outside function used by ``detail_zones.union_inside``; the
union is the hard minimum.

Study (T-pose, 3 seeds): seam error p95 3.7 → 1.6 mm, bulges above 1 mm
12 % → 2 %, foot IoU 0.88 → 0.91; about 1–2 s per seam on an idle GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

import detail_zones as dz

SUPPORTED_SHAPES = ("ellipsoid", "superquadric", "bent_superquadric")
RADIUS_TRUST = 1.5          # radii stay within [r0 / 1.5, 1.5 r0]
CENTER_TRUST_VOX = 1.0      # centres move at most one global voxel
WINDOW_VOX = 3.0            # seam window: mesh within this many voxels of a core face


@dataclass
class SeamProblem:
    """One seam: who may move, who is frozen context, and the training samples."""

    zone: int
    train: np.ndarray                      # indices into the merged population
    context: np.ndarray
    points: np.ndarray                     # (k, 3) world points
    targets: np.ndarray                    # exact signed distances of the full mesh
    window: tuple                          # (lo, hi) seam window
    mirrors: list = field(default_factory=list)   # [(indices, axis, plane)] reflected copies


def split_shape(shape, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(exponents (n, 2), bend (n, 2)) from an optional (n, k) shape array."""
    e = np.ones((n, 2), np.float32)
    b = np.zeros((n, 2), np.float32)
    if shape is not None:
        s = np.asarray(shape, np.float32).reshape(n, -1)
        if s.shape[1] >= 2:
            e = s[:, :2].copy()
        if s.shape[1] >= 4:
            b = s[:, 2:4].copy()
    return e, b


def _bound_radius(radii: np.ndarray, bend: np.ndarray) -> np.ndarray:
    r = np.max(np.abs(np.asarray(radii, np.float64)), axis=1)
    k = np.max(np.abs(np.asarray(bend, np.float64)), axis=1)
    return (r * (1.0 + 0.5 * k * r)).astype(np.float32)


def seam_window(vertices: np.ndarray, in_zone: np.ndarray, zone, dx: float,
                width_vox: float = WINDOW_VOX, frame: Optional[np.ndarray] = None) -> Optional[tuple]:
    """Box around the mesh vertices of the main fit next to this zone's core.

    ``frame`` (4x4, rigid) maps posed vertices into the frame where the core
    box is axis-aligned (morph poses); the window itself stays in world space.
    """
    v = np.asarray(vertices, np.float32)
    local = v
    if frame is not None:
        m = np.asarray(frame, np.float64)
        local = (v.astype(np.float64) @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
    s = dz.box_sdf(local, zone.core_lo, zone.core_hi)
    near = v[(~in_zone) & (np.abs(s) < float(width_vox) * dx)]
    if len(near) < 10:
        return None
    return (near.min(axis=0) - dx).astype(np.float32), (near.max(axis=0) + dx).astype(np.float32)


def core_frame(points: np.ndarray, frame: Optional[np.ndarray]) -> np.ndarray:
    """Points in the frame where the zone boxes are axis-aligned."""
    p = np.asarray(points, np.float32)
    if frame is None:
        return p
    m = np.asarray(frame, np.float64)
    return (p.astype(np.float64) @ m[:3, :3].T + m[:3, 3]).astype(np.float32)


def _faces_in_box(vertices, faces, lo, hi):
    centroid = np.asarray(vertices, np.float32)[faces].mean(axis=1)
    return faces[np.all((centroid >= lo) & (centroid <= hi), axis=1)]


def _oriented_samples(vertices, faces, count, query, seed):
    pts, nrm = dz.surface_samples(vertices, faces, count, seed=seed)
    if len(pts) == 0:
        return pts, nrm
    eps = np.float32(1e-4 * max(float(np.max(np.ptp(pts, axis=0))), 1e-6))
    outward = (np.asarray(query(np.ascontiguousarray(pts + eps * nrm)))
               - np.asarray(query(np.ascontiguousarray(pts - eps * nrm))))
    return pts, (nrm * np.where(outward >= 0.0, 1.0, -1.0)[:, None]).astype(np.float32)


def _mirror_indices(centers, radii, idx, axis, plane, tolerance):
    """Exact mirror counterpart of every primitive in ``idx`` (or None)."""
    c = np.asarray(centers, np.float32)
    mirrored = c[idx].copy()
    mirrored[:, axis] = 2.0 * np.float32(plane) - mirrored[:, axis]
    out = np.empty(len(idx), np.int64)
    own = set(np.asarray(idx).tolist())
    for k, (p, i) in enumerate(zip(mirrored, idx)):
        d = np.linalg.norm(c - p, axis=1)
        j = int(np.argmin(d))
        if (d[j] > tolerance or j in own
                or not np.allclose(np.sort(np.abs(radii[j])), np.sort(np.abs(radii[i])),
                                   atol=tolerance)):
            return None
        out[k] = j
    if len(np.unique(out)) != len(out):
        return None
    return out


def prepare(params, zones: Sequence, vertices: np.ndarray, faces: np.ndarray, dx: float,
            query: Callable[[np.ndarray], np.ndarray], *, width_vox: float = WINDOW_VOX,
            n_surface: int = 24000, n_volume: int = 12000, seed: int = 7,
            frames: Optional[dict] = None, mirror: bool = True) -> list:
    """One ``SeamProblem`` per seam (mirror partners folded into their source).

    For a morph pose, ``vertices`` is the posed mesh and ``frames`` maps zone
    index -> rigid posed-world -> zone-frame matrix; ``mirror=False`` there,
    because a pose is not mirror-symmetric.
    """
    c, r, q, shape = params
    c = np.asarray(c, np.float32)
    r = np.asarray(r, np.float32)
    n = len(c)
    _e, b = split_shape(shape, n)
    reach = _bound_radius(r, b)
    v = np.asarray(vertices, np.float32)
    f = np.asarray(faces, np.int64)
    in_zone = np.zeros(len(v), bool)
    for zone in zones:
        in_zone[np.asarray(zone.vertex_indices, np.int64)] = True
    dx = float(dx)
    rng = np.random.default_rng(seed)
    by_index = {z.index: z for z in zones}
    problems = {}
    for zone in zones:
        frame = None if frames is None else frames.get(zone.index)
        if frames is not None and frame is None:
            continue
        window = seam_window(v, in_zone, zone, dx, width_vox, frame=frame)
        if window is None:
            continue
        lo, hi = window
        gap = np.linalg.norm(np.maximum(0.0, np.maximum(lo - c, c - hi)), axis=1)
        # The seam lies between the main fit and the zone's stub in the
        # overlap; primitives centred inside the zone core (fingers, palm)
        # stay frozen context, so the refit cannot pull them.
        in_core = np.all((core_frame(c, frame) >= zone.core_lo) & (core_frame(c, frame) <= zone.core_hi), axis=1)
        train = np.flatnonzero((gap < reach) & ~in_core)
        if len(train) == 0:
            continue
        grow = RADIUS_TRUST * reach[train, None]
        dlo = np.minimum(lo, (c[train] - grow).min(axis=0)) - 2.0 * dx
        dhi = np.maximum(hi, (c[train] + grow).max(axis=0)) + 2.0 * dx
        dgap = np.linalg.norm(np.maximum(0.0, np.maximum(dlo - c, c - dhi)), axis=1)
        context_mask = dgap < reach
        context_mask[train] = False
        # half of the surface samples on the seam window, half over the domain
        parts = []
        for box_lo, box_hi, k in ((lo, hi, n_surface // 2), (dlo, dhi, n_surface - n_surface // 2)):
            sub = _faces_in_box(v, f, box_lo, box_hi)
            if len(sub):
                parts.append(_oriented_samples(v, sub, k, query, int(rng.integers(1 << 30))))
        if not parts:
            continue
        pts = np.concatenate([p for p, _ in parts])
        nrm = np.concatenate([m for _, m in parts])
        offset = rng.normal(0.0, 0.5 * dx, size=(len(pts), 1)).astype(np.float32)
        volume = (dlo + rng.random((int(n_volume), 3)) * (dhi - dlo)).astype(np.float32)
        points = np.ascontiguousarray(np.concatenate([pts, pts + offset * nrm, volume]), np.float32)
        targets = np.asarray(query(points), np.float32)
        problems[zone.index] = SeamProblem(
            zone=int(zone.index), train=train, context=np.flatnonzero(context_mask),
            points=points, targets=targets, window=window)
    # Mirror partners: solve the source seam once and reflect the result when
    # every trainable primitive has an exact mirror counterpart.
    tolerance = 1e-3 * dx
    for zone in zones if mirror else ():
        source = by_index.get(zone.mirror_of) if zone.mirror_of is not None else None
        if source is None or zone.index not in problems or source.index not in problems:
            continue
        src = problems[source.index]
        counterpart = _mirror_indices(c, r, src.train, zone.mirror_axis, zone.mirror_plane, tolerance)
        if counterpart is None or np.intersect1d(counterpart, src.train).size:
            continue
        src.mirrors.append((counterpart, int(zone.mirror_axis), float(zone.mirror_plane)))
        del problems[zone.index]
    return list(problems.values())


def _quat_mat(torch, q):
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def _distances(torch, p, c, log_r, q, e, b):
    """(P, N) approximate signed distances of superquadrics (ellipsoids: e = 1)."""
    R = _quat_mat(torch, q)
    r = log_r.exp()
    d = p[:, None, :] - c[None, :, :]
    dx_, dy_, dz_ = d[..., 0], d[..., 1], d[..., 2]
    z = dx_ * R[:, 0, 2] + dy_ * R[:, 1, 2] + dz_ * R[:, 2, 2]
    x = dx_ * R[:, 0, 0] + dy_ * R[:, 1, 0] + dz_ * R[:, 2, 0] - 0.5 * b[:, 0] * z * z
    y = dx_ * R[:, 0, 1] + dy_ * R[:, 1, 1] + dz_ * R[:, 2, 1] - 0.5 * b[:, 1] * z * z
    e1, e2 = e[:, 0], e[:, 1]
    lx = (2.0 / e2) * (x / r[:, 0]).abs().clamp_min(1e-9).log()
    ly = (2.0 / e2) * (y / r[:, 1]).abs().clamp_min(1e-9).log()
    lz = (2.0 / e1) * (z / r[:, 2]).abs().clamp_min(1e-9).log()
    lf = torch.logaddexp((e2 / e1) * torch.logaddexp(lx, ly), lz)
    norm = torch.sqrt(x * x + y * y + z * z + 1e-12)
    return norm * (1.0 - torch.exp(-(e1 / 2.0) * lf))


def _distances_batched(torch, p, c, log_r, q, e, b):
    """(G, P, N) distances for G independent seams at once (see ``_distances``)."""
    g, n = c.shape[0], c.shape[1]
    R = _quat_mat(torch, q.reshape(-1, 4)).reshape(g, 1, n, 3, 3)
    r = log_r.exp()[:, None]                         # (G, 1, N, 3)
    d = p[:, :, None, :] - c[:, None, :, :]          # (G, P, N, 3)
    dx_, dy_, dz_ = d[..., 0], d[..., 1], d[..., 2]
    bb = b[:, None]
    z = dx_ * R[..., 0, 2] + dy_ * R[..., 1, 2] + dz_ * R[..., 2, 2]
    x = dx_ * R[..., 0, 0] + dy_ * R[..., 1, 0] + dz_ * R[..., 2, 0] - 0.5 * bb[..., 0] * z * z
    y = dx_ * R[..., 0, 1] + dy_ * R[..., 1, 1] + dz_ * R[..., 2, 1] - 0.5 * bb[..., 1] * z * z
    e1, e2 = e[:, None, :, 0], e[:, None, :, 1]
    lx = (2.0 / e2) * (x / r[..., 0]).abs().clamp_min(1e-9).log()
    ly = (2.0 / e2) * (y / r[..., 1]).abs().clamp_min(1e-9).log()
    lz = (2.0 / e1) * (z / r[..., 2]).abs().clamp_min(1e-9).log()
    lf = torch.logaddexp((e2 / e1) * torch.logaddexp(lx, ly), lz)
    norm = torch.sqrt(x * x + y * y + z * z + 1e-12)
    return norm * (1.0 - torch.exp(-(e1 / 2.0) * lf))



def _probe_points(torch, c, log_r, q, e, b, dirs):
    """(N, D, 3) surface points at the probe directions (``bone_motion._probe_point``)."""
    r = log_r.exp()

    def spow(v, ex):
        return torch.sign(v) * (v.abs() > 1e-6) * v.abs().clamp_min(1e-6) ** ex

    e1, e2 = e[:, 0:1], e[:, 1:2]
    ce = spow(dirs[None, :, 0], e1)
    lx = r[:, 0:1] * ce * spow(dirs[None, :, 2], e2)
    ly = r[:, 1:2] * ce * spow(dirs[None, :, 3], e2)
    lz = r[:, 2:3] * spow(dirs[None, :, 1], e1)
    lx = lx + 0.5 * b[:, 0:1] * lz * lz
    ly = ly + 0.5 * b[:, 1:2] * lz * lz
    local = torch.stack([lx, ly, lz], dim=-1)
    return c[:, None, :] + torch.einsum("nij,ndj->ndi", _quat_mat(torch, q), local)


def _intrusion_setup(torch, intrusion, device):
    """Tensors of the zone-core boundary, or None when it is off.

    ``intrusion`` = dict(cores=[(frame, lo, hi, allowance(6))], outside=bool per
    primitive, weight): primitives marked ``outside`` (main fit, forearm stubs
    of a zone) may not reach deeper into a core than the allowance.
    """
    if not intrusion or float(intrusion.get("weight", 0.0) or 0.0) <= 0.0:
        return None
    cores = intrusion.get("cores") or []
    outside = np.asarray(intrusion.get("outside", []), bool).reshape(-1)
    if not cores or not outside.any():
        return None
    import bone_motion
    frames = np.asarray([np.asarray(c[0], np.float64).reshape(4, 4) for c in cores])
    f32 = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
    return dict(
        outside=outside, weight=float(intrusion["weight"]),
        rot=f32(frames[:, :3, :3]), trans=f32(frames[:, :3, 3]),
        lo=f32([c[1] for c in cores]).reshape(-1, 3), hi=f32([c[2] for c in cores]).reshape(-1, 3),
        allow=f32([c[3] for c in cores]).reshape(-1, 6),
        dirs=f32(bone_motion._direction_params(bone_motion.PROBE_DIRECTIONS)))


def _intrusion_excess(torch, setup, c, log_r, q, e, b):
    """(N,) sum over probes and cores of the squared depth beyond the allowance."""
    pts = _probe_points(torch, c, log_r, q, e, b, setup["dirs"])               # (N, D, 3)
    p = torch.einsum("zij,ndj->nzdi", setup["rot"], pts) + setup["trans"][None, :, None, :]
    depths = torch.cat([p - setup["lo"][None, :, None, :], setup["hi"][None, :, None, :] - p], dim=-1)
    depth, face = depths.min(dim=-1)                                          # (N, Z, D)
    allow = setup["allow"][None, :, None, :].expand(*depth.shape, 6)
    limit = torch.gather(allow, -1, face.unsqueeze(-1)).squeeze(-1)
    return (torch.relu(depth - limit) ** 2).sum(dim=(1, 2))


def _cap_elongation(torch, log_r, log_cap):
    """Shorten the longest axis to at most ``exp(log_cap)`` x the median one (in place).

    ``log_cap`` holds one limit per primitive (the configured ratio, or the
    primitive's own ratio if it already was longer); ``None`` disables it.
    """
    if log_cap is None:
        return
    values, order = torch.sort(log_r, dim=-1)
    limit = values[..., 1] + log_cap
    longest = torch.minimum(values[..., 2], limit)
    log_r.scatter_(-1, order[..., 2:3], longest.unsqueeze(-1))


def _elongation_caps(torch, log_r, max_ratio, device):
    """Per-primitive log ratio cap: max(configured limit, current ratio)."""
    if not max_ratio or float(max_ratio) <= 1.0:
        return None
    values = torch.sort(log_r.detach(), dim=-1).values
    current = values[..., 2] - values[..., 1]
    return torch.maximum(current, torch.full_like(current, float(np.log(float(max_ratio)))))


def _written(problem: SeamProblem) -> set:
    """Primitives a seam's solve changes: its trained ones and their mirror copies."""
    out = set(int(i) for i in problem.train)
    for indices, _axis, _plane in problem.mirrors:
        out.update(int(i) for i in indices)
    return out


def _seams_conflict(a: SeamProblem, b: SeamProblem) -> bool:
    """True when one seam changes a primitive the other trains or reads as context."""
    wa, wb = _written(a), _written(b)
    reads_a = wa | set(int(i) for i in a.context)
    reads_b = wb | set(int(i) for i in b.context)
    return bool(wa & reads_b or wb & reads_a)


def _can_batch(problems: Sequence[SeamProblem]) -> bool:
    """Seams are independent when no primitive is trained (or read as frozen
    context) by two of them; then one batched solve equals the sequence."""
    if len(problems) < 2:
        return False
    return not any(_seams_conflict(a, b) for i, a in enumerate(problems)
                   for b in problems[i + 1:])


def _seam_groups(problems: Sequence[SeamProblem]) -> list:
    """Split seams into batches that can each share one Adam loop.

    A seam goes one group after the last earlier seam it conflicts with, so
    every conflicting pair keeps its order: solving the groups one after
    another (each in one batched loop) gives the sequential result. Seams
    whose domains merely overlap (both feet, both hands) no longer force all
    seams of a pose into the slow one-by-one path.
    """
    levels: list[int] = []
    for i, problem in enumerate(problems):
        level = 0
        for j in range(i):
            if _seams_conflict(problems[j], problem):
                level = max(level, levels[j] + 1)
        levels.append(level)
    groups: list[list] = [[] for _ in range(max(levels, default=-1) + 1)]
    for problem, level in zip(problems, levels):
        groups[level].append(problem)
    return groups


def _solve_batched(torch, c, r, q, e, b, problems, dx, steps, device, stop, progress,
                   outside_weight, miss_weight, flags, elongation_max_ratio=0.0, boundary=None):
    """All seams in one Adam loop (padded to a common size, masked).

    Every seam keeps its own loss normalisation, so each primitive sees the
    same gradient as in the sequential solve; only the GPU launches are shared.
    """
    g = len(problems)
    n_max = max(len(p.train) for p in problems)
    p_max = max(len(p.points) for p in problems)
    f32 = np.float32
    C = np.zeros((g, n_max, 3), f32); LR = np.zeros((g, n_max, 3), f32)
    Q = np.zeros((g, n_max, 4), f32); Q[..., 3] = 1.0
    E = np.ones((g, n_max, 2), f32); B = np.zeros((g, n_max, 2), f32)
    prim_ok = np.zeros((g, n_max), bool)
    P = np.zeros((g, p_max, 3), f32); T = np.zeros((g, p_max), f32)
    point_ok = np.zeros((g, p_max), bool)
    D_ctx = np.full((g, p_max), 1e3, f32)
    for k, prob in enumerate(problems):
        t, m = prob.train, len(prob.points)
        C[k, :len(t)] = c[t]; LR[k, :len(t)] = np.log(np.maximum(r[t], 1e-9))
        Q[k, :len(t)] = q[t]; E[k, :len(t)] = e[t]; B[k, :len(t)] = b[t]
        prim_ok[k, :len(t)] = True
        P[k, :m] = prob.points; T[k, :m] = prob.targets; point_ok[k, :m] = True
        if len(prob.context):
            with torch.no_grad():
                kk = prob.context
                D_ctx[k, :m] = _distances(
                    torch, torch.tensor(prob.points, device=device),
                    torch.tensor(c[kk], device=device),
                    torch.tensor(np.log(np.maximum(r[kk], 1e-9)), device=device),
                    torch.tensor(q[kk], device=device), torch.tensor(e[kk], device=device),
                    torch.tensor(b[kk], device=device)).min(dim=1).values.cpu().numpy()
    tc = torch.tensor(C, device=device, requires_grad=True)
    tr = torch.tensor(LR, device=device, requires_grad=True)
    tq = torch.tensor(Q, device=device, requires_grad=True)
    te, tb = torch.tensor(E, device=device), torch.tensor(B, device=device)
    tP, tT = torch.tensor(P, device=device), torch.tensor(T, device=device)
    d_ctx = torch.tensor(D_ctx, device=device)
    pmask = torch.tensor(point_ok, device=device)
    nmask = torch.tensor(prim_ok, device=device)[:, None, :]
    count = pmask.sum(dim=1).clamp_min(1).to(tT.dtype)
    weight = torch.where(tT.abs() < 3.0 * dx, 1.0, 0.25) * pmask
    c0, r0 = tc.detach().clone(), tr.detach().clone()
    log_cap = _elongation_caps(torch, tr, elongation_max_ratio, device)
    optimize_centers, optimize_radii, optimize_rotations = flags
    groups = [dict(params=[p], lr=lr) for p, lr, on in (
        (tc, 0.05 * dx, optimize_centers), (tr, 0.01, optimize_radii), (tq, 0.01, optimize_rotations))
        if on]
    if not groups:
        return
    for p, on in ((tc, optimize_centers), (tr, optimize_radii), (tq, optimize_rotations)):
        p.requires_grad_(bool(on))
    optimizer = torch.optim.Adam(groups, capturable=str(device).startswith("cuda"))
    log_trust = float(np.log(RADIUS_TRUST))
    total = max(1, g * int(steps))
    rows = None
    if boundary is not None:
        # outside primitives of every seam, flattened; each seam keeps its own
        # normalisation like its fit terms (equal to the sequential solve)
        sel = np.zeros((g, n_max), bool)
        for k, prob in enumerate(problems):
            sel[k, :len(prob.train)] = boundary["outside"][np.asarray(prob.train, np.int64)]
        if sel.any():
            flat = np.flatnonzero(sel.reshape(-1))
            rows = torch.tensor(flat, device=device)
            seam_of = torch.tensor(flat // n_max, device=device)
            per_seam = torch.tensor(np.maximum(sel.sum(axis=1), 1) * len(boundary["dirs"]),
                                    dtype=tT.dtype, device=device)
    def step_fn():
        dist = _distances_batched(torch, tP, tc, tr, tq, te, tb)
        dist = torch.where(nmask, dist, torch.full_like(dist, 1e3))
        d = torch.minimum(dist.min(dim=2).values, d_ctx)
        res = d - tT
        fit = (weight * torch.nn.functional.huber_loss(
            res, torch.zeros_like(res), reduction="none", delta=0.25 * dx)).sum(dim=1) / count
        protrude = torch.relu(-d) * (tT > 0) * pmask
        miss = torch.relu(d) * (tT < 0) * pmask
        loss = (fit + outside_weight * (protrude ** 2).sum(dim=1) / count / dx
                + miss_weight * (miss ** 2).sum(dim=1) / count / dx).sum()
        if rows is not None:
            ex = _intrusion_excess(
                torch, boundary, tc.reshape(-1, 3)[rows], tr.reshape(-1, 3)[rows],
                tq.reshape(-1, 4)[rows], te.reshape(-1, 2)[rows], tb.reshape(-1, 2)[rows])
            by_seam = torch.zeros(g, dtype=ex.dtype, device=device).index_add(0, seam_of, ex)
            loss = loss + boundary["weight"] * (by_seam / per_seam).sum() / dx
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta = tc - c0
            length = delta.norm(dim=2, keepdim=True).clamp_min(1e-12)
            tc.copy_(c0 + delta * torch.clamp(CENTER_TRUST_VOX * dx / length, max=1.0))
            tr.copy_(torch.minimum(torch.maximum(tr, r0 - log_trust), r0 + log_trust))
            _cap_elongation(torch, tr, log_cap)

    def on_step(k):
        if progress is not None and (k + 1) % 25 == 0:
            progress(g * (k + 1), total)

    _run_steps(torch, step_fn, steps, device, stop, on_step)
    cc = tc.detach().cpu().numpy()
    rr = tr.detach().exp().cpu().numpy()
    qq = tq.detach()
    qq = (qq / qq.norm(dim=2, keepdim=True).clamp_min(1e-12)).cpu().numpy()
    for k, prob in enumerate(problems):
        t = prob.train
        c[t], r[t], q[t] = cc[k, :len(t)], rr[k, :len(t)], qq[k, :len(t)]
        for indices, axis, plane in prob.mirrors:
            mc, mr, mq, _ms = dz.mirror_params((c[t], r[t], q[t], None), axis, plane)
            c[indices], r[indices], q[indices] = mc, mr, mq


def solve(params, problems: Sequence[SeamProblem], dx: float, *, steps: int = 300,
          device: str = "cuda", should_stop: Optional[Callable[[], bool]] = None,
          progress: Optional[Callable[[int, int], None]] = None,
          outside_weight: float = 6.0, miss_weight: float = 2.0,
          elongation_max_ratio: float = 0.0,
          optimize_centers: bool = True, optimize_radii: bool = True,
          optimize_rotations: bool = True, intrusion: Optional[dict] = None):
    """Refit every seam's trainable primitives; returns new (centers, radii, rotations, shape).

    The ``optimize_*`` flags lock parameters like the morph-pose settings
    (``Refit position`` / ``scale`` / ``rotation``) do.  ``intrusion``
    (see :func:`_intrusion_setup`) keeps outside primitives (forearm) out of
    the zone cores (hand) like the main and zone fits.
    """
    import time as _time
    _t0 = _time.perf_counter()
    import torch
    if __import__("os").environ.get("DPC_ZONE_TIMING") == "1":
        torch.zeros(1, device=device if torch.cuda.is_available() else "cpu").sum().item()
        print(f"[DetailZones][t] seam solve: torch ready after {_time.perf_counter() - _t0:.1f} s", flush=True)
    c, r, q, shape = params
    c = np.array(c, np.float32, copy=True)
    r = np.array(np.abs(r), np.float32, copy=True)
    q = np.array(q, np.float32, copy=True)
    e, b = split_shape(shape, len(c))
    e = np.clip(e, 0.05, 4.0)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dx = float(dx)
    total = max(1, len(problems) * int(steps))
    done = 0
    stop = should_stop or (lambda: False)
    flags = (optimize_centers, optimize_radii, optimize_rotations)
    boundary = _intrusion_setup(torch, intrusion, device)
    for group in _seam_groups(problems):
        if stop():
            break
        if len(group) >= 2:
            # Independent seams share one optimisation loop: the GPU work per
            # step is tiny, so launch overhead, not arithmetic, sets the cost.
            # Each group reads the earlier groups' results as context.
            group_progress = (None if progress is None
                              else (lambda d, _t, _base=done: progress(_base + d, total)))
            _solve_batched(torch, c, r, q, e, b, group, dx, steps, device, stop,
                           group_progress, outside_weight, miss_weight, flags,
                           elongation_max_ratio=elongation_max_ratio, boundary=boundary)
        else:
            _solve_one(torch, c, r, q, e, b, group[0], dx, steps, device, stop,
                       (None if progress is None
                        else (lambda d, _base=done: progress(_base + d, total))),
                       outside_weight, miss_weight, flags, elongation_max_ratio,
                       boundary=boundary)
        done += len(group) * int(steps)
    out_shape = None if shape is None else np.asarray(shape, np.float32).copy()
    return c, r, q, out_shape


GRAPH_WARMUP = 3


def _run_steps(torch, step_fn, steps: int, device: str, stop, on_step) -> None:
    """Run ``step_fn`` (forward, backward, Adam step, projection) ``steps`` times.

    The seam problems are small, so an eager step is bound by the per-operation
    overhead of autograd, not by the GPU.  On CUDA the step is therefore
    recorded once as a CUDA graph, after a few eager warm-up steps on a side
    stream (PyTorch's whole-network capture recipe), and replayed for the
    remaining steps: the same operations on the same tensors, so the result
    matches the eager loop up to floating-point reordering.  Set
    ``DPC_SEAM_GRAPH=0`` for the eager loop.
    """
    import os
    steps = int(steps)
    use_graph = (str(device).startswith("cuda") and torch.cuda.is_available()
                 and os.environ.get("DPC_SEAM_GRAPH", "1") != "0"
                 and steps > GRAPH_WARMUP + 1)
    k = 0
    if not use_graph:
        while k < steps and not stop():
            step_fn()
            on_step(k)
            k += 1
        return
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        while k < GRAPH_WARMUP and not stop():
            step_fn()
            on_step(k)
            k += 1
    torch.cuda.current_stream().wait_stream(side)
    if k < GRAPH_WARMUP:
        return
    graph = torch.cuda.CUDAGraph()
    # thread-local capture: CUDA calls of other threads (GUI, Warp) stay allowed
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        step_fn()                     # records only; every step below is a replay
    while k < steps and not stop():
        graph.replay()
        on_step(k)
        k += 1
    torch.cuda.synchronize()


def _solve_one(torch, c, r, q, e, b, problem, dx, steps, device, stop, progress,
               outside_weight, miss_weight, flags, elongation_max_ratio=0.0, boundary=None):
    """One seam's Adam loop; writes its primitives (and mirror copies) in place."""
    optimize_centers, optimize_radii, optimize_rotations = flags
    t = problem.train
    tc = torch.tensor(c[t], device=device, requires_grad=True)
    tr = torch.tensor(np.log(np.maximum(r[t], 1e-9)), device=device, requires_grad=True)
    tq = torch.tensor(q[t], device=device, requires_grad=True)
    te = torch.tensor(e[t], device=device)
    tb = torch.tensor(b[t], device=device)
    P = torch.tensor(problem.points, device=device)
    T = torch.tensor(problem.targets, device=device)
    k = problem.context
    with torch.no_grad():
        if len(k):
            d_ctx = _distances(torch, P, torch.tensor(c[k], device=device),
                               torch.tensor(np.log(np.maximum(r[k], 1e-9)), device=device),
                               torch.tensor(q[k], device=device), torch.tensor(e[k], device=device),
                               torch.tensor(b[k], device=device)).min(dim=1).values
        else:
            d_ctx = torch.full_like(T, 1e3)
    c0, r0 = tc.detach().clone(), tr.detach().clone()
    log_cap = _elongation_caps(torch, tr, elongation_max_ratio, device)
    weight = torch.where(T.abs() < 3.0 * dx, 1.0, 0.25)
    groups = [dict(params=[p], lr=lr) for p, lr, on in (
        (tc, 0.05 * dx, optimize_centers), (tr, 0.01, optimize_radii), (tq, 0.01, optimize_rotations))
        if on]
    if not groups:
        return
    for p, on in ((tc, optimize_centers), (tr, optimize_radii), (tq, optimize_rotations)):
        p.requires_grad_(bool(on))
    optimizer = torch.optim.Adam(groups, capturable=str(device).startswith("cuda"))
    log_trust = float(np.log(RADIUS_TRUST))
    rows = None
    if boundary is not None:
        outside = boundary["outside"][np.asarray(t, np.int64)]
        if outside.any():
            rows = torch.tensor(np.flatnonzero(outside), device=device)
            norm = float(outside.sum() * len(boundary["dirs"]))

    def step_fn():
        d = torch.minimum(_distances(torch, P, tc, tr, tq, te, tb).min(dim=1).values, d_ctx)
        res = d - T
        fit = (weight * torch.nn.functional.huber_loss(
            res, torch.zeros_like(res), reduction="none", delta=0.25 * dx)).mean()
        protrude = torch.relu(-d) * (T > 0)       # union inside, mesh outside
        miss = torch.relu(d) * (T < 0)            # mesh inside, union outside
        loss = (fit + outside_weight * (protrude ** 2).mean() / dx
                + miss_weight * (miss ** 2).mean() / dx)
        if rows is not None:
            ex = _intrusion_excess(torch, boundary, tc[rows], tr[rows], tq[rows], te[rows], tb[rows])
            loss = loss + boundary["weight"] * ex.sum() / norm / dx
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta = tc - c0
            length = delta.norm(dim=1, keepdim=True).clamp_min(1e-12)
            tc.copy_(c0 + delta * torch.clamp(CENTER_TRUST_VOX * dx / length, max=1.0))
            tr.copy_(torch.minimum(torch.maximum(tr, r0 - log_trust), r0 + log_trust))
            _cap_elongation(torch, tr, log_cap)

    def on_step(k):
        if progress is not None and (k + 1) % 25 == 0:
            progress(k + 1)

    _run_steps(torch, step_fn, steps, device, stop, on_step)
    c[t] = tc.detach().cpu().numpy()
    r[t] = tr.detach().exp().cpu().numpy()
    quat = tq.detach()
    q[t] = (quat / quat.norm(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
    for indices, axis, plane in problem.mirrors:
        mc, mr, mq, _ms = dz.mirror_params((c[t], r[t], q[t], None), axis, plane)
        c[indices], r[indices], q[indices] = mc, mr, mq


def stitch_seams(params, zones, vertices, faces, dx, query, *, steps: int = 300,
                 device: str = "cuda", **kwargs):
    """``prepare`` + ``solve`` in one call (tests, scripts)."""
    problems = prepare(params, zones, vertices, faces, dx, query, **kwargs)
    return solve(params, problems, dx, steps=steps, device=device), problems
