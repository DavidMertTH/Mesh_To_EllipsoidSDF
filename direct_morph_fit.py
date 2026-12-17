"""Direct fit of the joint-driven primitive functions.

Today the joint functions (``morph_function.JointFunctionModel``) are a second
stage: every training pose is first fitted on its own as a morph key, then a
ridge regression maps joint rotations to the keys' parameter deltas.  The keys
are independent non-convex fits, so the regression learns from noisy and
sometimes role-swapped targets, and only in parameter space.

This module fits the same model directly to the geometry.  Each primitive's
deltas are the same quaternion polynomial of its context joints

    delta_i(pose) = bias_i + W_i · features(context joints of i)

and ``W`` (by default with ``bias`` = 0, so the bind pose stays the base fit)
minimise the SDF error of the posed primitive union against the skinned mesh
in many random multi-axis poses at once (Adam over minibatches of poses).  No
morph keys are fitted.  The result is a ``JointFunctionModel`` with the
stored-coefficient layout, so primitive sets and Unity read it unchanged.

Neural form (``hidden`` > 0): the same features first pass one tanh layer per
primitive, ``delta_i = W_i · (tanh(A_i · features + b_i) − tanh(b_i))``, so
joints can interact and responses can saturate.  The linear form plateaus at
its capacity after ~1000 steps; the neural one measured about 7 % lower.
Saved sets then use the curve model ``joint_quaternion_mlp``.

Auto-stop ends the fit once the validation loss stops improving (see
``DirectFunctionFit.train``); ``steps`` is then the maximum.

In the app it is step 2 of the rig workflow when "Morph method" is "Joint
functions · direct fit" (``DirectFunctionWorker``); the morph-key fit stays
available as the other method.

Targets per pose: area-uniform surface points of the skinned mesh plus points
offset along the normal, each with the exact mesh SDF.  The union is the hard
minimum over each point's nearest primitives (refreshed during training).

Buried skin: in strongly bent knees, hips and elbows linear blend skinning
pushes the skin of the inner fold into the neighbouring body part.  Its
samples say "surface here" inside the body volume, which contradicts the
outer skin next to it, and the fit compromises (squashed, pointy primitives).
``build_pose_data(skip_buried=True)`` marks every sample derived from such a
point (``PoseData.keep`` = 0); the loss and the live errors use visible skin
only.  It also signs the targets by winding number: the default sign of a
closed mesh calls ~0.5 % of the offset samples "outside" although they lie
where two body parts overlap (folds, arms pressed into the chest).  Together
this lowered the error on visible skin of the T-Pose rig by 26 % (knee 32 %,
hip 21 %, chest 53 %; 2026-11-26, neural 32, 3500 steps).

Pointy ends (2026-12-14): the samples lie in a band of a few ``scale`` around
the skin.  When a joint moves, the far end of a long primitive (the shoulder
end of an upper-arm SQ) can poke 5-12 cm out, where almost no sample lies;
with free exponents the fit then raises ε to its maximum, so the end becomes
a thin point the samples miss, instead of pulling it back (its extent along
the axis does not depend on ε).  ``exponent_trust`` bounds the exponent deltas
per pose and ``DirectFunctionFit.mine_tips`` adds the axis ends outside the
skin as one-sided samples.  App pipeline on the T-Pose rig (split 40, 2 seeds):
worst protrusion per pose 44 -> 25 mm, poses with an end > 40 mm out 94 -> 7 %,
error -3 %, fit 35 -> 77 s.  The first version kept the mined points fixed in
the world; a primitive could escape them by shrinking and moving away from
the skin, out of the sample band, and every round mined its new ends again:
on SMPL-X, foot and upper-arm SQs flew 7-30 cm outside the body in most poses.
The probes now move with their primitive and pay their height above the
skin's tangent plane, so moving away costs more, and one sits on the axis end
itself.  Joint functions refitted on four saved bases (app settings, no split;
worst protrusion per pose, mean): SMPL-X NOA neutral 113 -> 19 mm with 1.4 -> 0
stray SQs per pose and error -5 %; female mean and female NOA 0 stray SQs
(saved fits 2.9 and 2.0), 17 and 19 mm; T-Pose 18 mm (no tips 31 mm), error
unchanged.  Mining costs ~1-2 s per round (every 500 steps).

Speed (``fast``, CUDA only; 2026-11-27, T-Pose rig, 207 SQ, 800 poses, neural
32): a whole fit took ~110-135 s, now ~12 s with the same test error
(0.0577-0.0581 vs 0.0582/0.0592 % of height on 60 fresh poses).  The torch
union evaluated all K candidates on the autograd tape, through a batched
3×3 einsum that ran as cuBLAS GEMV (10 of 29 ms per step) and an indexed
gather whose backward was another 5 ms; then ~800 kernel launches per step
bound it.  Now a fused Warp scan picks each point's winner and only the
winner is on the tape (``winner_union_distance``), the step is replayed as
a CUDA graph (29 → 1.4 ms), the candidate refresh is a fused distance
matrix (6 → 0.3 ms per pose) and sampling queries 16 posed meshes per
launch with the outward face sides taken once from the rest pose (35 →
7 ms per pose).  Kernels: ``direct_fit_kernels``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PySide6 import QtCore

import direct_fit_kernels as kernels
from animation_preview import random_multi_axis_poses
from bone_ellipsoid_mapper import BoneLocalEllipsoids
from detail_zones import surface_samples
from morph_function import FEATURES_PER_JOINT, OUTPUTS, context_joints, joint_features
from native_morph import _multiply_quats, _pose_rotations, _rotation_logs, _unit_quaternions
from pose_correctives import PoseCorrectiveLibrary
from rig_world_transform import RigWorldTransform
from sdf_compute import SdfComputer
from skeleton import Pose
from skinning import deform_mesh
from superquadric_geometry import EPS_MAX, EPS_MIN

LOG_EPS_LO, LOG_EPS_HI = float(np.log(EPS_MIN)), float(np.log(EPS_MAX))
VALIDATION_POSES = 30
# A skin point is buried when the mesh SDF this far outside its own face (in
# sample-scale units, ~0.3 voxel at grid 256) is negative: it lies inside another body part.
BURIED_OFFSET = 0.3
# Fast path: posed meshes per winding-number launch, distance-matrix entries per
# refresh launch (128 MB), eager steps before the training step is captured.
SAMPLE_GROUP = 16
REFRESH_ELEMENTS = 1 << 25
GRAPH_WARMUP = 3
# Motion penalty: surface motion of an exponent change per unit of log exponent,
# relative to the primitive size (e 1 -> 0.5 moves the 45° point by ~0.19 r).
MOTION_EXPONENT_FACTOR = 0.3
# Tip samples probe the six axis ends of every superquadric at these shares of
# its radius.  Their position does not depend on the exponents, so a pointier
# end cannot dodge them.  Probes toward the corners (which move with the
# exponents) measured no better on the T-Pose rig (2026-12-14).  Since the probes
# move with their primitive, one sits on the axis end itself (a fixed point there
# lay on the surface and could not act): worst protrusion per pose -15 to -20 % on
# four bodies against (.9, .7, .5), error unchanged.
TIP_FRACTIONS = (1.0, .75, .5)


class DirectFitCanceled(RuntimeError):
    """Raised inside the fit when a stop was requested."""


def default_scale(vertices, margin: float = 0.1, grid: int = 256) -> float:
    """Sample offset unit: about one voxel of a ``grid``³ SDF with ``margin`` around the mesh."""
    extent = float(np.max(np.ptp(np.asarray(vertices, np.float64), axis=0)))
    return max(extent, 1e-9) * (1 + 2 * margin) / grid


def training_pose_set(skeleton, count: int = 300, *, coverage: float = 0.9, seed: int = 100,
                      base_pose: Pose | None = None) -> list:
    """The base pose plus random multi-axis poses inside the joint limits.

    Two thirds move every joint, one third about half of them, so poses where
    neighbouring joints rest are covered too.  Left and right sides move
    independently.
    """
    count = max(1, int(count))
    full = random_multi_axis_poses(skeleton, count * 2 // 3, move_probability=1.0,
                                   coverage=coverage, seed=seed)
    partial = random_multi_axis_poses(skeleton, count - len(full), move_probability=.5,
                                      coverage=coverage, seed=seed + 1)
    return [base_pose if base_pose is not None else Pose.t_pose()] + full + partial


# ── torch geometry (xyzw quaternions, same conventions as native_morph) ──────

def quat_mul(torch, a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + bw * ax + ay * bz - az * by,
                        aw * by + bw * ay + az * bx - ax * bz,
                        aw * bz + bw * az + ax * by - ay * bx,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


def rot_exp(torch, v):
    """Rotation vector -> unit quaternion (``native_morph._rotation_exp``)."""
    a = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-12)
    return torch.cat([v * (torch.sin(.5 * a) / a), torch.cos(.5 * a)], -1)


def quat_matrix(torch, q):
    """Rotation matrices of xyzw quaternions (``morph_error._rotation_matrices``)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def sq_signed_distance(torch, p, r, e, floor: float = 1e-4):
    """``morph_error.pair_signed_distance`` in torch, with finite gradients in both branches."""
    r = r.clamp_min(1e-9)
    e = e.clamp(EPS_MIN, EPS_MAX)
    e1, e2 = e[..., 0], e[..., 1]
    safe = torch.maximum(p.abs(), r * floor)
    log_n = safe.log() - r.log()
    log_x = (2 / e2) * log_n[..., 0]
    log_y = (2 / e2) * log_n[..., 1]
    log_z = (2 / e1) * log_n[..., 2]
    log_a = torch.logaddexp(log_x, log_y)
    log_xy = (e2 / e1) * log_a
    log_f = torch.logaddexp(log_xy, log_z)
    log_beta = .5 * e1 * log_f
    w_xy, w_z = torch.exp(log_xy - log_f), torch.exp(log_z - log_f)
    gx = w_xy * torch.exp(log_x - log_a) * p[..., 0] / safe[..., 0] ** 2
    gy = w_xy * torch.exp(log_y - log_a) * p[..., 1] / safe[..., 1] ** 2
    gz = w_z * p[..., 2] / safe[..., 2] ** 2
    grad_sq = gx * gx + gy * gy + gz * gz
    r_min = r.min(-1).values
    metric = 1e-8 / r_min
    out_lb = log_beta.clamp(0, 80)
    in_beta = torch.exp(log_beta.clamp(-80, 0))
    d_out = (1 - torch.exp(-out_lb)) / torch.sqrt(grad_sq + metric ** 2)
    gate = ((1e-4 - in_beta) / 1e-4).clamp_min(0) / r_min
    d_in = (in_beta - 1) / torch.sqrt(in_beta ** 2 * grad_sq + gate ** 2 + metric ** 2)
    return torch.where(log_beta >= 0, d_out, d_in)


def union_distance(torch, points, centers, rotations, radii, exponents, candidates=None,
                   floor: float = 1e-4, chunk: int = 0):
    """Union SDF at *points* ``(B, P, 3)`` of posed primitives ``(B, N, ...)``.

    ``candidates`` ``(B, P, K)`` restricts each point to K primitives; None
    evaluates all of them.  Returns ``(B, P)`` and the winning primitive index.
    """
    R = quat_matrix(torch, rotations)                                        # (B, N, 3, 3)
    if candidates is None:
        out, arg = [], []
        n = points.shape[1]
        step = chunk or n
        for s in range(0, n, step):
            p = points[:, s:s + step]
            local = torch.einsum("bpni,bnij->bpnj", p[:, :, None] - centers[:, None], R)
            d = sq_signed_distance(torch, local, radii[:, None], exponents[:, None], floor)
            v, a = d.min(-1)
            out.append(v)
            arg.append(a)
        return torch.cat(out, 1), torch.cat(arg, 1)
    b = torch.arange(points.shape[0], device=points.device)[:, None, None]
    local = torch.einsum("bpki,bpkij->bpkj", points[:, :, None] - centers[b, candidates], R[b, candidates])
    d = sq_signed_distance(torch, local, radii[b, candidates], exponents[b, candidates], floor)
    v, a = d.min(-1)
    return v, torch.gather(candidates, 2, a[..., None])[..., 0]


def rotate_inverse(torch, q, v):
    """``R(q)ᵀ v`` for unit xyzw quaternions (``einsum("...i,...ij->...j", v, quat_matrix(q))``)."""
    u, w = -q[..., :3], q[..., 3:4]
    t = 2 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def pack_primitives(torch, centers, rotations, radii, exponents):
    """``(..., 12)`` rows: centre, unit quaternion, radii, exponents (``direct_fit_kernels`` layout)."""
    q = rotations / rotations.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    return torch.cat([centers, q, radii, exponents], -1)


def packed_distance(torch, points, packed, floor: float = 1e-4):
    """``sq_signed_distance`` of world *points* to packed primitives (broadcasting)."""
    local = rotate_inverse(torch, packed[..., 3:7], points - packed[..., 0:3])
    return sq_signed_distance(torch, local, packed[..., 7:10], packed[..., 10:12], floor)


def winner_union_distance(torch, points, centers, rotations, radii, exponents, candidates, floor: float = 1e-4):
    """``union_distance`` with candidates, evaluated for the winning candidate only.

    The hard minimum passes its gradient to the winner alone, so a fused Warp
    scan (off the autograd tape) picks the winner among the K candidates and
    torch evaluates only that one: same values and gradients as
    ``union_distance``, without K × the distance and its backward on the tape.
    """
    B, N = int(centers.shape[0]), int(centers.shape[1])
    packed = pack_primitives(torch, centers, rotations, radii, exponents)              # (B, N, 12)
    winner = kernels.candidate_argmin(torch, points, packed, candidates.to(torch.int16), floor).long()
    rows = (winner + (torch.arange(B, device=points.device) * N)[:, None]).reshape(-1)
    chosen = packed.reshape(B * N, -1).index_select(0, rows).reshape(B, int(points.shape[1]), -1)
    return packed_distance(torch, points, chosen, floor), winner


# ── training data ───────────────────────────────────────────────────────────

@dataclass
class PoseData:
    """Per-pose inputs on the device (stacked over poses)."""
    features: object          # (S, B, 13) joint features of every bone
    linear: object            # (S, N, 3, 3) local -> world centre map
    offset: object            # (S, N, 3)
    prefix: object            # (S, N, 4) rotation prefix
    points: object | None = None    # (S, P, 3)
    targets: object | None = None   # (S, P) exact mesh SDF
    candidates: object | None = None  # (S, P, K)
    poses: list = field(default_factory=list)
    seconds: float = 0.0
    surface: int = 0          # the first ``surface`` points of every pose lie on the mesh
    keep: object | None = None  # (S, P) 1 = from visible skin, 0 = from buried skin (None: all)
    mirror: object | None = None  # (S,) long: index of each pose's mirror image (``mirror_tie``), None: no tie
    # Skinned mesh of every pose (``keep_vertices``), for the tip samples (``DirectFunctionFit.mine_tips``).
    vertices: object | None = None      # (S, V, 3)
    mesh_indices: object | None = None  # (3F,) int32 face indices, shared by every pose
    winding: bool = True
    tips: "TipSamples | None" = None

    def __len__(self):
        return int(self.features.shape[0])


@dataclass
class TipSamples:
    """Probes of the primitives' axis ends that lie outside the skin (see ``DirectFunctionFit.mine_tips``).

    A probe belongs to one primitive (``prim``) at fixed primitive-local
    coordinates (``local``, in units of its radii), so it moves with the
    primitive; ``anchor`` and ``normal`` are the closest skin point and the
    outward direction found when it was mined (the skin's tangent plane).
    Fixed size per pose, rewritten in place, so a captured training step keeps reading them.
    """
    points: object            # (S, M, 3) probe positions when mined
    targets: object           # (S, M) exact mesh SDF then (> tolerance where weight is 1)
    weight: object            # (S, M) 1 = mined probe, 0 = empty slot
    prim: object              # (S, M) long: primitive of the probe
    local: object             # (S, M, 3) probe in primitive axes, in units of the radii
    anchor: object            # (S, M, 3) closest skin point
    normal: object            # (S, M, 3) unit outward direction (probe - anchor)
    rounds: int = 0
    last_count: float = 0.0   # mean mined points per pose in the last round
    last_max: float = 0.0     # deepest mined point (mesh SDF) in the last round


def pose_rotation_logs(skeleton, base_pose, pose):
    """Bind-relative joint rotation vectors ``(B, 3)``, as ``JointFunctionModel.rotation_logs``."""
    bind_inverse = _unit_quaternions(_pose_rotations(skeleton, base_pose)) * [-1, -1, -1, 1]
    return _rotation_logs(_multiply_quats(bind_inverse, _pose_rotations(skeleton, pose)))


def visible_skin(computer, points, normals, offset) -> np.ndarray:
    """``True`` where the skin point is not inside another body part.

    *normals* point outward; *computer* holds the posed mesh.  A buried point
    has negative mesh SDF just outside its own face.
    """
    points = np.asarray(points, np.float32)
    return computer.query_points(points + np.float32(offset) * np.asarray(normals, np.float32)) >= 0


def build_pose_data(torch, rigged, base: BoneLocalEllipsoids, base_pose, poses, *, device="cuda",
                    surface=8000, near=8000, wide=8000, scale=0.0086, seed=0, with_samples=True,
                    skip_buried=True, winding_sign=None, log=print, should_stop=None,
                    progress=None, fast=True, thin: "ThinSampling | None" = None,
                    keep_vertices: bool = False) -> PoseData:
    """Joint features, pose maps and (optionally) SDF samples of *poses*.

    ``scale`` is the length unit of the offsets (about one voxel at grid 256):
    ``near`` points are offset by N(0, 0.5·scale), ``wide`` ones by N(0, 3·scale).
    ``skip_buried`` marks the samples of skin that lies inside another body
    part (``PoseData.keep``), see the module notes.  ``winding_sign`` (default:
    like ``skip_buried``) signs the targets by winding number, so points where
    two body parts overlap count as inside (ray parity calls them outside).
    ``thin`` (``ThinSampling``) draws more samples on thin parts and narrows
    the offsets there; None = area-uniform with the global offsets.
    ``keep_vertices`` keeps every skinned mesh on the device (``PoseData.vertices``,
    needed by the tip samples; ~12 bytes per vertex and pose).

    ``fast`` (on CUDA) samples on the GPU and queries the mesh SDF of
    ``SAMPLE_GROUP`` poses per launch, with the outward side of every face
    taken from the rest pose (``outward_face_signs``): about 7 instead of
    35 ms per pose on the T-Pose rig.  The samples follow the same
    distribution but are other random draws than the NumPy path.
    """
    winding = skip_buried if winding_sign is None else bool(winding_sign)
    if with_samples and fast and kernels.available(device) and torch.cuda.is_available():
        return _build_pose_data_fast(torch, rigged, base, base_pose, poses, device=device, surface=surface,
                                     near=near, wide=wide, scale=scale, seed=seed, skip_buried=skip_buried,
                                     winding=winding, log=log, should_stop=should_stop, progress=progress,
                                     thin=thin, keep_vertices=keep_vertices)
    started = time.perf_counter()
    skeleton = rigged.skeleton
    transform = RigWorldTransform(skeleton, base)
    features, linear, offset, prefix, points, targets, keep = [], [], [], [], [], [], []
    kept_vertices = []
    computer = SdfComputer(device=device, winding_sign=winding) if with_samples else None
    faces = np.asarray(rigged.faces, np.int32)
    rng = np.random.default_rng(seed)
    kinds = _sample_kinds(surface, near, wide)
    caps = thin.caps() if thin is not None else None
    for k, pose in enumerate(poses):
        if should_stop is not None and should_stop():
            raise DirectFitCanceled("stopped while sampling poses")
        if progress is not None:
            progress(k, len(poses))
        features.append(joint_features(pose_rotation_logs(skeleton, base_pose, pose)))
        lin, off, pre = transform.pose_map(pose)
        linear.append(lin)
        offset.append(off)
        prefix.append(pre)
        if not with_samples:
            continue
        verts = deform_mesh(rigged.vertices, rigged.skin_joints, rigged.skin_weights,
                            skeleton.compute_skin_matrices(pose))
        computer.set_mesh(np.asarray(verts, np.float32), faces)
        if keep_vertices:
            kept_vertices.append(np.asarray(verts, np.float32))
        total = surface + near + wide
        if thin is None:
            pts, nrm = surface_samples(verts, faces, total, seed=int(rng.integers(1 << 30)))
        else:
            pts, nrm, face = _surface_samples_weighted(verts, faces, total,
                                                       np.random.default_rng(int(rng.integers(1 << 30))),
                                                       thin.factor)
        tiny = np.float32(1e-4 * float(np.max(np.ptp(pts, axis=0))))
        outward = computer.query_points(pts + tiny * nrm) - computer.query_points(pts - tiny * nrm)
        nrm = nrm * np.where(outward >= 0, 1.0, -1.0)[:, None].astype(np.float32)
        if skip_buried:
            keep.append(visible_skin(computer, pts, nrm, BURIED_OFFSET * scale).astype(np.float32))
        shift = np.zeros((total, 1), np.float32)
        shift[surface:surface + near] = rng.normal(0, .5 * scale, (near, 1))
        shift[surface + near:] = rng.normal(0, 3.0 * scale, (wide, 1))
        if caps is not None:              # N(0, min(σ, cap)) = N(0, σ) · min(1, cap / σ)
            sigma = np.array([1.0, .5 * scale, 3.0 * scale], np.float32)[kinds]
            shift[:, 0] *= np.minimum(1.0, caps[kinds, face] / np.maximum(sigma, 1e-30))
        p = np.ascontiguousarray(pts + shift * nrm, np.float32)
        points.append(p)
        targets.append(computer.query_points(p))
        if log is not None and (k + 1) % 50 == 0:
            log(f"  samples {k + 1}/{len(poses)} ({time.perf_counter() - started:.1f} s)")

    def t(values, dtype=torch.float32):
        return torch.tensor(np.asarray(values), dtype=dtype, device=device)

    data = PoseData(t(features), t(linear), t(offset), t(prefix),
                    t(points) if with_samples else None, t(targets) if with_samples else None,
                    poses=list(poses))
    data.seconds = time.perf_counter() - started
    data.surface = int(surface) if with_samples else 0
    data.keep = t(keep) if with_samples and skip_buried else None
    if kept_vertices:
        data.vertices = t(kept_vertices)
        data.mesh_indices = torch.as_tensor(faces.reshape(-1), dtype=torch.int32, device=device)
        data.winding = winding
    return data


def outward_face_signs(computer, vertices, faces):
    """``(sign, unsure)`` per face at the rest pose held by *computer*.

    ``sign`` × the face's winding normal points out of the mesh.  Four
    interior points per face are tested like the per-sample test of
    ``build_pose_data`` (SDF just in front minus just behind).  Skinning keeps
    the winding, so the result holds in every pose.  ``unsure`` marks faces
    whose four tests disagree (e.g. rest-pose skin inside another body part);
    the fast sampling tests their samples again in each pose.
    """
    v = np.asarray(vertices, np.float64)
    tri = v[np.asarray(faces, np.int64)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = (cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)).astype(np.float32)
    tiny = np.float32(1e-4 * float(np.max(np.ptp(v, axis=0))))
    centres = [(tri * np.asarray(b)[None, :, None]).sum(1).astype(np.float32)
               for b in ((1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6))]
    probes = np.concatenate([c + s * tiny * normal for c in centres for s in (1, -1)])
    sdf = computer.query_points(probes).reshape(len(centres), 2, len(normal))
    votes = np.sign(sdf[:, 0] - sdf[:, 1]).sum(axis=0)
    return np.where(votes >= 0, 1.0, -1.0).astype(np.float32), np.abs(votes) < len(centres)


# Inward rays of the face thickness: the face normal plus a ring at this
# half-angle (rad), from these barycentric points of every face.
THICKNESS_CONE = 0.5
THICKNESS_RING = 8
THICKNESS_POINTS = ((1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6))


def face_thickness(vertices, faces, *, device="cuda", winding_sign=True) -> np.ndarray:
    """Feature diameter ``(F,)`` below every face of the (rest) mesh, NaN where unresolved.

    The median distance along inward rays (the face normal and a cone of
    ``THICKNESS_CONE`` around it, a shape-diameter estimate) from a few
    points of the face to the opposite skin.  A finger gets about its
    diameter, also at its tip (the cone rays leave through the side), a
    torso face its depth.  Skinning keeps it about right in every pose.
    """
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    computer = SdfComputer(device=device, winding_sign=winding_sign)
    computer.set_mesh(v.astype(np.float32), f.astype(np.int32))
    sign, _ = outward_face_signs(computer, v, f)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = -sign[:, None] * cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)
    # An orthonormal frame around every inward normal for the cone.
    helper = np.where(np.abs(inward[:, :1]) < .9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    a = np.cross(inward, helper)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    b = np.cross(inward, a)
    phi = 2 * np.pi * np.arange(THICKNESS_RING) / THICKNESS_RING
    ring = (np.cos(THICKNESS_CONE) * inward[:, None]
            + np.sin(THICKNESS_CONE) * (np.cos(phi)[None, :, None] * a[:, None]
                                        + np.sin(phi)[None, :, None] * b[:, None]))
    dirs = np.concatenate([inward[:, None], ring], 1)                                   # (F, R, 3)
    extent = float(np.max(np.ptp(v, axis=0)))
    nudge = 1e-5 * extent                                       # start just inside the own face
    starts = np.stack([(tri * np.asarray(w)[None, :, None]).sum(1) for w in THICKNESS_POINTS], 1)   # (F, S, 3)
    origins = starts[:, :, None] + nudge * inward[:, None, None]                        # (F, S, 1, 3)
    origins = np.broadcast_to(origins, (len(f), len(THICKNESS_POINTS), dirs.shape[1], 3))
    directions = np.broadcast_to(dirs[:, None], origins.shape)
    hits = kernels.ray_distances(v, f, origins.reshape(-1, 3), directions.reshape(-1, 3), 2.0 * extent,
                                 device=device).reshape(len(f), -1)
    with np.errstate(all="ignore"):
        out = np.nanmedian(np.where(hits > 2 * nudge, hits, np.nan), axis=1)
    return out.astype(np.float32)


@dataclass(frozen=True, eq=False)
class ThinSampling:
    """Thickness-adaptive samples: more of them on thin parts, offsets at their scale.

    Area-uniform samples put few points on fingers and toes, and the offset
    samples (N(0, 0.5·scale) and N(0, 3·scale), scale ≈ one voxel at 256)
    are as wide as a finger is thick, so its tip is barely seen.  The bind
    refit of the motion split then made finger SQs long and pointy (ε 0.6
    → 1.5, tips 10-20 mm out of the skin, SMPL-X 2026-12-08).

    ``factor`` (F,): faces are drawn by area × (reference / thickness) **
    ``power`` (``thin_sampling``, reference = the area-weighted median).
    The offset spreads are at most ``near`` / ``wide`` × the face's
    thickness (0 = the global spreads only).  Unresolved faces count as
    the reference thickness.
    """
    thickness: np.ndarray
    factor: np.ndarray
    near: float = 0.0
    wide: float = 0.0

    @classmethod
    def from_mesh(cls, vertices, faces, *, power=1.0, near=0.0, wide=0.0, device="cuda",
                  winding_sign=True) -> "ThinSampling":
        from thin_sampling import inverse_thickness_factors, positive_weighted_median
        thickness = face_thickness(vertices, faces, device=device, winding_sign=winding_sign)
        v = np.asarray(vertices, np.float64)
        tri = v[np.asarray(faces, np.int64)]
        area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        reference = positive_weighted_median(thickness, area)
        factor = inverse_thickness_factors(thickness, float(power), reference=reference)
        filled = np.where(np.isfinite(thickness) & (thickness > 0), thickness,
                          reference if reference is not None else np.inf)
        return cls(filled.astype(np.float32), factor.astype(np.float32), float(near), float(wide))

    def caps(self) -> np.ndarray:
        """``(3, F)`` largest offset spread per sample kind (surface, near, wide) and face."""
        inf = np.full_like(self.thickness, np.inf)
        return np.stack([inf, self.near * self.thickness if self.near > 0 else inf,
                         self.wide * self.thickness if self.wide > 0 else inf]).astype(np.float32)


def _sample_kinds(surface: int, near: int, wide: int) -> np.ndarray:
    """0 = surface, 1 = near, 2 = wide for every sample of one pose."""
    return np.repeat(np.arange(3), [int(surface), int(near), int(wide)])


def _surface_samples_weighted(vertices, faces, count, rng, factor):
    """``surface_samples`` with faces drawn by area × *factor*; also returns the faces."""
    v = np.asarray(vertices, np.float64)
    tri = v[np.asarray(faces, np.int64)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = .5 * np.linalg.norm(cross, axis=1)
    mass = area * np.asarray(factor, np.float64)
    idx = rng.choice(len(mass), size=int(count), p=mass / mass.sum())
    r1, r2 = rng.random(int(count)), rng.random(int(count))
    s1 = np.sqrt(r1)
    bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], axis=1)
    pts = np.einsum("pk,pkj->pj", bary, tri[idx])
    normals = cross[idx] / np.maximum(2.0 * area[idx, None], 1e-30)
    return pts.astype(np.float32), normals.astype(np.float32), idx


def _surface_samples_torch(torch, vertices, faces, count, generator, factor=None):
    """``surface_samples`` on the device: area-uniform points (area × *factor* with a
    ``(F,)`` *factor*), unit winding normals and their faces."""
    tri = vertices[faces]                                                     # (F, 3, 3)
    cross = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    area = .5 * cross.norm(dim=1)
    mass = area if factor is None else area * factor
    face = torch.multinomial(mass, int(count), replacement=True, generator=generator)
    r1 = torch.rand(int(count), device=vertices.device, generator=generator)
    r2 = torch.rand(int(count), device=vertices.device, generator=generator)
    s1 = r1.sqrt()
    bary = torch.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
    points = (bary[:, :, None] * tri[face]).sum(1)
    return points, cross[face] / (2 * area[face, None]).clamp_min(1e-30), face


def _build_pose_data_fast(torch, rigged, base, base_pose, poses, *, device, surface, near, wide, scale, seed,
                          skip_buried, winding, log, should_stop, progress, thin=None,
                          keep_vertices=False) -> PoseData:
    """``build_pose_data`` with samples on the GPU (see its ``fast`` notes)."""
    import warp as wp
    started = time.perf_counter()
    skeleton = rigged.skeleton
    transform = RigWorldTransform(skeleton, base)
    faces = np.asarray(rigged.faces, np.int32)
    computer = SdfComputer(device=device, winding_sign=winding)
    computer.set_mesh(np.asarray(rigged.vertices, np.float32), faces)
    use_winding = computer._winding_flag == 1
    sign, unsure = outward_face_signs(computer, rigged.vertices, faces)
    face_index = torch.as_tensor(faces.astype(np.int64), device=device)
    indices = face_index.to(torch.int32).reshape(-1).contiguous()          # shared by every posed mesh
    sign_t = torch.as_tensor(sign, device=device)
    unsure_t = torch.as_tensor(unsure, device=device) if unsure.any() else None
    total, count = surface + near + wide, len(poses)
    points = torch.empty((count, total, 3), dtype=torch.float32, device=device)
    targets = torch.empty((count, total), dtype=torch.float32, device=device)
    keep = torch.empty((count, total), dtype=torch.float32, device=device) if skip_buried else None
    sigma = torch.cat([torch.zeros(surface), torch.full((near,), .5 * scale),
                       torch.full((wide,), 3.0 * scale)]).to(device)
    factor = caps = None
    if thin is not None:
        factor = torch.as_tensor(thin.factor, dtype=torch.float32, device=device)
        caps = torch.as_tensor(thin.caps(), device=device)
        kinds = torch.as_tensor(_sample_kinds(surface, near, wide), device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    features, linear, offset, prefix = [], [], [], []
    vertices = (torch.empty((count, len(rigged.vertices), 3), dtype=torch.float32, device=device)
                if keep_vertices else None)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        for first in range(0, count, SAMPLE_GROUP):
            group = poses[first:first + SAMPLE_GROUP]
            meshes, queries, visible = [], [], []
            for k, pose in enumerate(group):
                s = first + k
                if should_stop is not None and should_stop():
                    raise DirectFitCanceled("stopped while sampling poses")
                if progress is not None:
                    progress(s, count)
                features.append(joint_features(pose_rotation_logs(skeleton, base_pose, pose)))
                lin, off, pre = transform.pose_map(pose)
                linear.append(lin)
                offset.append(off)
                prefix.append(pre)
                verts = deform_mesh(rigged.vertices, rigged.skin_joints, rigged.skin_weights,
                                    skeleton.compute_skin_matrices(pose))
                v = torch.as_tensor(np.asarray(verts, np.float32), device=device)
                if vertices is not None:
                    vertices[s] = v
                mesh = wp.Mesh(points=wp.from_torch(v, dtype=wp.vec3), indices=wp.from_torch(indices),
                               support_winding_number=use_winding)
                meshes.append((mesh, v))
                pts, nrm, face = _surface_samples_torch(torch, v, face_index, total, generator, factor)
                nrm = nrm * sign_t[face, None]
                if unsure_t is not None:
                    nrm = _orient_unsure(torch, mesh, v, pts, nrm, unsure_t[face], use_winding)
                spread = sigma if caps is None else torch.minimum(sigma, caps[kinds, face])
                shift = torch.randn(total, device=device, generator=generator) * spread
                p = pts + shift[:, None] * nrm
                points[s] = p
                queries.append(p)
                if skip_buried:
                    visible.append(pts + float(BURIED_OFFSET * scale) * nrm)
                if log is not None and (s + 1) % 50 == 0:
                    log(f"  samples {s + 1}/{count} ({time.perf_counter() - started:.1f} s)")
            n = len(group)
            sdf = kernels.multi_mesh_sdf(torch, [mesh.id for mesh, _ in meshes], torch.cat(queries + visible),
                                         total, use_winding)
            targets[first:first + n] = sdf[:n * total].view(n, total)
            if skip_buried:
                keep[first:first + n] = (sdf[n * total:].view(n, total) >= 0).float()
            torch.cuda.current_stream().synchronize()        # the meshes must outlive the launch

    def t(values):
        return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)

    data = PoseData(t(features), t(linear), t(offset), t(prefix), points, targets, poses=list(poses))
    data.seconds = time.perf_counter() - started
    data.surface = int(surface)
    data.keep = keep
    if vertices is not None:
        data.vertices, data.mesh_indices, data.winding = vertices, indices, use_winding
    return data


def _orient_unsure(torch, mesh, vertices, points, normals, unsure, use_winding):
    """Per-pose outward test (as the NumPy path) for samples on faces the rest pose left open."""
    pick = torch.nonzero(unsure).squeeze(1)
    if len(pick) == 0:
        return normals
    tiny = 1e-4 * float((vertices.max(0).values - vertices.min(0).values).max())
    p, n = points[pick], normals[pick]
    sdf = kernels.multi_mesh_sdf(torch, [mesh.id], torch.cat([p + tiny * n, p - tiny * n]), 2 * len(pick),
                                 use_winding)
    flip = torch.where(sdf[:len(pick)] - sdf[len(pick):] >= 0, 1.0, -1.0)
    normals = normals.clone()
    normals[pick] = n * flip[:, None]
    return normals


# ── progress measures ───────────────────────────────────────────────────────

def body_height(vertices) -> float:
    """Unit of the reported errors: the rest mesh's Y extent, as in the Pose Error panel."""
    return float(max(np.ptp(np.asarray(vertices, np.float64)[:, 1]), 1e-9))


@dataclass(frozen=True, eq=False)
class ValidationStats:
    """Geometry loss and surface error of one set of coefficients on the validation poses."""
    loss: float               # mean geometry loss (selects the kept coefficients)
    surface: np.ndarray       # (S,) mean |union SDF| on each pose's surface samples, model units
    p95: float                # 95th percentile of |union SDF| over all surface samples

    @property
    def mean(self) -> float:
        return float(np.mean(self.surface)) if len(self.surface) else float("nan")


@dataclass(frozen=True)
class TrainingReport:
    """Training measures since the previous report (means over the optimiser steps)."""
    loss: float               # geometry loss of the minibatches
    surface: float            # |union SDF| on their surface samples, model units (nan without)
    best: float               # best validation loss so far (inf before the first validation)


def _signed_percent(change: float) -> str:
    return f"{'−' if change < 0 else '+'}{abs(change):.0f} %"


def _duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds} s" if seconds < 90 else f"{seconds // 60} min {seconds % 60:02d} s"


@dataclass(frozen=True)
class DirectFitReport:
    """One live report of the app's direct fit; errors are shown in % of the body height."""
    step: int
    total: int
    start: ValidationStats            # all deltas zero: no morph
    latest: ValidationStats           # the last validated coefficients
    height: float = 1.0
    validated: bool = False           # *latest* was measured at this step
    train_loss: float | None = None
    train_surface: float | None = None  # model units
    rate: float = 0.0                 # optimiser steps per second
    plateau: int | None = None        # auto-stop fired at this validation step (fit is finishing)

    def percent(self, value: float) -> float:
        return 100.0 * float(value) / self.height

    @property
    def poses(self) -> int:
        return len(self.start.surface)

    @property
    def better(self) -> int:
        """Validation poses whose surface error is below the one without morph."""
        return int(np.sum(self.latest.surface < self.start.surface))

    @property
    def change(self) -> float | None:
        """Relative change of the mean validation surface error against no morph, in %."""
        start, now = self.start.mean, self.latest.mean
        if not (np.isfinite(start) and np.isfinite(now)) or start <= 0:
            return None
        return 100.0 * (now / start - 1.0)

    @property
    def remaining(self) -> float | None:
        return (self.total - self.step) / self.rate if self.rate > 0 else None

    def _validation_text(self) -> str:
        none = self.percent(self.start.mean)
        if self.step == 0 or self.change is None:
            return f"no morph {none:.3f} % of height on {self.poses} validation poses"
        return (f"validation {self.percent(self.latest.mean):.3f} % of height "
                f"(no morph {none:.3f} %, {_signed_percent(self.change)}) · "
                f"p95 {self.percent(self.latest.p95):.3f} % · "
                f"{self.better}/{self.poses} poses better")

    def _timing_text(self) -> str:
        parts = [f"{self.rate:.0f} steps/s"] if self.rate > 0 else []
        if self.remaining is not None:
            parts.append(f"~{_duration(self.remaining)} left")
        return " · ".join(parts)

    def _step_text(self) -> str:
        text = f"step {self.step:,}/{self.total:,}"
        return text + (f" (plateau at {self.plateau:,}, finishing)" if self.plateau is not None else "")

    def short_text(self) -> str:
        """Progress-bar label."""
        text = f"Joint functions · {self._step_text()}"
        change = self.change
        return text if self.step == 0 or change is None else f"{text} · {_signed_percent(change)} vs. no morph"

    def text(self) -> str:
        """One status-bar line."""
        parts = [f"Fitting joint functions: {self._step_text()}", self._validation_text()]
        timing = self._timing_text()
        return " · ".join(parts + ([timing] if timing else []))

    def live_text(self) -> str:
        """Two lines for the rig panel."""
        first = self._validation_text()
        second = [self._step_text()]
        if self.train_surface is not None and np.isfinite(self.train_surface):
            second.append(f"training poses {self.percent(self.train_surface):.3f} %")
        timing = self._timing_text()
        if timing:
            second.append(timing)
        return f"{first[0].upper()}{first[1:]}\n" + " · ".join(second)


class _BatchSchedule:
    """Minibatch pose indices on the device: ``size`` distinct poses per step.

    Drawn in blocks with one ``choice`` call per step, as the loop always did,
    so a seed gives the same batches.  Each step copies its row on the device:
    a captured step must not read a host buffer that the CPU, running ahead of
    the GPU, may already have overwritten (that silently repeated batches).
    """

    BLOCK = 1000

    def __init__(self, torch, generator, count: int, size: int, device):
        self.torch, self.generator, self.count, self.size, self.device = torch, generator, count, size, device
        self._rows, self._next = None, 0

    def next(self):
        if self._rows is None or self._next >= len(self._rows):
            block = np.stack([self.generator.choice(self.count, size=self.size, replace=False)
                              for _ in range(self.BLOCK)])
            self._rows = self.torch.as_tensor(block, dtype=self.torch.long, device=self.device)
            self._next = 0
        self._next += 1
        return self._rows[self._next - 1]


# ── the model ───────────────────────────────────────────────────────────────

class DirectFunctionFit:
    """Per-primitive joint functions fitted directly to the skinned mesh.

    ``hidden`` = 0: the quaternion polynomial, linear in the 13 features of
    every context joint.  ``hidden`` > 0: a small neural network per primitive
    on the same features (one tanh layer of ``hidden`` units, then linear),
    minus its value at the bind pose, so the base stays exact there.

    ``fast`` (CUDA only, else ignored): the union evaluates only each point's
    winning candidate on the autograd tape (``winner_union_distance``), the
    candidate refresh uses a fused Warp distance matrix, and ``train``
    replays the optimiser step as a CUDA graph (``cuda_graph``).  Same loss
    and gradients as the plain torch path; a step took 1.4 instead of 29 ms
    on the T-Pose rig (207 SQ, batch 8 × 18k samples).  The gradient sums use
    atomics, so repeated runs differ slightly (seed-noise level), unlike the
    plain path.
    """

    def __init__(self, torch, rigged, base: BoneLocalEllipsoids, base_pose: Pose | None, *,
                 varying=None, optimize_centers=True, optimize_radii=True,
                 optimize_rotations=True, optimize_exponents=True, radii_trust=6.0,
                 hidden=0, init_seed=0, device="cuda", fast=True, exponent_trust=0.0):
        self.torch, self.rigged, self.base, self.device = torch, rigged, base, device
        self.fast = bool(fast) and kernels.available(device) and torch.cuda.is_available()
        self.cuda_graph = self.fast
        self.base_pose = base_pose if base_pose is not None else Pose.t_pose()
        skeleton = rigged.skeleton
        count, bones = base.num_ellipsoids, skeleton.num_bones
        if varying is None:
            varying = np.array([any(b.joint_dof.enabled) for b in skeleton.bones])
        assignments = np.asarray(base.bone_assignments, dtype=int)
        parents = np.array([bone.parent_index for bone in skeleton.bones])
        self.contexts = [context_joints(base, i, assignments, parents, varying) for i in range(count)]
        width = max(1, max(len(c) for c in self.contexts))
        index = np.zeros((count, width), np.int64)
        mask = np.zeros((count, width), np.float32)
        for i, joints in enumerate(self.contexts):
            index[i, :len(joints)] = joints
            mask[i, :len(joints)] = 1
        self._context_index = torch.tensor(index, device=device)
        self._context_mask = torch.tensor(mask, device=device)
        self.width = width * FEATURES_PER_JOINT

        active = np.zeros(OUTPUTS, bool)
        active[0:3] = optimize_centers
        active[3:6] = optimize_radii
        active[6:9] = optimize_rotations
        exps = None if base.shape_exponents is None else np.asarray(base.shape_exponents)
        active[9:11] = optimize_exponents and exps is not None and base.primitive_type == "superquadric"
        self.active = active
        has_context = np.array([len(c) > 0 for c in self.contexts])
        self._out_mask = torch.tensor(active[None] & has_context[:, None], dtype=torch.float32, device=device)

        f = lambda a: torch.tensor(np.asarray(a, np.float64), dtype=torch.float32, device=device)  # noqa: E731
        self.size = np.exp(np.mean(np.log(np.asarray(base.local_radii, np.float64)), axis=1))
        self._size = f(self.size)
        self._base_c = f(base.local_centers)
        self._base_logr = f(np.log(np.asarray(base.local_radii, np.float64)))
        self._base_q = f(_unit_quaternions(base.local_rotations))
        exponents = np.ones((count, 2)) if exps is None else exps
        self._base_loge = f(np.log(np.clip(exponents, EPS_MIN, EPS_MAX)))
        self.log_trust = float(np.log(radii_trust))
        self._motion_weights = f([1.0] * 9 + [MOTION_EXPONENT_FACTOR ** 2] * 2)
        self.motion_scale = f(np.ones(count))
        # Share of the skin a fully visible primitive would cover (Thomsen's ellipsoid area, p = 1.6).
        r = np.asarray(base.local_radii, np.float64) ** 1.6
        area = 4 * np.pi * ((r[:, 0] * r[:, 1] + r[:, 0] * r[:, 2] + r[:, 1] * r[:, 2]) / 3) ** (1 / 1.6)
        tri = np.asarray(rigged.vertices, np.float64)[np.asarray(rigged.faces, np.int64)]
        skin = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
        self._area_share = f(area / max(skin, 1e-12))
        base_aspect = self._base_logr.max(-1).values - self._base_logr.min(-1).values
        self._aspect_limit = torch.clamp(base_aspect, min=float(np.log(8.0)))

        self.hidden = max(0, int(hidden))
        if self.hidden:
            # Random first layer on the real context features only (padding rows
            # stay zero), zero output layer: training starts at "no morph".
            rows = torch.repeat_interleave(self._context_mask, FEATURES_PER_JOINT, dim=1)
            gen = torch.Generator(device=device).manual_seed(int(init_seed))
            first = torch.randn((count, self.width, self.hidden), device=device, generator=gen)
            self.W1 = (first * rows[..., None]).requires_grad_(True)
            self.b1 = (torch.randn((count, self.hidden), device=device, generator=gen) * .5).requires_grad_(True)
            self.W = torch.zeros((count, self.hidden, OUTPUTS), device=device, requires_grad=True)
        else:
            self.W1 = self.b1 = None
            self.W = torch.zeros((count, self.width, OUTPUTS), device=device, requires_grad=True)
        self.bias = torch.zeros((count, OUTPUTS), device=device, requires_grad=True)
        self.history = []
        self.fit_seconds = 0.0
        self.planned_steps = 0          # last step of the running fit (auto-stop may lower it)
        self.learning_rates = []
        self.plateau_step = None        # validation step at which the auto-stop fired
        self.mirror_weight = 0.0        # weight of ``mirror_penalty`` (``set_mirror``; 0 = twins independent)
        self._mirror = None
        self.tip_weight = 0.0           # weight of the mined tip samples in ``geometry`` (``train`` sets it)
        self.tip_tolerance = 1.0        # free height of a tip probe above the skin, in scale units (``mine_tips``)
        self.tip_history = []           # (step, mined points per pose, deepest point in scale units)
        # Pose deltas of the exponents stay within ×/÷ exponent_trust (<= 1: only the
        # global ε range).  Free exponents let an end that pokes out of the skin
        # turn into a thin point the samples miss instead of retracting it;
        # 1.25 measured -10 % error and -34 % worst protrusion (T-Pose, 2026-12-14).
        self.log_exponent_trust = float(np.log(exponent_trust)) if exponent_trust and exponent_trust > 1 else 0.0

    def parameters(self, fit_bias=False) -> list:
        """The tensors the optimiser changes (and the checkpoint keeps)."""
        params = [self.W] + ([self.W1, self.b1] if self.hidden else [])
        return params + ([self.bias] if fit_bias else [])

    # ── forward ──
    def context_features(self, features):
        """``(S, B, 13)`` bone features -> ``(S, N, width)`` per-primitive context features."""
        gathered = features[:, self._context_index] * self._context_mask[None, :, :, None]
        return gathered.reshape(features.shape[0], -1, self.width)

    def deltas(self, features, W=None, bias=None):
        torch = self.torch
        W = self.W if W is None else W
        bias = self.bias if bias is None else bias
        x = self.context_features(features)
        if self.hidden:
            h = torch.tanh(torch.einsum("snf,nfh->snh", x, self.W1) + self.b1[None])
            x = h - torch.tanh(self.b1)[None]            # zero at the bind pose
            raw = torch.einsum("snh,nho->sno", x, W) + bias[None]
        else:
            raw = torch.einsum("snf,nfo->sno", x, W) + bias[None]
        raw = raw * self._out_mask[None]
        t = self.log_trust
        if self.log_exponent_trust > 0:
            te = self.log_exponent_trust
            return self.torch.cat([raw[..., :3], raw[..., 3:6].clamp(-t, t), raw[..., 6:9],
                                   raw[..., 9:11].clamp(-te, te)], -1)
        return self.torch.cat([raw[..., :3], raw[..., 3:6].clamp(-t, t), raw[..., 6:]], -1)

    def posed(self, data: PoseData, idx, W=None, bias=None):
        """World centres, rotations, log radii and exponents ``(S, N, ...)`` for poses *idx*."""
        torch = self.torch
        d = self.deltas(data.features[idx], W, bias)
        c_local = self._base_c[None] + d[..., 0:3] * self._size[None, :, None]
        log_r = self._base_logr[None] + d[..., 3:6]
        q_local = quat_mul(torch, self._base_q[None].expand_as(d[..., :4]), rot_exp(torch, d[..., 6:9]))
        log_e = (self._base_loge[None] + d[..., 9:11]).clamp(LOG_EPS_LO, LOG_EPS_HI)
        centers = torch.einsum("snij,snj->sni", data.linear[idx], c_local) + data.offset[idx]
        rotations = quat_mul(torch, data.prefix[idx], q_local)
        return centers, rotations, log_r, log_e, d

    # ── training ──
    def refresh_candidates(self, data: PoseData, k=16, chunk=4000):
        """The K primitives with the smallest signed distance of every sample (``data.candidates``)."""
        torch = self.torch
        k = min(int(k), self.base.num_ellipsoids)
        if self.fast:
            self._refresh_candidates_fast(data, k)
            return
        out = []
        with torch.no_grad():
            for s in range(len(data)):
                idx = torch.tensor([s], device=self.device)
                c, q, log_r, log_e, _ = self.posed(data, idx)
                R = quat_matrix(torch, q)
                rows = []
                for a in range(0, data.points.shape[1], chunk):
                    p = data.points[s:s + 1, a:a + chunk]
                    local = torch.einsum("bpni,bnij->bpnj", p[:, :, None] - c[:, None], R)
                    dist = sq_signed_distance(torch, local, log_r.exp()[:, None], log_e.exp()[:, None])
                    # The union is the signed minimum: a point deep inside a big
                    # primitive must keep it even if small ones have smaller |d|.
                    rows.append(dist.topk(k, dim=-1, largest=False).indices.to(torch.int16))
                out.append(torch.cat(rows, 1))
        # int16 keeps hundreds of poses × tens of thousands of points on the GPU.
        data.candidates = torch.cat(out, 0)

    def _refresh_candidates_fast(self, data: PoseData, k: int):
        """Top-k of a fused Warp distance matrix, several poses per launch.

        Writes into the existing candidate tensor when it fits, so a captured
        training step keeps reading the current candidates.
        """
        torch = self.torch
        count, size = int(data.points.shape[0]), int(data.points.shape[1])
        out = data.candidates
        if out is None or tuple(out.shape) != (count, size, k) or out.dtype != torch.int16:
            out = torch.empty((count, size, k), dtype=torch.int16, device=data.points.device)
        group = max(1, min(count, REFRESH_ELEMENTS // max(1, size * self.base.num_ellipsoids)))
        with torch.no_grad():
            for s in range(0, count, group):
                idx = torch.arange(s, min(s + group, count), device=self.device)
                c, q, log_r, log_e, _ = self.posed(data, idx)
                packed = pack_primitives(torch, c, q, log_r.exp(), log_e.exp())
                dist = kernels.distance_matrix(torch, data.points[s:s + group], packed)
                # Signed distance, as in the torch path: a point deep inside a big primitive keeps it.
                out[s:s + group] = dist.topk(k, dim=-1, largest=False).indices.to(torch.int16)
        data.candidates = out

    def geometry(self, data: PoseData, idx, scale, *, outside_weight=1.0, miss_weight=1.0, with_deltas=False):
        """Geometry loss of poses *idx*, the union SDF at their samples and the posed log radii.

        ``with_deltas`` appends the predicted deltas ``(S, N, 11)`` (for ``motion_penalty``).
        """
        torch = self.torch
        c, q, log_r, log_e, d = self.posed(data, idx)
        if self.fast:
            union, _ = winner_union_distance(torch, data.points[idx], c, q, log_r.exp(), log_e.exp(),
                                             data.candidates[idx])
        else:
            union, _ = union_distance(torch, data.points[idx], c, q, log_r.exp(), log_e.exp(),
                                      data.candidates[idx].long())
        T = data.targets[idx]
        res = (union - T) / scale
        weight = torch.where(T.abs() < 3.0 * scale, 1.0, .25)
        huber = weight * torch.nn.functional.huber_loss(res, torch.zeros_like(res), reduction="none", delta=.25)
        protrude = torch.relu(-union / scale) * (T > 0)
        miss = torch.relu(union / scale) * (T < 0)
        terms = huber + outside_weight * protrude ** 2 + miss_weight * miss ** 2
        if data.keep is None:
            norm = float(terms.numel())
            geometry = terms.sum() / norm
        else:                                   # buried skin samples do not count
            keep = data.keep[idx]
            norm = keep.sum().clamp_min(1.0)
            geometry = (keep * terms).sum() / norm
        tips = data.tips
        if tips is not None and self.tip_weight > 0:
            # Axis-end probes outside the skin: each probe moves with its primitive and pays
            # its height above the skin's tangent plane beyond the tolerance, squared like
            # the outside term (each like one sample).  Moving the primitive away from the
            # skin costs more, so the fit pulls the end back instead of letting it flee.
            prim = tips.prim[idx]                                                   # (S, M)
            c_p = torch.gather(c, 1, prim[..., None].expand(-1, -1, 3))
            q_p = torch.gather(q, 1, prim[..., None].expand(-1, -1, 4))
            r_p = torch.gather(log_r, 1, prim[..., None].expand(-1, -1, 3)).exp()
            x = torch.einsum("smij,smj->smi", quat_matrix(torch, q_p), tips.local[idx] * r_p) + c_p
            height = ((x - tips.anchor[idx]) * tips.normal[idx]).sum(-1)
            pen = torch.relu(height / scale - self.tip_tolerance) ** 2
            geometry = geometry + self.tip_weight * (tips.weight[idx] * pen).sum() / norm
        if with_deltas:
            return geometry, union, log_r, d
        return geometry, union, log_r

    def mine_tips(self, data: PoseData, scale, *, slots=1024, tolerance=1.0, group=16):
        """Refill ``data.tips``: axis-end probes of the posed primitives that lie outside the skin.

        The training samples lie in a band around the skin (normal offsets of
        σ = 0.5 and 3 ``scale``).  A primitive end that pokes out further
        than that (an upper-arm SQ through the top of the shoulder, measured
        up to ~12 ``scale`` on the T-Pose rig) meets almost no sample, and the
        fit can hide the rest of it by raising the exponent to its maximum:
        the end turns into a thin point that the samples miss, while its
        extent along the axis, which does not depend on the exponents, stays.
        Probes on the six axis ends of every primitive at 100, 75 and 50 % of
        its extent (``TIP_FRACTIONS``) catch these ends; the ``slots`` deepest
        probes per pose with mesh SDF above ``tolerance`` × ``scale`` are kept
        with their primitive, their local coordinates and the skin's tangent
        plane at the closest point (``geometry`` makes each pay its height
        above that plane beyond the tolerance).

        The probes move with their primitive.  Fixed world points (the first
        version, 2026-12-14 morning) only said "the union must not be here":
        a primitive could also shrink and move away from them, outside the
        sample band, where every new round mined its new ends again and
        pushed it further — on SMPL-X, foot and upper-arm SQs ended up
        7-30 cm outside the body in most poses.  Needs ``data.vertices``.
        """
        torch = self.torch
        if data.vertices is None:
            raise ValueError("Tip samples need the skinned meshes (build_pose_data(keep_vertices=True))")
        count, n = len(data), self.base.num_ellipsoids
        slots = int(slots)
        fractions = len(TIP_FRACTIONS)
        per_pose = n * 6 * fractions
        slots = min(slots, per_pose)
        self.tip_tolerance = float(tolerance)
        tips = data.tips
        if tips is None or tuple(tips.points.shape[:2]) != (count, slots):
            dev = data.features.device
            z = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=dev)  # noqa: E731
            tips = data.tips = TipSamples(z(count, slots, 3), z(count, slots), z(count, slots),
                                          z(count, slots, dtype=torch.long), z(count, slots, 3),
                                          z(count, slots, 3), z(count, slots, 3))
        # Axis ends ±r_x, ±r_y, ±r_z: the same for every exponent.
        axes = torch.cat([torch.eye(3, device=self.device), -torch.eye(3, device=self.device)])       # (6, 3)
        frac = torch.tensor(TIP_FRACTIONS, dtype=torch.float32, device=self.device)
        unit = (axes[:, None, :] * frac[None, :, None]).reshape(-1, 3)                  # (6F, 3) local / radii
        owner = torch.arange(n, device=self.device).repeat_interleave(len(unit))       # (P,)
        unit_all = unit.repeat(n, 1)                                                    # (P, 3)
        mined, deepest = 0.0, 0.0
        with torch.no_grad():
            for first in range(0, count, group):
                idx = torch.arange(first, min(first + group, count), device=self.device)
                c, q, log_r, _, _ = self.posed(data, idx)
                local = unit[None, None] * log_r.exp()[:, :, None, :]                # (G, N, 6F, 3)
                R = quat_matrix(torch, q)                                           # (G, N, 3, 3)
                world = torch.einsum("gnij,gndj->gndi", R, local) + c[:, :, None, :]
                points = world.reshape(len(idx), -1, 3).contiguous()                # (G, P, 3)
                sdf, closest = self._mesh_sdf(data, idx, points, closest=True)      # (G, P), (G, P, 3)
                score = torch.where(sdf > float(tolerance) * float(scale), sdf, torch.full_like(sdf, -1.0))
                top, pick = score.topk(slots, dim=1)
                at = lambda a: torch.gather(a, 1, pick[..., None].expand(-1, -1, a.shape[-1]))  # noqa: E731
                chosen, anchor = at(points), at(closest)
                normal = chosen - anchor
                normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                valid = (top > 0).float()
                tips.points[idx] = chosen
                tips.targets[idx] = top.clamp_min(0.0)
                tips.weight[idx] = valid
                tips.prim[idx] = owner[pick]
                tips.local[idx] = unit_all[pick]
                tips.anchor[idx] = anchor
                tips.normal[idx] = normal
                mined += float(valid.sum())
                deepest = max(deepest, float(top.max()))
        tips.rounds += 1
        tips.last_count = mined / max(1, count)
        tips.last_max = deepest
        return tips

    def _mesh_sdf(self, data: PoseData, idx, points, closest=False):
        """Exact mesh SDF ``(G, P)`` of ``points (G, P, 3)`` against the skinned meshes of poses *idx*.

        ``closest`` also returns the closest skin points ``(G, P, 3)``.
        """
        torch = self.torch
        G, P = int(points.shape[0]), int(points.shape[1])
        if self.fast:
            import warp as wp
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
                meshes = [wp.Mesh(points=wp.from_torch(data.vertices[int(s)].contiguous(), dtype=wp.vec3),
                                  indices=wp.from_torch(data.mesh_indices), support_winding_number=data.winding)
                          for s in idx.tolist()]
                ids = [m.id for m in meshes]
                if closest:
                    sdf, near = kernels.multi_mesh_closest(torch, ids, points.reshape(-1, 3), P, data.winding)
                else:
                    sdf = kernels.multi_mesh_sdf(torch, ids, points.reshape(-1, 3), P, data.winding)
                torch.cuda.current_stream().synchronize()     # the meshes must outlive the launch
            return (sdf.view(G, P), near.view(G, P, 3)) if closest else sdf.view(G, P)
        computer = SdfComputer(device=self.device, winding_sign=data.winding)
        faces = data.mesh_indices.cpu().numpy().reshape(-1, 3)
        out, near = [], []
        for g, s in enumerate(idx.tolist()):
            computer.set_mesh(data.vertices[s].cpu().numpy(), faces)
            p = points[g].cpu().numpy().astype(np.float32)
            d = computer.query_points(p)
            out.append(d)
            if closest:
                # Gradient by central differences; the closest point lies |d| along it.
                h = np.float32(1e-4 * max(1e-6, float(np.ptp(data.vertices[s].cpu().numpy(), axis=0).max())))
                grad = np.stack([computer.query_points(p + h * e) - computer.query_points(p - h * e)
                                 for e in np.eye(3, dtype=np.float32)], -1)
                grad /= np.maximum(np.linalg.norm(grad, axis=-1, keepdims=True), 1e-12)
                near.append(p - d[:, None] * grad)
        sdf = torch.as_tensor(np.stack(out), dtype=torch.float32, device=points.device)
        if closest:
            return sdf, torch.as_tensor(np.stack(near), dtype=torch.float32, device=points.device)
        return sdf

    def motion_penalty(self, d, scale):
        """Mean squared surface motion of the primitives against their bind shape, in ``scale`` units².

        Each delta is turned into a length with the primitive's size: centre
        shift, radius change and rotation move the surface by about
        ``size · |delta|``, an exponent change by about a third of that.  The
        geometry loss only reaches a primitive where it defines the union
        surface, so a mostly hidden one (a pelvis core with ~8 % of its
        surface visible) otherwise turns and reshapes as a whole to fit a few
        samples.  Big primitives pay the most for the same delta.  Each
        primitive's term is scaled by ``motion_scale`` (all ones, or the
        hidden share from ``hidden_weights``).
        """
        # The weights live on the device already: a captured step cannot copy from the host.
        size = (self._size / float(scale)) ** 2 * self.motion_scale
        return ((d ** 2 * self._motion_weights).sum(-1) * size[None]).mean()

    def set_mirror(self, pairs, weight: float = 1.0) -> None:
        """Tie the twins of *pairs* (``mirror_tie.MirrorPairs`` of this base) with ``mirror_penalty``."""
        torch = self.torch
        if pairs is None or not len(pairs) or weight <= 0:
            self.mirror_weight, self._mirror = 0.0, None
            return
        t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)  # noqa: E731
        self._mirror = dict(source=t(pairs.source, torch.long), target=t(pairs.target, torch.long),
                            perm=t(pairs.perm, torch.long), sign=t(pairs.sign), reflect=t(pairs.reflect),
                            shift=t(pairs.shift))
        self.mirror_weight = float(weight)

    def mirror_penalty(self, data: PoseData, idx, scale):
        """Mean squared difference, in ``scale`` units², between every twin in pose ``s`` and the
        mirror image of its partner in the mirror pose ``data.mirror[s]`` (``set_mirror``).

        Centres count directly, rotations, radii and exponents through the
        surface motion they cause (size × change, exponents a third of that),
        as in ``motion_penalty``.  On a mirror-symmetric rig the true motion
        satisfies this exactly, so it only removes what the twins learned from
        their own (random) samples.  On-plane primitives are their own twin.
        """
        torch, m = self.torch, self._mirror
        c, q, log_r, log_e, _ = self.posed(data, idx)
        cm, qm, log_rm, log_em, _ = self.posed(data, data.mirror[idx])
        s, t = m["source"], m["target"]
        c_src = cm[:, s] * m["reflect"] + m["shift"]
        R_src = quat_matrix(torch, qm[:, s]) * m["reflect"][:, None]                 # reflect world rows
        perm = m["perm"][None, :, None, :].expand(R_src.shape[0], -1, 3, -1)
        R_src = torch.gather(R_src, -1, perm) * m["sign"][None, :, None, :]           # twin axis convention
        r_src = torch.gather(log_rm[:, s], -1, m["perm"][None].expand(log_rm.shape[0], -1, -1))
        size = (self._size[t] / float(scale))[None]
        center = (((c[:, t] - c_src) / float(scale)) ** 2).sum(-1)
        rotation = .5 * ((quat_matrix(torch, q[:, t]) - R_src) ** 2).sum((-1, -2)) * size ** 2
        radii = ((log_r[:, t] - r_src) ** 2).sum(-1) * size ** 2
        exponents = ((log_e[:, t] - log_em[:, s]) ** 2).sum(-1) * (MOTION_EXPONENT_FACTOR * size) ** 2
        return (center + rotation + radii + exponents).mean()

    def hidden_weights(self, data: PoseData):
        """``(N,)`` motion-penalty scale per primitive: 1 when it never defines the surface, 0 when fully visible.

        Counts the visible surface samples each primitive wins in the training
        poses (``data.candidates`` puts the union winner first) and compares
        that with the share of the skin its own surface area would cover.
        """
        torch = self.torch
        count = self.base.num_ellipsoids
        with torch.no_grad():
            winners = data.candidates[:, :data.surface, 0].long().reshape(-1)
            keep = (data.keep[:, :data.surface].reshape(-1) if data.keep is not None
                    else torch.ones(winners.shape, device=winners.device))
            wins = torch.zeros(count, device=winners.device).index_add_(0, winners, keep)
            share = wins / keep.sum().clamp_min(1.0)
            visible = (share / self._area_share).clamp(0.0, 1.0)
            return (1.0 - visible) ** 2

    def surface_errors(self, data: PoseData, idx, union):
        """``|union SDF|`` on the surface samples of poses *idx* and their visibility weights."""
        errors = union[:, :data.surface].abs()
        weights = (data.keep[idx, :data.surface] if data.keep is not None
                   else self.torch.ones_like(errors))
        return errors, weights

    def regularizer(self, log_r, *, ridge=1e-4, elongation_weight=1.0):
        torch = self.torch
        aspect = log_r.max(-1).values - log_r.min(-1).values
        elong = (torch.relu(aspect - self._aspect_limit[None]) ** 2).mean()
        reg = sum((p ** 2).sum() for p in self.parameters(fit_bias=True)) / self.W.shape[0]
        return elongation_weight * elong + ridge * reg

    def loss(self, data: PoseData, idx, scale, *, outside_weight=1.0, miss_weight=1.0,
             ridge=1e-4, elongation_weight=1.0):
        geometry, _, log_r = self.geometry(data, idx, scale, outside_weight=outside_weight,
                                           miss_weight=miss_weight)
        return geometry + self.regularizer(log_r, ridge=ridge, elongation_weight=elongation_weight), geometry

    def validation_stats(self, data: PoseData, scale, batch=None, **weights) -> ValidationStats:
        """Geometry loss plus the surface error of every pose (``|union SDF|`` on its visible surface samples).

        ``batch`` poses per forward pass (default 32 on the fast path, else 8).
        """
        torch = self.torch
        batch = int(batch) if batch else (32 if self.fast else 8)
        total, surface, visible = 0.0, [], []
        with torch.no_grad():
            for s in range(0, len(data), batch):
                idx = torch.arange(s, min(s + batch, len(data)), device=self.device)
                geometry, union, _ = self.geometry(data, idx, scale, **weights)
                total += float(geometry) * len(idx)
                if data.surface:
                    errors, keep = self.surface_errors(data, idx, union)
                    surface.append(errors)
                    visible.append(keep)
        if surface:
            errors = torch.cat(surface).cpu().numpy().astype(np.float64)
            keep = torch.cat(visible).cpu().numpy() > 0
            per_pose = (errors * keep).sum(axis=1) / np.maximum(keep.sum(axis=1), 1)
            p95 = float(np.percentile(errors[keep], 95)) if keep.any() else float("nan")
        else:
            per_pose, p95 = np.full(len(data), np.nan), float("nan")
        return ValidationStats(total / len(data), per_pose, p95)

    def validation(self, data: PoseData, scale, batch=None, **weights):
        return self.validation_stats(data, scale, batch, **weights).loss

    def train(self, data: PoseData, *, validation: PoseData | None = None, scale=0.0086,
              steps=3000, batch=8, lr=3e-3, ridge=1e-4, refresh_every=1000, eval_every=250,
              fit_bias=False, outside_weight=1.0, miss_weight=1.0, seed=0, log=print,
              should_stop=None, progress=None, evaluated=None, stop_window=0, stop_gain=0.01,
              stop_tail=0, motion=0.0, motion_hidden=False, tip_weight=0.0, tip_every=500,
              tip_slots=1024, tip_tolerance=1.0):
        """Adam over minibatches of poses; keeps the coefficients with the best validation loss.

        ``tip_weight`` > 0 adds the mined tip samples (``mine_tips``, every
        ``tip_every`` steps, training poses only; needs ``keep_vertices``):
        primitive ends far outside the skin, which the sample band does not reach.

        ``fit_bias=False`` (default) keeps the base exactly at the bind pose
        (all features are zero there), so only pose-dependent changes are
        learned.  A free bias re-fits the rest shape with this sample loss,
        which is coarser than the base fit's, and made the bind pose and the
        low-motion regions (torso, hands) worse.  Strong ``outside_weight``
        values shrink primitives (fewer bulges, more misses); 1/1 measured best.
        ``motion`` weighs ``motion_penalty`` (training loss only; the kept
        coefficients are still chosen by the validation geometry loss);
        ``motion_hidden`` scales it per primitive by ``hidden_weights``, so
        visible primitives move freely and hidden ones stay calm.

        Without auto-stop the learning rate follows a cosine from ``lr`` to
        5 % over ``steps``.  Auto-stop (``stop_window`` > 0, needs
        *validation*) keeps ``lr`` constant until the best validation loss
        fell by less than ``stop_gain`` (relative) over the last
        ``stop_window`` steps; the rate then decays linearly to the floor over
        ``stop_tail`` more steps and the fit ends there (``planned_steps``;
        ``plateau_step`` is the validation that fired).  Without a plateau
        the decay starts ``stop_tail`` steps before ``steps``.  On the T-Pose
        rig this beat the cosine over a fixed 3000 steps (polynomial 0.0975
        vs 0.0994 % of height after 3600 steps; neural 0.0916 after 3300
        steps, like 6000 cosine steps).

        ``progress(step, planned, TrainingReport)`` runs about 100 times;
        ``evaluated(step, ValidationStats, improved)`` after every validation
        (``improved``: these coefficients are the kept ones now).

        On the fast path (``cuda_graph``) the first ``GRAPH_WARMUP`` steps run
        eagerly, then the step (forward, backward, Adam) is captured once as
        a CUDA graph and replayed: the ~800 kernel launches per step were the
        bottleneck.  If the capture fails, the fit continues eagerly.
        """
        torch = self.torch
        started = time.perf_counter()
        params = self.parameters(fit_bias)
        graphed = self.fast and self.cuda_graph
        # A captured Adam step reads its learning rate from a device tensor.
        lr_now = torch.tensor(float(lr), device=self.device) if graphed else None
        optimizer = torch.optim.Adam(params, lr=lr_now if graphed else lr, capturable=graphed)
        steps = int(steps)
        floor = lr * .05
        schedule = _BatchSchedule(torch, np.random.default_rng(seed), len(data), min(batch, len(data)),
                                  self.device)
        for target in (data, validation):
            if target is not None and target.candidates is None:
                self.refresh_candidates(target)
        self.tip_weight = float(tip_weight)
        self.tip_history = []

        def mine(step):
            # Training poses only: the validation loss stays the plain sample loss, so
            # checkpoints and the auto-stop compare like with like across mining rounds.
            self.mine_tips(data, scale, slots=tip_slots, tolerance=tip_tolerance)
            self.tip_history.append((step, data.tips.last_count, data.tips.last_max / float(scale)))

        if self.tip_weight > 0:
            mine(0)
        # In place: a captured step reads this tensor.
        self.motion_scale.copy_(self.hidden_weights(data) if motion > 0 and motion_hidden and data.surface
                                else torch.ones_like(self.motion_scale))
        self.planned_steps, self.plateau_step = steps, None
        self.learning_rates = []        # the rate of every step (schedule check)
        self.graph_replays = 0          # steps run as a CUDA graph replay
        auto_stop = int(stop_window) > 0 and validation is not None
        tail_start, tail_lr = None, lr
        best = (np.inf, None)
        best_curve = []                 # (step, best validation loss so far)
        idx = torch.zeros(schedule.size, dtype=torch.long, device=self.device)
        # Sums since the last report stay on the device: no sync per step.
        sums = torch.zeros(2, device=self.device)          # geometry loss, surface error
        window_steps = 0
        report_every = max(1, steps // 100)      # about 100 reports at the maximum length

        def body():
            """One optimiser step on the poses in ``idx`` (what the CUDA graph replays)."""
            geometry, union, log_r, d = self.geometry(data, idx, scale, outside_weight=outside_weight,
                                                      miss_weight=miss_weight, with_deltas=True)
            loss = geometry + self.regularizer(log_r, ridge=ridge)
            if motion > 0:
                loss = loss + float(motion) * self.motion_penalty(d, scale)
            if self.mirror_weight > 0 and data.mirror is not None:
                loss = loss + self.mirror_weight * self.mirror_penalty(data, idx, scale)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                if data.surface:
                    errors, keep = self.surface_errors(data, idx, union)
                    surface = (errors * keep).sum() / keep.sum().clamp_min(1.0)
                else:
                    surface = torch.full_like(geometry, float("nan"))
                sums.add_(torch.stack([geometry.detach(), surface]))
            return geometry.detach()

        graph = side = last = None
        step = 0
        while step < self.planned_steps:
            step += 1
            if should_stop is not None and should_stop():
                raise DirectFitCanceled(f"stopped at step {step}")
            if auto_stop and tail_start is None and step > steps - int(stop_tail):
                # No plateau: decay over the last stop_tail steps anyway.
                tail_start, tail_lr = step - 1, lr
            if tail_start is None:
                rate = lr if auto_stop else floor + (lr - floor) * .5 * (1 + np.cos(np.pi * (step - 1) / steps))
            else:
                left = (self.planned_steps - step + 1) / max(1, self.planned_steps - tail_start)
                rate = floor + (tail_lr - floor) * left
            self.learning_rates.append(float(rate))
            if lr_now is not None:
                lr_now.fill_(rate)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = rate
            idx.copy_(schedule.next())
            if graph is None and graphed and step > GRAPH_WARMUP:
                graph, last = self._capture(body, optimizer)
                graphed = graph is not None
            if graph is not None:
                graph.replay()
                self.graph_replays += 1
            elif graphed:
                # The warm-up steps before the capture run on a side stream, as CUDA graphs require.
                side = side or torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    optimizer.zero_grad(set_to_none=True)
                    last = body()
                torch.cuda.current_stream().wait_stream(side)
            else:
                optimizer.zero_grad(set_to_none=True)
                last = body()
            window_steps += 1
            if refresh_every and step % refresh_every == 0 and step < self.planned_steps:
                self.refresh_candidates(data)
                if validation is not None:
                    self.refresh_candidates(validation)
            if self.tip_weight > 0 and tip_every and step % int(tip_every) == 0 and step < self.planned_steps:
                mine(step)
            if step % eval_every == 0 or step == self.planned_steps:
                train_loss = float(last)
                stats = (self.validation_stats(validation, scale, outside_weight=outside_weight,
                                               miss_weight=miss_weight)
                         if validation is not None else None)
                val = stats.loss if stats is not None else train_loss
                self.history.append((step, train_loss, val))
                improved = val < best[0]
                if improved:
                    best = (val, [p.detach().clone() for p in params])
                best_curve.append((step, best[0]))
                if auto_stop and tail_start is None and step < self.planned_steps:
                    earlier = [b for s_, b in best_curve if s_ <= step - int(stop_window)]
                    if earlier and np.isfinite(earlier[-1]) and earlier[-1] > 0 \
                            and 1.0 - best[0] / earlier[-1] < float(stop_gain):
                        self.plateau_step = step
                        tail_start, tail_lr = step, rate
                        self.planned_steps = min(steps, step + max(0, int(stop_tail)))
                if log is not None:
                    log(f"  step {step:5d}  train {train_loss:.5f}  val {val:.5f}  "
                        f"({time.perf_counter() - started:.1f} s)"
                        + ("  plateau: stopping" if self.plateau_step == step else ""))
                if evaluated is not None and stats is not None:
                    evaluated(step, stats, improved)
            if progress is not None and (step % report_every == 0 or step == self.planned_steps):
                loss_sum, surface_sum = sums.tolist()
                sums.zero_()
                report = TrainingReport(loss_sum / window_steps, surface_sum / window_steps, best[0])
                window_steps = 0
                progress(step, self.planned_steps, report)
        optimizer.zero_grad(set_to_none=True)      # drops the gradients held in the graph's memory
        if best[1] is not None:
            with torch.no_grad():
                for param, kept in zip(params, best[1]):
                    param.copy_(kept)
        self.fit_seconds = time.perf_counter() - started
        return best[0]

    def _capture(self, body, optimizer):
        """``(graph, output)`` of *body* captured as a CUDA graph, or ``(None, None)`` if that fails.

        Capturing records the step without running it.  ``thread_local``: the
        GUI thread may use CUDA while the worker captures.
        """
        torch = self.torch
        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)      # backward allocates the gradients in the graph's pool
        try:
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                out = body()
        except Exception as exc:  # noqa: BLE001 - the eager step computes the same thing
            print(f"[Direct fit] CUDA graph capture failed, continuing without it: {exc}")
            self.cuda_graph = False
            optimizer.zero_grad(set_to_none=True)
            return None, None
        return graph, out

    # ── export ──
    def to_model(self, data: PoseData):
        """A ``JointFunctionModel`` (stored-coefficient layout) with clip ranges from *data*."""
        from primitive_set_io import _function_model_from_state
        torch = self.torch
        with torch.no_grad():
            seen = torch.cat([self.deltas(data.features[s:s + 16]) for s in range(0, len(data), 16)])
            seen = seen.cpu().numpy().astype(np.float64)                         # (S, N, 11)
            W = self.W.detach().cpu().numpy().astype(np.float64)
            bias = (self.bias.detach() * self._out_mask).cpu().numpy().astype(np.float64)
            if self.hidden:
                W1 = self.W1.detach().cpu().numpy().astype(np.float64)
                b1 = self.b1.detach().cpu().numpy().astype(np.float64)
        count = self.base.num_ellipsoids
        lo, hi = seen.min(axis=0), seen.max(axis=0)
        span = hi - lo
        low, high = np.minimum(lo - .1 * span, 0), np.maximum(hi + .1 * span, 0)
        low[:, 3:6] = np.maximum(low[:, 3:6], -self.log_trust)
        high[:, 3:6] = np.minimum(high[:, 3:6], self.log_trust)
        if self.log_exponent_trust > 0:
            low[:, 9:11] = np.maximum(low[:, 9:11], -self.log_exponent_trust)
            high[:, 9:11] = np.minimum(high[:, 9:11], self.log_exponent_trust)
        active = np.flatnonzero(self.active)
        contexts, outputs, weights, hidden = [], [], [], []
        for i, joints in enumerate(self.contexts):
            contexts.append(list(joints))
            outs = active if joints else np.zeros(0, np.int64)
            outputs.append(np.asarray(outs, np.int64))
            rows = len(joints) * FEATURES_PER_JOINT
            if self.hidden and joints:
                # Stored as a plain tanh layer: the bind-pose offset
                # tanh(b1)·W moves into the constant term.
                weights.append(W[i][:, outs])
                hidden.append((W1[i, :rows], b1[i]))
                bias[i, outs] -= np.tanh(b1[i]) @ W[i][:, outs]
            else:
                weights.append(W[i, :rows][:, outs])
                hidden.append(None)
            off = np.setdiff1d(np.arange(OUTPUTS), outs)
            low[i, off] = high[i, off] = 0
        library = PoseCorrectiveLibrary(base=self.base, keys=[], base_pose=self.base_pose)
        model = _function_model_from_state(self.rigged.skeleton, library, contexts, outputs, weights,
                                           low, high, self.size, bias,
                                           hidden=hidden if self.hidden else None)
        model.sample_count = len(data)
        model.fit_seconds = self.fit_seconds
        return model


# ── motion-aware split ──────────────────────────────────────────────────────
#
# Most of the motion error sits where single primitives cannot follow the
# skin (thighs, hips, shins, upper arms, shoulders).  Halving exactly those
# primitives, chosen by the error they win in motion (mirror twins together),
# and refitting the bind pose gave on the T-Pose rig (207 SQ, 800 poses,
# neural 32, 2026-11-27, fresh samples, % of height): +40 SQ -> random poses
# 0.0579 -> 0.0477 (-18 %), real clips 0.0562 -> 0.0454 (-19 %), bind
# 0.0459 -> 0.0340; the whole fit 12 -> 30 s.  40 more SQ in the torso gave
# only -5 %; the static refit alone nothing in motion.  The primitives stay
# convex superquadrics (bending would have matched it but is not convex).

SPLIT_SHARE = 0.25          # at most this share of the base is halved
SPLIT_LENGTH = 0.6          # each half keeps this share of the long radius ...
SPLIT_OFFSET = 0.4          # ... and sits this share of it from the old centre (they overlap)
SPLIT_PROBE_POSES = 60      # training poses whose errors choose the primitives
REFIT_STEPS = 800
REFIT_SAMPLES = 12000       # per sample kind and set at the bind pose
REFIT_SETS = 4


def split_count(requested: int, primitives: int) -> int:
    """Primitives a split of *requested* adds to a base of *primitives* (at most ``SPLIT_SHARE``)."""
    return max(0, min(int(requested), int(SPLIT_SHARE * int(primitives))))


def primitive_error_mass(fit: DirectFunctionFit, data: PoseData, poses) -> np.ndarray:
    """``|union SDF|`` of the visible surface samples of *poses*, summed onto the primitive winning them.

    Refreshes ``data.candidates`` for the fit's current coefficients first.
    """
    torch = fit.torch
    fit.refresh_candidates(data)
    poses = np.asarray(poses, np.int64)
    count = data.surface or int(data.points.shape[1])
    mass = torch.zeros(fit.base.num_ellipsoids, dtype=torch.float32, device=data.points.device)
    with torch.no_grad():
        for s in range(0, len(poses), 16):
            idx = torch.as_tensor(poses[s:s + 16], device=data.points.device)
            c, q, log_r, log_e, _ = fit.posed(data, idx)
            if fit.fast:
                union, winner = winner_union_distance(torch, data.points[idx], c, q, log_r.exp(), log_e.exp(),
                                                      data.candidates[idx])
            else:
                union, winner = union_distance(torch, data.points[idx], c, q, log_r.exp(), log_e.exp(),
                                               data.candidates[idx].long())
            error = union[:, :count].abs()
            if data.keep is not None:
                error = error * data.keep[idx, :count]
            mass.index_add_(0, winner[:, :count].reshape(-1).long(), error.reshape(-1))
    return mass.cpu().numpy().astype(np.float64)


def mirror_partners(rigged, base: BoneLocalEllipsoids, base_pose, tolerance: float = 0.25) -> np.ndarray:
    """Mirror twin of every primitive at the bind pose: its index, itself on the plane, -1 for none.

    The plane comes from the skinned mesh (``detect_mirror_plane``).  Twins
    are mutual nearest mirrored centres closer than *tolerance* × the
    smallest radius, with radii within 15 %.
    """
    from bone_symmetry import detect_mirror_plane
    count = base.num_ellipsoids
    partner = np.full(count, -1, np.int64)
    skeleton = rigged.skeleton
    verts = deform_mesh(rigged.vertices, rigged.skin_joints, rigged.skin_weights,
                        skeleton.compute_skin_matrices(base_pose))
    plane = detect_mirror_plane(np.asarray(verts, np.float64))
    if plane is None or count == 0:
        return partner
    axis, coord = plane
    transform = RigWorldTransform(skeleton, base)
    centers, radii, _ = transform.apply(base, transform.pose_map(base_pose))
    centers, size = np.asarray(centers, np.float64), np.sort(np.asarray(radii, np.float64), axis=1)
    mirrored = centers.copy()
    mirrored[:, axis] = 2 * coord - mirrored[:, axis]
    distance = np.linalg.norm(mirrored[:, None] - centers[None], axis=-1)
    nearest = distance.argmin(axis=1)
    rows = np.arange(count)
    close = distance[rows, nearest] < tolerance * size[:, 0]
    alike = np.abs(size - size[nearest]).max(axis=1) < .15 * size[:, 2]
    mutual = nearest[nearest] == rows
    found = close & alike & mutual
    partner[found] = nearest[found]
    return partner


def choose_split(mass, partners, count: int) -> np.ndarray:
    """Primitives to halve: the most error per added primitive; mirror twins are halved together."""
    mass = np.asarray(mass, np.float64)
    groups, seen = [], set()
    for i in range(len(mass)):
        if i in seen:
            continue
        j = int(partners[i]) if partners is not None else -1
        group = [i] if j < 0 or j == i else sorted({i, j})
        seen.update(group)
        groups.append(group)
    groups.sort(key=lambda g: -float(mass[g].sum()) / len(g))
    chosen = []
    for group in groups:
        if float(mass[group].sum()) <= 0:
            break
        if len(chosen) + len(group) <= count:
            chosen += group
        if len(chosen) >= count:
            break
    return np.asarray(sorted(chosen), np.int64)


def split_primitives(base: BoneLocalEllipsoids, chosen) -> BoneLocalEllipsoids:
    """*base* with every chosen primitive halved along its longest axis.

    The first half replaces the primitive (other indices stay), the second
    is appended.  Both keep the rotation, the other radii, the exponents and
    the bone of the original; they overlap (``SPLIT_LENGTH``, ``SPLIT_OFFSET``)
    so the union has no waist.  ``refit_bind_pose`` then fits them to the skin.
    """
    chosen = np.asarray(sorted({int(i) for i in chosen}), np.int64)
    if not len(chosen):
        return base
    radii = np.asarray(base.local_radii, np.float64).copy()
    centers = np.asarray(base.local_centers, np.float64).copy()
    q = _unit_quaternions(base.local_rotations)[chosen]
    axis = np.argmax(radii[chosen], axis=1)
    reach = np.zeros((len(chosen), 3))
    reach[np.arange(len(chosen)), axis] = SPLIT_OFFSET * radii[chosen, axis]
    t = 2 * np.cross(q[:, :3], reach)
    offset = reach + q[:, 3:4] * t + np.cross(q[:, :3], t)              # rotate into bone-local space
    second = centers[chosen] - offset
    centers[chosen] += offset
    radii[chosen, axis] *= SPLIT_LENGTH
    rows = np.r_[np.arange(base.num_ellipsoids), chosen]

    def col(values):
        return None if values is None else np.asarray(values)[rows]

    return BoneLocalEllipsoids(
        local_centers=np.r_[centers, second].astype(np.float32),
        local_radii=np.r_[radii, radii[chosen]].astype(np.float32),
        local_rotations=np.asarray(col(base.local_rotations), np.float32),
        bone_assignments=col(base.bone_assignments), attachment_joints=col(base.attachment_joints),
        attachment_weights=col(base.attachment_weights), primitive_type=base.primitive_type,
        shape_exponents=col(base.shape_exponents))


def remap_pose_data(data: PoseData, rigged, base: BoneLocalEllipsoids) -> PoseData:
    """*data* for another primitive set of the same rig: new pose maps, the same (shared) samples."""
    transform = RigWorldTransform(rigged.skeleton, base)
    maps = [transform.pose_map(pose) for pose in data.poses]

    def t(values):
        return data.features.new_tensor(np.asarray(values, np.float32))

    out = PoseData(data.features, t([m[0] for m in maps]), t([m[1] for m in maps]), t([m[2] for m in maps]),
                   data.points, data.targets, poses=list(data.poses))
    out.seconds, out.surface, out.keep = data.seconds, data.surface, data.keep
    out.vertices, out.mesh_indices, out.winding = data.vertices, data.mesh_indices, data.winding
    out.mirror = data.mirror
    return out


class _BindPoseRefit(DirectFunctionFit):
    """One set of free deltas shared by every pose of the data: a static refit at the bind pose."""

    def __init__(self, torch, rigged, base, base_pose, *, radii_trust=6.0, device="cuda", fast=True, free=None):
        super().__init__(torch, rigged, base, base_pose, radii_trust=radii_trust, device=device, fast=fast)
        # Every primitive may change, whichever joints drive it (or only the *free* ones).
        mask = np.repeat(self.active[None], base.num_ellipsoids, 0)
        if free is not None:
            mask[~np.isin(np.arange(base.num_ellipsoids), np.asarray(free, np.int64))] = False
        self._out_mask = torch.tensor(mask, dtype=torch.float32, device=device)
        self.free = torch.zeros((base.num_ellipsoids, OUTPUTS), device=device, requires_grad=True)

    def parameters(self, fit_bias=False) -> list:
        return [self.free]

    def deltas(self, features, W=None, bias=None):
        raw = self.free[None].expand(features.shape[0], -1, -1) * self._out_mask[None]
        t = self.log_trust
        return self.torch.cat([raw[..., :3], raw[..., 3:6].clamp(-t, t), raw[..., 6:]], -1)

    def baked(self) -> BoneLocalEllipsoids:
        """The base with the deltas applied (bone-local parameters)."""
        torch, base = self.torch, self.base
        with torch.no_grad():
            d = self.deltas(self.free[:1])[0]
            centers = self._base_c + d[:, 0:3] * self._size[:, None]
            radii = (self._base_logr + d[:, 3:6]).exp()
            q = quat_mul(torch, self._base_q, rot_exp(torch, d[:, 6:9]))
            q = q / q.norm(dim=-1, keepdim=True)
            exponents = (self._base_loge + d[:, 9:11]).clamp(LOG_EPS_LO, LOG_EPS_HI).exp()
        return BoneLocalEllipsoids(
            local_centers=centers.cpu().numpy().astype(np.float32),
            local_radii=radii.cpu().numpy().astype(np.float32),
            local_rotations=q.cpu().numpy().astype(np.float32),
            bone_assignments=base.bone_assignments, attachment_joints=base.attachment_joints,
            attachment_weights=base.attachment_weights, primitive_type=base.primitive_type,
            shape_exponents=(None if base.shape_exponents is None
                             else np.clip(exponents.cpu().numpy(), EPS_MIN, EPS_MAX).astype(np.float32)))


def refit_bind_pose(torch, rigged, base: BoneLocalEllipsoids, base_pose, *, scale, device="cuda", fast=True,
                    steps=REFIT_STEPS, samples=REFIT_SAMPLES, sets=REFIT_SETS, radii_trust=6.0,
                    skip_buried=True, seed=21, should_stop=None, thin=None, free=None,
                    mirror=None) -> BoneLocalEllipsoids:
    """*base* refitted to the skinned mesh at the bind pose (all parameters, dense samples).

    Used after ``split_primitives``.  The same geometry loss as the direct
    fit on ``sets`` independent sample sets of the bind pose; on the T-Pose
    rig it also lowered the bind error of an unsplit base (0.0459 -> 0.0414 %
    of height on fresh samples).  ``free`` (indices): only these primitives
    change; the others keep the base fit.  ``thin``: see ``ThinSampling``.
    ``mirror`` (``mirror_tie.MirrorPairs`` of *base*): half of the sample
    sets are the mirror images of the other half, so twins see mirrored
    samples, and the result is made exactly mirror-symmetric
    (``mirror_tie.symmetrize``; fixed primitives keep their values).
    """
    data = build_pose_data(torch, rigged, base, base_pose,
                           [base_pose] * (max(1, int(sets) // 2) if mirror is not None else int(sets)),
                           device=device, surface=samples, near=samples, wide=samples, scale=scale, seed=seed,
                           skip_buried=skip_buried, log=None, should_stop=should_stop, fast=fast, thin=thin)
    if mirror is not None:
        data = _with_mirrored_samples(torch, data, mirror)
    fit = _BindPoseRefit(torch, rigged, base, base_pose, radii_trust=radii_trust, device=device, fast=fast,
                         free=free)
    fit.refresh_candidates(data, k=24)
    optimizer = torch.optim.Adam([fit.free], lr=3e-3)
    idx = torch.arange(len(data), device=device)
    for step in range(int(steps)):
        if should_stop is not None and should_stop():
            raise DirectFitCanceled("stopped while refitting the bind pose")
        geometry, _, log_r = fit.geometry(data, idx, scale)
        loss = geometry + fit.regularizer(log_r, ridge=0.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 200 == 0 and step + 1 < steps:
            fit.refresh_candidates(data, k=24)
    if mirror is None:
        return fit.baked()
    from mirror_tie import symmetrize
    fixed = None if free is None else np.setdiff1d(np.arange(base.num_ellipsoids), np.asarray(free, np.int64))
    return symmetrize(rigged, fit.baked(), base_pose, mirror, fixed=fixed)


def _with_mirrored_samples(torch, data: PoseData, mirror) -> PoseData:
    """*data* (static sample sets of one symmetric pose) plus the mirror image of every set.

    The skinned mesh is mirror-symmetric there, so a reflected sample keeps its target SDF.
    """
    reflect = torch.as_tensor(mirror.reflect, dtype=data.points.dtype, device=data.points.device)
    shift = torch.as_tensor(mirror.shift, dtype=data.points.dtype, device=data.points.device)
    twice = lambda a: None if a is None else torch.cat([a, a], 0)   # noqa: E731
    out = PoseData(twice(data.features), twice(data.linear), twice(data.offset), twice(data.prefix),
                   torch.cat([data.points, data.points * reflect + shift], 0), twice(data.targets),
                   poses=list(data.poses) * 2)
    out.seconds, out.surface, out.keep = data.seconds, data.surface, twice(data.keep)
    return out


# ── app worker ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DirectFitSettings:
    """Settings of one direct fit (rig panel + persisted pose-fit settings)."""
    poses: int = 1000
    steps: int = 6000          # the maximum with auto-stop (most fits stop at ~3000-3600)
    coverage: float = 0.9
    batch: int = 8
    lr: float = 3e-3
    ridge: float = 1e-4
    samples_per_kind: int = 6000
    seed: int = 100
    optimize_centers: bool = True
    optimize_radii: bool = True
    optimize_rotations: bool = True
    optimize_exponents: bool = True
    radii_trust: float = 6.0
    # Validation cadence: also the live error readout and the checkpoint choice
    # (30 validation poses forward only, a few percent of the training time).
    eval_every: int = 50
    # Function form: 0 = quaternion polynomial, > 0 = neural (tanh units per primitive).
    # Neural measured ~8 % lower error on random poses (T-Pose, 2026-11-26).
    hidden: int = 32
    # Auto-stop: constant learning rate until the best validation loss fell by
    # less than stop_gain (relative) over stop_window steps, then it decays
    # over stop_tail steps and the fit ends.  ``steps`` is the maximum.
    auto_stop: bool = True
    # Ignore samples of skin that skinning pushed inside another body part.
    ignore_buried: bool = True
    # GPU fast path (fused Warp kernels, CUDA graph, batched sampling); same
    # quality, a whole fit ~10× faster on the T-Pose rig (2026-11-27).
    fast: bool = True
    # Motion-aware split: halve the primitives with the most error in motion
    # (at most SPLIT_SHARE of the base), refit the bind pose, then fit the
    # joint functions of the larger base.  0 = off.
    split: int = 40
    stop_window: int = 500
    stop_gain: float = 0.01
    stop_tail: int = 500
    # Weight of the motion penalty (size-scaled surface motion of every primitive,
    # ``DirectFunctionFit.motion_penalty``); 0 = off.  ``motion_hidden`` applies it
    # only as far as a primitive is hidden in the training samples.
    motion: float = 0.0
    motion_hidden: bool = True
    # Thickness-adaptive training samples (``ThinSampling``; the validation
    # stays area-uniform): faces drawn by area × thickness^-thin_power, offset
    # spreads at most thin_near / thin_wide × the local thickness.  0 = off.
    # Off by default (SMPL-X 2026-12-08, with refit_split_only): no gain on
    # fresh poses; power 0.5-1 helps the fingers but costs the head 25-65 %.
    thin_power: float = 0.0
    thin_near: float = 0.0
    thin_wide: float = 0.0
    # Bind refit of the motion split: only the halved primitives change, the
    # others keep the base fit.  An all-free refit made finger SQs long and
    # pointy where its samples barely reach (SMPL-X 2026-12-08: finger tips
    # 0.8 % of height out of the skin -> 0.07 %, pointy SQs 32 -> 20, fresh
    # poses -1.5 %).
    refit_split_only: bool = True
    # Mirror tie (``mirror_tie``) on a mirror-symmetric mesh: half of the training
    # poses are the mirror images of the other half, the bind refit of the motion
    # split keeps twins exact mirror images, and ``mirror_penalty`` (this weight)
    # ties the twins' joint functions.  0 = twins independent (scripts; the app's
    # default ``direct_fit_mirror`` is 1, fits before 2026-12-14 had none).
    mirror_weight: float = 0.0
    # Tip samples (``DirectFunctionFit.mine_tips``): every ``tip_every`` steps the
    # ``tip_slots`` deepest axis-end probes per pose more than ``tip_tolerance`` ×
    # scale outside the skin are kept with their primitive; each pays its height
    # above the skin beyond the tolerance, squared, with weight ``tip_weight``.
    # 0 = off (scripts; the app sets 1).  Fixed-point version, T-Pose rig with
    # exponent_trust 1.25, 3 seeds: worst protrusion per pose 26 -> 24 mm, max 54 ->
    # 46 mm, poses with an end > 40 mm out 10 -> 4 %, error unchanged; training ~+17 s.
    # Probes that move with the primitive (2026-12-14): see the module notes; every
    # 500 instead of 250 steps measured the same on four bodies at half the mining
    # time (mining ~1-2 s per round for 200-240 SQ and 1000 poses).
    tip_weight: float = 0.0
    tip_every: int = 500
    tip_slots: int = 1024
    tip_tolerance: float = 1.0
    # Pose deltas of the exponents within ×/÷ exponent_trust; <= 1 = free (only the
    # global ε range).  T-Pose rig, 3 seeds (2026-12-14): free 0.0721 % of height,
    # worst protrusion per pose 40 mm; 1.25: 0.0646 %, 26 mm; frozen: 0.0672 %, 23 mm.
    # Off here so the paper scripts stay as they were; the app sets 1.25.
    exponent_trust: float = 0.0
    # Base layout before the joint functions (``multi_pose_base``): "bind" = the base as fitted;
    # "multi_pose" = remove unused primitives and halve the worst in three rounds fitted on the
    # bind pose and random poses at once, learn which bones each primitive follows, then refit
    # the shapes at the bind pose; "multi_pose_shape" = the same with the shapes kept fitted to
    # all poses (75 % bind weight), best when the primitives are used without joint functions.
    # T-Pose rig, 3 seeds (2026-12-15): random poses -12 %, clips -12 %, bind -20 % ("multi_pose");
    # same primitive count, ~20 s more.
    base_method: str = "bind"

    @property
    def thin(self) -> bool:
        return self.thin_power > 0 or self.thin_near > 0 or self.thin_wide > 0

    def __post_init__(self):
        if not 1 <= int(self.poses) <= 100000 or not 1 <= int(self.steps) <= 1000000:
            raise ValueError("Direct fit needs at least one pose and one step")
        if int(self.eval_every) < 1:
            raise ValueError("Validate at least every step count of one")
        if not 0 <= int(self.hidden) <= 1024:
            raise ValueError("Hidden units must be between 0 (polynomial) and 1024")
        if int(self.stop_window) < 1 or int(self.stop_tail) < 0 or not 0 <= float(self.stop_gain) < 1:
            raise ValueError("Auto-stop needs a window of at least one step and a gain below 100 %")
        if not 0.05 <= float(self.coverage) <= 1.0:
            raise ValueError("Range coverage must be between 5% and 100%")
        if not float(self.radii_trust) > 1.0:
            raise ValueError("The radius trust factor must be above 1")
        if not 0 <= int(self.split) <= 5000:
            raise ValueError("The motion split must add between 0 and 5000 primitives")
        if not 0 <= float(self.motion) < 1e3:
            raise ValueError("The motion penalty must be between 0 and 1000")
        if not 0 <= float(self.mirror_weight) < 1e3:
            raise ValueError("The mirror tie must be between 0 and 1000")
        if not 0 <= float(self.tip_weight) < 1e3 or int(self.tip_every) < 1 or int(self.tip_slots) < 1 \
                or float(self.tip_tolerance) < 0:
            raise ValueError("Tip samples need a weight between 0 and 1000, a positive cadence and slot count")
        if float(self.exponent_trust) < 0:
            raise ValueError("The exponent trust factor must not be negative (0 or 1 = free)")
        if not 0 <= float(self.thin_power) <= 2 or float(self.thin_near) < 0 or float(self.thin_wide) < 0:
            raise ValueError("Thin sampling needs a power between 0 and 2 and non-negative offset shares")
        from multi_pose_base import BASE_METHODS
        if self.base_method not in BASE_METHODS:
            raise ValueError(f"Unknown base layout {self.base_method!r} (one of {', '.join(BASE_METHODS)})")


class DirectFunctionWorker(QtCore.QThread):
    """Fit the joint functions directly in a background thread.

    ``progress(done, total, message)`` reports sampling (first 10 %) and
    training; ``metrics(DirectFitReport)`` the live errors (step 0 = no
    morph, then every validation and about 100 training reports);
    ``failed(message)`` reports errors; ``QThread.finished`` ends every run.
    On success ``result`` is the ``JointFunctionModel`` and ``library`` the
    morph library it belongs to: the given one when it shares the base (its
    keys stay available for comparison), else a key-less one.

    With a motion split (``settings.split``) the run fits the given base
    first, halves the primitives with the most error in motion, refits the
    bind pose and fits again: ``base`` is then the new, larger base
    (``base.motion_split_source`` is the given one, so a rerun starts from it
    again) and ``split_indices`` the halved primitives of the given base.
    The live metrics follow the final fit only.
    """

    progress = QtCore.Signal(int, int, str)
    metrics = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    TOTAL = 1000

    def __init__(self, *, rigged_mesh, base: BoneLocalEllipsoids, base_pose: Pose | None,
                 settings: DirectFitSettings | None = None, library: PoseCorrectiveLibrary | None = None,
                 device: str | None = None, parent=None):
        super().__init__(parent)
        self._rigged = rigged_mesh
        self._base = base
        self._base_pose = base_pose if base_pose is not None else Pose.t_pose()
        self.settings = settings or DirectFitSettings()
        self._library = library
        self._device = device or "cuda"
        self._stop = False
        self.stop_reason: str | None = None
        self.result = None
        self.library: PoseCorrectiveLibrary | None = None
        self.start_loss = self.best_loss = None
        # Validation errors without morph, of the last validated and of the kept coefficients.
        self.start_stats = self.latest_stats = self.best_stats = None
        self.height = body_height(rigged_mesh.vertices)
        self.pose_count = 0
        self.seconds = 0.0
        self.steps_done = 0
        self.plateau_step: int | None = None
        self.source_base = base
        self.base = base                      # the fitted base (a new one after a motion split)
        self.split_indices = np.zeros(0, np.int64)
        self.multi_pose_info: dict | None = None   # ``multi_pose_base.fit_multi_pose_base`` info of this run
        self._thin: ThinSampling | None = None
        self._mirror_plane = None             # (axis, coord) when the mirror tie is on
        self.mirror_pairs = None              # mirror_tie.MirrorPairs of the fitted base

    def _pairs(self, base):
        """Twins of *base* for the mirror tie (None: tie off or no symmetry)."""
        if self._mirror_plane is None:
            return None
        from mirror_tie import find_pairs
        return find_pairs(self._rigged, base, self._base_pose, plane=self._mirror_plane)

    def request_stop(self, reason: str | None = None) -> None:
        self._stop = True
        if self.stop_reason is None:
            self.stop_reason = reason or "request_stop called"

    def _stopped(self) -> bool:
        return self._stop

    def run(self) -> None:
        try:
            self._run()
        except DirectFitCanceled:
            self.result = None
        except Exception as exc:  # noqa: BLE001 - reported to the GUI
            import traceback
            traceback.print_exc()
            self.result = None
            self.failed.emit(str(exc) or exc.__class__.__name__)

    def summary(self) -> str:
        if self.result is None or not self.start_loss:
            return ""
        steps = self.steps_done or self.settings.steps
        kept = self.report(steps, steps, latest=self.best_stats)
        if kept.change is not None:
            quality = (f"validation error {kept.percent(kept.latest.mean):.3f} % of height "
                       f"({_signed_percent(kept.change)} vs. no morph, "
                       f"{kept.better}/{kept.poses} poses better)")
        else:
            gain = 100.0 * (1.0 - float(self.best_loss) / float(self.start_loss))
            quality = f"validation error {gain:.0f} % below no morph"
        form = (f"neural joint functions ({self.result.hidden_units} units)" if self.result.hidden_units
                else "polynomial joint functions")
        stopped = (f" (auto-stop: plateau at {self.plateau_step:,})" if self.plateau_step is not None else "")
        split = (f" · motion split: {len(self.split_indices)} primitives halved "
                 f"({self.source_base.num_ellipsoids} → {self.base.num_ellipsoids})" if len(self.split_indices) else "")
        layout = ""
        if self.multi_pose_info is not None:
            name = "multi-pose shape" if self.settings.base_method == "multi_pose_shape" else "multi-pose"
            layout = (f" · {name} base layout ({len(self.multi_pose_info.get('rounds', [])) - 1} rounds, "
                      f"{self.multi_pose_info.get('seconds', 0):.0f} s)")
        return (f"direct fit of {form} on {self.pose_count} random poses · {steps:,} steps{stopped} · "
                f"{quality} · {self.result.coefficient_count:,} coefficients{layout}{split} · {self.seconds:.0f} s")

    def report(self, step: int, total: int, *, latest: ValidationStats | None = None,
               **fields) -> DirectFitReport:
        """A ``DirectFitReport`` of the current state (*latest* defaults to the last validation)."""
        latest = latest or self.latest_stats or self.start_stats
        return DirectFitReport(int(step), int(total), self.start_stats, latest, height=self.height, **fields)

    def _new_fit(self, torch, base, device) -> DirectFunctionFit:
        s = self.settings
        return DirectFunctionFit(torch, self._rigged, base, self._base_pose, optimize_centers=s.optimize_centers,
                                 optimize_radii=s.optimize_radii, optimize_rotations=s.optimize_rotations,
                                 optimize_exponents=s.optimize_exponents, radii_trust=s.radii_trust,
                                 hidden=s.hidden, init_seed=s.seed, device=device, fast=s.fast,
                                 exponent_trust=s.exponent_trust)

    def _train(self, fit, data, validation, scale, **callbacks) -> float:
        s = self.settings
        return fit.train(data, validation=validation, scale=scale, steps=s.steps, batch=s.batch, lr=s.lr,
                         ridge=s.ridge, eval_every=s.eval_every, log=None, should_stop=self._stopped,
                         stop_window=s.stop_window if s.auto_stop else 0, stop_gain=s.stop_gain,
                         stop_tail=s.stop_tail, motion=s.motion, motion_hidden=s.motion_hidden,
                         tip_weight=s.tip_weight, tip_every=s.tip_every, tip_slots=s.tip_slots,
                         tip_tolerance=s.tip_tolerance, **callbacks)

    def _multi_pose_base(self, torch, base, device, first, last):
        """*base* with the multi-pose layout of ``settings.base_method`` (progress *first* .. *last*)."""
        import multi_pose_base as mpb
        s = self.settings
        settings = mpb.preset(s.base_method, coverage=s.coverage, fast=s.fast, radii_trust=s.radii_trust,
                              seed=31 + s.seed - 100)
        span = last - first

        def progress(done, total, message):
            self.progress.emit(first + int(span * done / max(1, total)), self.TOTAL, message)

        result, info = mpb.fit_multi_pose_base(torch, self._rigged, base, self._base_pose, settings,
                                               device=device, log=None, plane=self._mirror_plane,
                                               progress=progress, should_stop=self._stopped)
        self.multi_pose_info = info
        return result

    def _motion_split(self, torch, base, data, validation, scale, device, count, first, last):
        """Fit *base*, halve its ``count`` primitives with the most error in motion, refit the bind pose.

        Progress runs from *first* to *last*.  Returns the new base.
        """
        rigged, base_pose, s = self._rigged, self._base_pose, self.settings
        fit = self._new_fit(torch, base, device)
        self.progress.emit(first, self.TOTAL, "Motion split: joint functions of the unsplit base…")
        fit.refresh_candidates(data)
        fit.refresh_candidates(validation)
        span = int(.9 * (last - first))

        def training(step, total, _train):
            self.progress.emit(first + int(span * step / max(1, total)), self.TOTAL,
                               f"Motion split · unsplit base · step {step:,}/{total:,}")

        self._train(fit, data, validation, scale, progress=training)
        probe = np.arange(1, min(len(data), 1 + SPLIT_PROBE_POSES))     # pose 0 is the bind pose
        mass = primitive_error_mass(fit, data, probe if len(probe) else np.arange(len(data)))
        del fit
        pairs = self._pairs(base)
        chosen = choose_split(mass, pairs.partners() if pairs is not None
                              else mirror_partners(rigged, base, base_pose), count)
        self.progress.emit(first + span, self.TOTAL,
                           f"Motion split: halving {len(chosen)} primitives, refitting the bind pose…")
        split = split_primitives(base, chosen)
        if len(chosen):
            halves = np.r_[chosen, np.arange(base.num_ellipsoids, split.num_ellipsoids)]
            split = refit_bind_pose(torch, rigged, split, base_pose, scale=scale, device=device, fast=s.fast,
                                    radii_trust=s.radii_trust, skip_buried=s.ignore_buried,
                                    should_stop=self._stopped, thin=self._thin,
                                    free=halves if s.refit_split_only else None, mirror=self._pairs(split))
        self.split_indices = chosen
        return split

    def _run(self) -> None:
        import torch
        started = time.perf_counter()
        device = self._device
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        s = self.settings
        rigged, base, base_pose = self._rigged, self._base, self._base_pose
        skeleton = rigged.skeleton
        poses = training_pose_set(skeleton, s.poses, coverage=s.coverage, seed=s.seed, base_pose=base_pose)
        mirror_index = None
        if s.mirror_weight > 0:
            import mirror_tie
            plane = mirror_tie.mirror_plane(rigged, base_pose)
            mirrored = mirror_tie.mirrored_pose_set(skeleton, poses, plane) if plane is not None else None
            if mirrored is not None:
                self._mirror_plane = plane
                poses, mirror_index = mirrored
        validation_poses = random_multi_axis_poses(skeleton, VALIDATION_POSES, move_probability=1.0,
                                                   coverage=s.coverage, seed=s.seed + 455)
        scale = default_scale(rigged.vertices)
        n = int(s.samples_per_kind)
        sampled = len(poses) + len(validation_poses)
        share = self.TOTAL // 10

        def sampling(offset):
            def report(k, _total):
                done = offset + k
                if done % 10 == 0:
                    self.progress.emit(int(share * done / sampled), self.TOTAL,
                                       f"Sampling the skinned mesh: pose {done}/{sampled}")
            return report

        self._thin = (ThinSampling.from_mesh(rigged.vertices, rigged.faces, power=s.thin_power, near=s.thin_near,
                                             wide=s.thin_wide, device=device, winding_sign=s.ignore_buried)
                      if s.thin else None)
        # The samples do not depend on the primitives: a motion split reuses them.
        data = build_pose_data(torch, rigged, base, base_pose, poses, device=device, surface=n, near=n,
                               wide=n, scale=scale, seed=1, skip_buried=s.ignore_buried, log=None,
                               should_stop=self._stopped, progress=sampling(0), fast=s.fast, thin=self._thin,
                               keep_vertices=s.tip_weight > 0)
        validation = build_pose_data(torch, rigged, base, base_pose, validation_poses, device=device,
                                     surface=n, near=n, wide=n, scale=scale, seed=2,
                                     skip_buried=s.ignore_buried, log=None, should_stop=self._stopped,
                                     progress=sampling(len(poses)), fast=s.fast)
        if mirror_index is not None:
            data.mirror = torch.as_tensor(mirror_index, dtype=torch.long, device=data.features.device)
        train_from = share
        if s.base_method != "bind":
            # The layout changes, not the samples: the pose data is remapped.
            train_from = share + self.TOTAL // 5
            base = self._multi_pose_base(torch, base, device, share, train_from)
            data, validation = remap_pose_data(data, rigged, base), remap_pose_data(validation, rigged, base)
        count = split_count(s.split, base.num_ellipsoids)
        if count:
            first, train_from = train_from, max(self.TOTAL // 2, train_from + self.TOTAL // 5)
            split = self._motion_split(torch, base, data, validation, scale, device, count, first, train_from)
            if split is not base:
                base = split
                data, validation = remap_pose_data(data, rigged, base), remap_pose_data(validation, rigged, base)
        if base is not self._base:
            # A rerun starts again from the given base (no second split or multi-pose layout).
            base.motion_split_source = self._base
        self.base = base
        fit = self._new_fit(torch, base, device)
        self.mirror_pairs = self._pairs(base)
        fit.set_mirror(self.mirror_pairs, s.mirror_weight)
        self.progress.emit(train_from, self.TOTAL, "Finding the nearby primitives of every sample…")
        fit.refresh_candidates(data)
        fit.refresh_candidates(validation)
        if self._stop:
            raise DirectFitCanceled("stopped before training")
        self.start_stats = fit.validation_stats(validation, scale)
        self.start_loss = self.start_stats.loss
        self.metrics.emit(self.report(0, s.steps, validated=True))
        training_started = time.perf_counter()

        def rate(step):
            elapsed = time.perf_counter() - training_started
            return step / elapsed if step and elapsed > 0 else 0.0

        def evaluated(step, stats, improved):
            self.latest_stats = stats
            if improved:
                self.best_stats = stats
            self.metrics.emit(self.report(step, fit.planned_steps, validated=True, rate=rate(step),
                                          plateau=fit.plateau_step))

        def training(step, total, train):
            report = self.report(step, total, train_loss=train.loss, train_surface=train.surface,
                                 rate=rate(step), plateau=fit.plateau_step)
            self.progress.emit(train_from + int((self.TOTAL - train_from) * step / max(1, total)), self.TOTAL,
                               report.short_text())
            self.metrics.emit(report)

        self.best_loss = self._train(fit, data, validation, scale, progress=training, evaluated=evaluated)
        self.steps_done, self.plateau_step = fit.planned_steps, fit.plateau_step
        model = fit.to_model(data)
        library = self._library
        if library is None or library.base is not base:
            library = PoseCorrectiveLibrary(base=base, keys=[], base_pose=base_pose)
        model.library = library
        self.pose_count = len(poses)
        self.seconds = time.perf_counter() - started
        self.result, self.library = model, library
