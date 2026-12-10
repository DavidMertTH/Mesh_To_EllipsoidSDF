"""bone_motion.py — motion consistency for the bone-aware base fit.

A fitted primitive is later driven rigidly by its bones: its centre follows a
skin blend of up to four attachment bones and its orientation the matching
blended rotation (see :class:`bone_ellipsoid_mapper.BoneEllipsoidMapper`).
The mesh, however, deforms per vertex with its own skin weights.  Wherever a
primitive covers skin that follows *other* bones — the upper-arm half of a
cigar centred on the elbow, a thigh primitive reaching above the hip pivot —
its surface drifts away from the mesh as soon as the joint bends and the
primitive pokes out.

For points ``x`` on each primitive's own surface (26 probes) and a fixed set
of test poses inside the joint limits, two drift measures are available:

``"surface"`` (default)
    ``rigid(x)`` = the probe carried by the primitive's attachment motion,
    compared with the *posed skin surface* (the LBS mesh of that test pose;
    its signed distance is interpolated from sparse bricks cached once per
    rig, :class:`PosedSkinGrid`, with BVH queries only for points far
    outside them).  Only what changes the shape counts:

    * poke-out: ``sd_pose(rigid(x)) - max(sd_base(x), 0)`` beyond the
      tolerance.  A probe buried ``d`` deep in the body (an end tucked into
      the neighbouring limb, the core of a joint overlap) may move ``d``
      before it shows, so overlaps that keep the base fit smooth stay free.
    * retreat: ``min(sd_base(x), 0) - sd_pose(rigid(x))`` beyond the
      tolerance, only for probes on the visible surface (fading out over
      ``visible_band`` below it) — a surface that sinks into the skin leaves
      a gap; a buried one sinking deeper does not matter.

    Sliding along the skin is free (a round end turning about its joint).
    Inside the tape the posed distance is linearised by the tangent plane
    found at refresh time, which is exact at the current parameters.

``"material"`` (previous behaviour)
    ``|rigid(x) - skin(x)|`` with ``skin(x)`` the same point skinned with the
    mesh weights found at the nearest surface point: every probe, buried or
    not, counts with its full material displacement.

The excess beyond a tolerance is penalised in the base fit (differentiable
through the primitive parameters), and primitives that straddle a mobile
joint can be split at that joint during maintenance.

Coordinates: everything is expressed in the *fit frame* — the frame of the
SDF the base fit runs on (rig space in the base pose, plus the optional
display rotation about the bind-pose pivot).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import os
from pathlib import Path

import numpy as np
import warp as wp

from bone_ellipsoid_mapper import _attachment_from_scores
from joint_dof import joint_rotation_frames
from joint_pose import _rotation
from skeleton import Pose, Skeleton
from skinning import deform_mesh

SKIN_SLOTS = 12          # 3 triangle corners x 4 skin influences
ATTACH_SLOTS = 4         # same influence count as the runtime mapper
# Refreshes between two queries of the posed tangent planes (DPC_SURFACE_EVERY).
SURFACE_EVERY = 4
MEASURE_SURFACE = "surface"
MEASURE_MATERIAL = "material"
MEASURES = (MEASURE_SURFACE, MEASURE_MATERIAL)


# ── Surface probe directions ────────────────────────────────────────────────

def _probe_directions() -> np.ndarray:
    """6 axis tips, 12 edge midpoints and 8 corners of the unit cube (26)."""
    dirs = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            d = np.zeros(3); d[axis] = sign
            dirs.append(d)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for sa in (1.0, -1.0):
            for sb in (1.0, -1.0):
                d = np.zeros(3); d[a] = sa; d[b] = sb
                dirs.append(d)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                dirs.append(np.array([sx, sy, sz]))
    dirs = np.asarray(dirs, dtype=np.float64)
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


PROBE_DIRECTIONS = _probe_directions()


def _direction_params(dirs: np.ndarray) -> np.ndarray:
    """(cos eta, sin eta, cos omega, sin omega) of the superquadric map.

    Matches :func:`superquadric_geometry.surface_points`, so a probe is the
    same material point for every exponent and radius.
    """
    d = np.asarray(dirs, dtype=np.float64)
    eta = np.arcsin(np.clip(d[:, 2], -1.0, 1.0))
    omega = np.arctan2(d[:, 1], d[:, 0])
    out = np.stack([np.cos(eta), np.sin(eta), np.cos(omega), np.sin(omega)], axis=1)
    out[np.abs(out) < 1.0e-9] = 0.0
    return out.astype(np.float32)


# ── Rig data in the fit frame ───────────────────────────────────────────────

@dataclass
class RigMotionData:
    """Everything the fit needs to know about how the rig moves.

    ``pose_matrices[p, b]`` maps a fit-frame point in the base pose to its
    position in test pose ``p`` when it follows bone ``b`` rigidly;
    ``pose_quats[p, b]`` is the rotation of that map (x, y, z, w).
    """

    vertices: np.ndarray            # (V, 3) fit frame, base pose
    faces: np.ndarray               # (F, 3)
    skin_joints: np.ndarray         # (V, 4)
    skin_weights: np.ndarray        # (V, 4)
    pose_matrices: np.ndarray       # (P, B, 4, 4)
    pose_quats: np.ndarray          # (P, B, 4)
    joint_positions: np.ndarray     # (B, 3) fit frame, base pose
    parent_indices: np.ndarray      # (B,)
    joint_mobile: np.ndarray        # (B,) bool — joint rotates against its parent
    bone_centers: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float32))

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32).reshape(-1, 3)
        self.skin_joints, self.skin_weights = _four_influences(
            self.skin_joints, self.skin_weights, len(self.vertices))
        self.pose_matrices = np.ascontiguousarray(self.pose_matrices, dtype=np.float32)
        self.pose_quats = np.ascontiguousarray(self.pose_quats, dtype=np.float32)
        if self.pose_matrices.ndim != 4 or self.pose_matrices.shape[2:] != (4, 4):
            raise ValueError("pose_matrices must have shape (P, B, 4, 4)")
        if self.pose_quats.shape != self.pose_matrices.shape[:2] + (4,):
            raise ValueError("pose_quats must have shape (P, B, 4)")
        self.joint_positions = np.ascontiguousarray(
            self.joint_positions, dtype=np.float32).reshape(-1, 3)
        self.parent_indices = np.asarray(self.parent_indices, dtype=np.int32).reshape(-1)
        self.joint_mobile = np.asarray(self.joint_mobile, dtype=bool).reshape(-1)
        self.bone_centers = np.ascontiguousarray(self.bone_centers, dtype=np.float32).reshape(-1, 3)
        b = self.num_bones
        if (len(self.joint_positions) != b or len(self.parent_indices) != b
                or len(self.joint_mobile) != b):
            raise ValueError("joint arrays must match the pose bone count")
        if len(self.faces) == 0 or len(self.vertices) == 0:
            raise ValueError("bone motion needs a mesh")
        if self.skin_joints.max(initial=0) >= b or self.skin_joints.min(initial=0) < 0:
            raise ValueError("skin joint index outside the skeleton")

    def transformed(self, center, scale: float) -> "RigMotionData":
        """The same rig in a frame ``x' = (x - center) * scale`` (a detail zone's).

        Points and joints map directly; each rigid pose motion ``M`` becomes
        ``S M S^-1``: same rotation, translation scaled and re-centred.
        """
        c = np.asarray(center, dtype=np.float64).reshape(3)
        s = float(scale)
        mats = np.array(self.pose_matrices, dtype=np.float64, copy=True)
        rot = mats[..., :3, :3]
        t = mats[..., :3, 3]
        mats[..., :3, 3] = s * (np.einsum("pbij,j->pbi", rot, c) + t - c)
        return RigMotionData(
            vertices=(self.vertices.astype(np.float64) - c) * s, faces=self.faces,
            skin_joints=self.skin_joints, skin_weights=self.skin_weights,
            pose_matrices=mats, pose_quats=self.pose_quats,
            joint_positions=(self.joint_positions.astype(np.float64) - c) * s,
            parent_indices=self.parent_indices, joint_mobile=self.joint_mobile,
            bone_centers=(self.bone_centers.astype(np.float64) - c) * s
            if len(self.bone_centers) else self.bone_centers)

    _ARRAYS = ("vertices", "faces", "skin_joints", "skin_weights", "pose_matrices",
               "pose_quats", "joint_positions", "parent_indices", "joint_mobile", "bone_centers")

    def to_arrays(self, prefix: str = "motion_") -> dict:
        """Plain arrays for an ``np.savez`` job file (see :meth:`from_arrays`)."""
        return {prefix + name: np.asarray(getattr(self, name)) for name in self._ARRAYS}

    @classmethod
    def from_arrays(cls, archive, prefix: str = "motion_") -> "RigMotionData | None":
        """Inverse of :meth:`to_arrays`; ``None`` when the archive holds no rig motion."""
        keys = getattr(archive, "files", archive)
        if prefix + "pose_matrices" not in keys:
            return None
        return cls(**{name: np.asarray(archive[prefix + name]) for name in cls._ARRAYS})

    def posed_vertices(self, pose: int) -> np.ndarray:
        """The mesh skinned into test pose ``pose`` (fit frame), (V, 3)."""
        m = self.pose_matrices[int(pose)].astype(np.float64)[self.skin_joints]   # (V, 4, 4, 4)
        v = self.vertices.astype(np.float64)
        moved = np.einsum("vkij,vj->vki", m[..., :3, :3], v) + m[..., :3, 3]
        return np.einsum("vk,vki->vi", self.skin_weights.astype(np.float64),
                         moved).astype(np.float32)

    @property
    def num_poses(self) -> int:
        return int(self.pose_matrices.shape[0])

    @property
    def num_bones(self) -> int:
        return int(self.pose_matrices.shape[1])


def _four_influences(joints, weights, count):
    """Pad / trim per-vertex influences to exactly four, renormalised."""
    j = np.asarray(joints, dtype=np.int64).reshape(count, -1)
    w = np.asarray(weights, dtype=np.float64).reshape(count, -1)
    if j.shape != w.shape:
        raise ValueError("skin joints and weights must have equal shape")
    if j.shape[1] > ATTACH_SLOTS:
        order = np.argsort(-w, axis=1)[:, :ATTACH_SLOTS]
        j = np.take_along_axis(j, order, axis=1)
        w = np.take_along_axis(w, order, axis=1)
    elif j.shape[1] < ATTACH_SLOTS:
        pad = ATTACH_SLOTS - j.shape[1]
        j = np.concatenate([j, np.zeros((count, pad), np.int64)], axis=1)
        w = np.concatenate([w, np.zeros((count, pad))], axis=1)
    w = np.maximum(w, 0.0)
    s = w.sum(axis=1, keepdims=True)
    w = np.where(s > 1.0e-12, w / np.maximum(s, 1.0e-12), 0.0)
    w[s[:, 0] <= 1.0e-12, 0] = 1.0
    return (np.ascontiguousarray(j, dtype=np.int32),
            np.ascontiguousarray(w, dtype=np.float32))


def _matrices_to_quats(m: np.ndarray) -> np.ndarray:
    """Rotation (x, y, z, w) of each 3x3 block, orthonormalised first."""
    a = np.asarray(m, dtype=np.float64).reshape(-1, 3, 3)
    u, _s, vt = np.linalg.svd(a)
    r = u @ vt
    flip = np.linalg.det(r) < 0.0
    if np.any(flip):
        u[flip, :, -1] *= -1.0
        r = u @ vt
    t = np.trace(r, axis1=1, axis2=2)
    q = np.empty((len(r), 4))
    w = np.sqrt(np.maximum(1.0 + t, 0.0)) * 0.5
    big = w > 1.0e-3
    q[big, 3] = w[big]
    q[big, 0] = (r[big, 2, 1] - r[big, 1, 2]) / (4.0 * w[big])
    q[big, 1] = (r[big, 0, 2] - r[big, 2, 0]) / (4.0 * w[big])
    q[big, 2] = (r[big, 1, 0] - r[big, 0, 1]) / (4.0 * w[big])
    for i in np.flatnonzero(~big):
        ri = r[i]
        k = int(np.argmax(np.diag(ri)))
        a1, a2 = (k + 1) % 3, (k + 2) % 3
        s = np.sqrt(max(1.0 + ri[k, k] - ri[a1, a1] - ri[a2, a2], 1.0e-12)) * 2.0
        v = np.zeros(4)
        v[k] = 0.25 * s
        v[a1] = (ri[a1, k] + ri[k, a1]) / s
        v[a2] = (ri[a2, k] + ri[k, a2]) / s
        v[3] = (ri[a2, a1] - ri[a1, a2]) / s
        q[i] = v
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(np.asarray(m).shape[:-2] + (4,)).astype(np.float32)


def sample_rom_poses(skeleton: Skeleton, count: int, *, seed: int = 11,
                     coverage: float = 0.8, fallback_degrees: float = 35.0) -> list[Pose]:
    """Deterministic multi-axis test poses inside the joint limits.

    Every pose moves every limited joint at once (uniform inside
    ``coverage`` x its range), which exercises each joint against its
    neighbours.  Rigs without authored limits fall back to +-``fallback``
    degrees on all axes of every non-root joint.
    """
    count = int(count)
    if count <= 0:
        return []
    rng = np.random.default_rng(int(seed))
    locals_bind = np.asarray([b.local_bind_transform for b in skeleton.bones], dtype=np.float64)
    ref = joint_rotation_frames(locals_bind).astype(np.float64)
    stretch = [ref[i].T @ b.local_bind_transform[:3, :3] for i, b in enumerate(skeleton.bones)]
    limited = [i for i, b in enumerate(skeleton.bones)
               if b.parent_index >= 0 and np.any(b.joint_dof.enabled)]
    cover = float(np.clip(coverage, 0.0, 1.0))
    poses = []
    for k in range(count):
        locs = {}
        for i, bone in enumerate(skeleton.bones):
            if bone.parent_index < 0:
                continue
            if limited:
                dof = bone.joint_dof
                if not np.any(dof.enabled):
                    continue
                lo = np.asarray(dof.minimum, dtype=np.float64)
                hi = np.asarray(dof.maximum, dtype=np.float64)
                angles = np.where(dof.enabled, rng.uniform(lo, hi) * cover, 0.0)
            else:
                angles = rng.uniform(-fallback_degrees, fallback_degrees, 3) * cover
            local = np.asarray(bone.local_bind_transform, dtype=np.float64).copy()
            local[:3, :3] = ref[i] @ _rotation(angles) @ stretch[i]
            locs[i] = local
        poses.append(Pose(name=f"bone-motion test {k}", bone_locals=locs))
    return poses


def rig_joints(skeleton: Skeleton, base_pose: Pose | None = None, *,
               frame_rotation: np.ndarray | None = None,
               frame_pivot: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Joint positions in the fit frame and which joints can move (B, 3), (B,).

    A joint is mobile when its bone has a parent and an enabled degree of
    freedom; rigs without any authored limits count every child joint.
    """
    rot = (np.eye(3) if frame_rotation is None
           else np.asarray(frame_rotation, dtype=np.float64).reshape(3, 3))
    pivot = (np.zeros(3) if frame_pivot is None
             else np.asarray(frame_pivot, dtype=np.float64).reshape(3))
    world = np.asarray(skeleton.compute_world_transforms(base_pose), dtype=np.float64)
    joints = world[:, :3, 3] @ rot.T + (pivot - rot @ pivot)
    any_limits = any(b.parent_index >= 0 and np.any(b.joint_dof.enabled)
                     for b in skeleton.bones)
    mobile = np.array([
        b.parent_index >= 0 and (bool(np.any(b.joint_dof.enabled)) or not any_limits)
        for b in skeleton.bones], dtype=bool)
    return joints, mobile


def build_rig_motion(
    skeleton: Skeleton,
    vertices_bind: np.ndarray,
    faces: np.ndarray,
    skin_joints: np.ndarray,
    skin_weights: np.ndarray,
    base_pose: Pose | None = None,
    *,
    frame_rotation: np.ndarray | None = None,
    frame_pivot: np.ndarray | None = None,
    num_poses: int = 24,
    seed: int = 11,
    coverage: float = 0.8,
) -> RigMotionData:
    """Collect the rig's motion in the fit frame.

    ``frame_rotation`` / ``frame_pivot`` describe the display rotation baked
    into the fit: ``fit = R (rig - pivot) + pivot``.
    """
    num_bones = skeleton.num_bones
    rot = (np.eye(3) if frame_rotation is None
           else np.asarray(frame_rotation, dtype=np.float64).reshape(3, 3))
    pivot = (np.zeros(3) if frame_pivot is None
             else np.asarray(frame_pivot, dtype=np.float64).reshape(3))
    frame = np.eye(4)
    frame[:3, :3] = rot
    frame[:3, 3] = pivot - rot @ pivot
    frame_inv = np.linalg.inv(frame)

    base_skin = np.asarray(skeleton.compute_skin_matrices(base_pose), dtype=np.float64)
    base_vertices = deform_mesh(np.asarray(vertices_bind, dtype=np.float32),
                                skin_joints, skin_weights, base_skin.astype(np.float32))
    vertices = (np.asarray(base_vertices, np.float64) @ rot.T + frame[:3, 3]).astype(np.float32)
    base_inv = np.linalg.inv(base_skin)

    poses = sample_rom_poses(skeleton, num_poses, seed=seed, coverage=coverage)
    if not poses:
        raise ValueError("bone motion needs at least one test pose")
    mats = np.empty((len(poses), num_bones, 4, 4))
    for p, pose in enumerate(poses):
        skin = np.asarray(skeleton.compute_skin_matrices(pose), dtype=np.float64)
        mats[p] = frame[None] @ skin @ base_inv @ frame_inv[None]
    quats = _matrices_to_quats(mats[:, :, :3, :3])

    joints, mobile = rig_joints(skeleton, base_pose, frame_rotation=frame_rotation,
                                frame_pivot=frame_pivot)
    parents = np.array([b.parent_index if b.parent_index is not None else -1
                        for b in skeleton.bones], dtype=np.int32)
    centers = np.array([0.5 * (joints[i] + joints[parents[i]])
                        for i in range(num_bones) if parents[i] >= 0], dtype=np.float32)
    return RigMotionData(
        vertices=vertices, faces=faces, skin_joints=skin_joints,
        skin_weights=skin_weights, pose_matrices=mats, pose_quats=quats,
        joint_positions=joints, parent_indices=parents, joint_mobile=mobile,
        bone_centers=centers.reshape(-1, 3))


def zone_fit_kwargs(kwargs: dict, data: "RigMotionData | None", global_voxel: float,
                    zone_dx: float) -> dict:
    """Make a detail-zone fit bone-aware (in place; returns ``kwargs``).

    ``data`` is already in the zone's normalized frame; ``global_voxel`` is one
    voxel of the main fit's grid in that frame.  The drift tolerance and the
    joint-split threshold are set in main-grid voxels, so they are rescaled to
    the zone grid (``zone_dx``) and keep their physical size.  Only the motion
    term, joint splits and merge vetoes are switched on: per-bone population
    caps need no ``bone_centers_np`` and stay off for the small zone budgets.
    """
    if data is None:
        return kwargs
    ratio = float(global_voxel) / max(float(zone_dx), 1.0e-12)
    kwargs.update(
        bone_aware=True,
        bone_motion_data=data,
        bone_motion_tol_vox=float(kwargs.get("bone_motion_tol_vox", 1.0)) * ratio,
        bone_motion_split_vox=float(kwargs.get("bone_motion_split_vox", 2.0)) * ratio,
    )
    kwargs.pop("bone_centers_np", None)
    kwargs.pop("bone_expected_counts_np", None)
    return kwargs


KNN_K = 20
_vec_knn_f = wp.types.vector(length=KNN_K, dtype=wp.float32)
_vec_knn_i = wp.types.vector(length=KNN_K, dtype=wp.int32)


@wp.kernel
def _knn_kernel(points: wp.array(dtype=wp.vec3), verts: wp.array(dtype=wp.vec3), num_verts: int,
                out: wp.array(dtype=wp.int32)):
    """The KNN_K vertices nearest to every point (brute force, insertion into a sorted list)."""
    i = wp.tid()
    p = points[i]
    best_d = _vec_knn_f()
    best_i = _vec_knn_i()
    for j in range(KNN_K):
        best_d[j] = 3.0e38
        best_i[j] = -1
    for v in range(num_verts):
        d = wp.length_sq(verts[v] - p)
        if d < best_d[KNN_K - 1]:
            j = KNN_K - 1
            while j > 0 and best_d[j - 1] > d:
                best_d[j] = best_d[j - 1]
                best_i[j] = best_i[j - 1]
                j = j - 1
            best_d[j] = d
            best_i[j] = v
    for j in range(KNN_K):
        out[i * KNN_K + j] = best_i[j]


def _knn_gpu(data: RigMotionData, centers: np.ndarray, k: int):
    """(n, k) indices of the k nearest rest-pose vertices per centre, or None without CUDA."""
    if not wp.is_cuda_available() or os.environ.get("DPC_KNN_GPU", "1") == "0":
        return None
    device = wp.get_device()
    if not device.is_cuda:
        device = wp.get_device("cuda:0")
    cache = getattr(data, "_knn_verts", None)
    if cache is None:
        cache = wp.array(np.ascontiguousarray(data.vertices, np.float32), dtype=wp.vec3, device=device)
        try:
            object.__setattr__(data, "_knn_verts", cache)
        except (AttributeError, TypeError):
            return None
    pts = wp.array(np.ascontiguousarray(centers, np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
    out = wp.empty(len(centers) * KNN_K, dtype=wp.int32, device=device)
    wp.launch(_knn_kernel, dim=len(centers), inputs=[pts, cache, int(cache.shape[0]), out], device=device)
    near = out.numpy().reshape(len(centers), KNN_K).astype(np.int64)
    if (near < 0).any():
        return None
    return near[:, :k]


def attachments_for_centers(data: RigMotionData, centers: np.ndarray,
                            k_nearest: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Attachment bones/weights exactly as ``BoneEllipsoidMapper`` assigns them.

    Inverse-distance vote of the skin weights of the ``k_nearest`` mesh
    vertices around each centre, top four influences (primary always kept).
    """
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    n = len(c)
    joints = np.zeros((n, ATTACH_SLOTS), np.int32)
    weights = np.zeros((n, ATTACH_SLOTS), np.float32)
    if n == 0:
        return joints, weights
    verts = data.vertices.astype(np.float64)
    k = min(int(k_nearest), len(verts))
    bones = data.num_bones
    gpu_near = _knn_gpu(data, c, k) if (k == KNN_K and k < len(verts)) else None
    for start in range(0, n, 64):
        cc = c[start:start + 64]
        if gpu_near is not None:
            # k nearest vertices found on the GPU (float32 search); distances of
            # the chosen vertices in float64 as in the brute-force search below
            near = gpu_near[start:start + 64]
            inv = 1.0 / np.maximum(np.linalg.norm(verts[near] - cc[:, None, :], axis=2), 1.0e-8)
        else:
            d = np.linalg.norm(verts[None, :, :] - cc[:, None, :], axis=2)
            near = (np.argpartition(d, k - 1, axis=1)[:, :k] if k < len(verts)
                    else np.broadcast_to(np.arange(len(verts)), (len(cc), len(verts))))
            inv = 1.0 / np.maximum(np.take_along_axis(d, near, axis=1), 1.0e-8)
        sj = data.skin_joints[near]                      # (m, k, 4)
        sw = data.skin_weights[near].astype(np.float64)  # (m, k, 4)
        scores = np.zeros((len(cc), bones))
        rows = np.repeat(np.arange(len(cc)), k * ATTACH_SLOTS)
        np.add.at(scores, (rows, sj.reshape(-1)), (inv[:, :, None] * sw).reshape(-1))
        for r in range(len(cc)):
            aj, aw = _attachment_from_scores(
                scores[r], int(np.argmax(scores[r])), max_influences=ATTACH_SLOTS)
            joints[start + r] = aj
            weights[start + r] = aw
    return joints, weights


# ── Warp kernels ────────────────────────────────────────────────────────────

@wp.func
def _spow(v: float, e: float) -> float:
    a = wp.max(wp.abs(v), 1.0e-6)
    s = wp.where(v < 0.0, -1.0, 1.0)
    z = wp.where(wp.abs(v) > 1.0e-6, 1.0, 0.0)
    return s * z * wp.pow(a, e)


@wp.func
def _probe_point(c: wp.vec3, r: wp.vec3, q: wp.quat, e1: float, e2: float,
                 kx: float, ky: float, capsule: int, d: wp.vec4) -> wp.vec3:
    rx = wp.abs(r[0])
    ry = wp.where(capsule != 0, wp.abs(r[0]), wp.abs(r[1]))
    rz = wp.where(capsule != 0, wp.abs(r[2]) + wp.abs(r[0]), wp.abs(r[2]))
    ce = _spow(d[0], e1)
    lx = rx * ce * _spow(d[2], e2)
    ly = ry * ce * _spow(d[3], e2)
    lz = rz * _spow(d[1], e1)
    lx = lx + 0.5 * kx * lz * lz
    ly = ly + 0.5 * ky * lz * lz
    return c + wp.quat_rotate(q, wp.vec3(lx, ly, lz))


@wp.func
def _primitive_probe(i: int, k: int,
                     centers: wp.array(dtype=wp.vec3),
                     radii: wp.array(dtype=wp.vec3),
                     rot_flat: wp.array(dtype=wp.float32),
                     eps: wp.array(dtype=wp.float32),
                     bend: wp.array(dtype=wp.float32),
                     use_eps: int, use_bend: int, capsule: int,
                     dirs: wp.array(dtype=wp.vec4)) -> wp.vec3:
    q = wp.normalize(wp.quat(rot_flat[4 * i + 0], rot_flat[4 * i + 1],
                             rot_flat[4 * i + 2], rot_flat[4 * i + 3]))
    e1 = wp.where(use_eps != 0, eps[2 * i + 0], 1.0)
    e2 = wp.where(use_eps != 0, eps[2 * i + 1], 1.0)
    kx = wp.where(use_bend != 0, bend[2 * i + 0], 0.0)
    ky = wp.where(use_bend != 0, bend[2 * i + 1], 0.0)
    return _probe_point(centers[i], radii[i], q, e1, e2, kx, ky, capsule, dirs[k])


@wp.func
def _rigid_point(x: wp.vec3, c: wp.vec3, i: int, p: int, num_bones: int,
                 att_j: wp.array(dtype=wp.int32),
                 att_w: wp.array(dtype=wp.float32),
                 mats: wp.array(dtype=wp.mat44),
                 quats: wp.array(dtype=wp.quat)) -> wp.vec3:
    """``x`` carried by primitive ``i``'s attachment motion into test pose ``p``."""
    pb = p * num_bones
    ref = quats[pb + att_j[4 * i]]
    moved_c = wp.vec3(0.0, 0.0, 0.0)
    blend = wp.quat(0.0, 0.0, 0.0, 0.0)
    for s in range(4):
        b = att_j[4 * i + s]
        w = att_w[4 * i + s]
        moved_c = moved_c + w * wp.transform_point(mats[pb + b], c)
        qs = quats[pb + b]
        sign = wp.where(wp.dot(qs, ref) < 0.0, -1.0, 1.0)
        blend = blend + (w * sign) * qs
    blend = wp.normalize(blend)
    return moved_c + wp.quat_rotate(blend, x - c)


@wp.func
def _signed_plane(mesh: wp.uint64, x: wp.vec3, orient: float) -> wp.vec4:
    """Tangent plane ``(n, b)`` of the mesh SDF at ``x``: ``sd(y) ~ n.y + b``.

    Exact at ``x`` (``n`` is the unit direction from the closest surface
    point, signed outward).  Zero plane when the query fails.  The sign comes
    from the winding number: posed LBS meshes fold into themselves on the
    inner side of a bent joint, where the closest face's normal points the
    wrong way.
    """
    q = wp.mesh_query_point_sign_winding_number(mesh, x, 1.0e8, 2.0, 0.5)
    if not q.result:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = x - cp
    dist = wp.length(d)
    n = orient * wp.mesh_eval_face_normal(mesh, q.face)
    if dist > 1.0e-9:
        n = d * (q.sign / dist)
    return wp.vec4(n[0], n[1], n[2], -wp.dot(n, cp))


@wp.func
def _outside_plane(mesh: wp.uint64, x: wp.vec3, orient: float) -> wp.vec4:
    """``_signed_plane`` for a point known to lie outside: closest point only."""
    q = wp.mesh_query_point_no_sign(mesh, x, 1.0e8)
    if not q.result:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = x - cp
    dist = wp.length(d)
    n = orient * wp.mesh_eval_face_normal(mesh, q.face)
    if dist > 1.0e-9:
        n = d / dist
    return wp.vec4(n[0], n[1], n[2], -wp.dot(n, cp))


@wp.func
def _plane_distance(pl: wp.vec4, y: wp.vec3) -> float:
    return pl[0] * y[0] + pl[1] * y[1] + pl[2] * y[2] + pl[3]


@wp.func
def _surface_excess(s: float, s0: float, tol: float, band: float) -> wp.vec2:
    """(poke-out, retreat) beyond ``tol`` of a probe at base depth ``s0``."""
    out = wp.max(s - wp.max(s0, 0.0) - tol, 0.0)
    visible = wp.clamp(1.0 + s0 / band, 0.0, 1.0)
    retreat = visible * wp.max(wp.min(s0, 0.0) - s - tol, 0.0)
    return wp.vec2(out, retreat)


@wp.func
def _motion_mismatch(x: wp.vec3, c: wp.vec3, i: int, point: int, p: int,
                     num_bones: int,
                     att_j: wp.array(dtype=wp.int32),
                     att_w: wp.array(dtype=wp.float32),
                     skin_j: wp.array(dtype=wp.int32),
                     skin_w: wp.array(dtype=wp.float32),
                     mats: wp.array(dtype=wp.mat44),
                     quats: wp.array(dtype=wp.quat)) -> float:
    pb = p * num_bones
    rigid = _rigid_point(x, c, i, p, num_bones, att_j, att_w, mats, quats)
    skinned = wp.vec3(0.0, 0.0, 0.0)
    for s in range(12):
        idx = point * 12 + s
        skinned = skinned + skin_w[idx] * wp.transform_point(mats[pb + skin_j[idx]], x)
    delta = rigid - skinned
    return wp.sqrt(wp.dot(delta, delta) + 1.0e-14)


@wp.kernel
def _probe_points_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    out: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    out[tid] = _primitive_probe(tid // num_dirs, tid % num_dirs, centers, radii, rot_flat,
                                eps, bend, use_eps, use_bend, capsule, dirs)


@wp.kernel
def _skin_lookup_kernel(
    mesh: wp.uint64,
    verts: wp.array(dtype=wp.vec3),
    faces: wp.array(dtype=wp.int32),
    v_joints: wp.array(dtype=wp.int32),
    v_weights: wp.array(dtype=wp.float32),
    points: wp.array(dtype=wp.vec3),
    out_j: wp.array(dtype=wp.int32),
    out_w: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    base = tid * 12
    q = wp.mesh_query_point_no_sign(mesh, points[tid], 1.0e8)
    if not q.result:
        for s in range(12):
            out_j[base + s] = 0
            out_w[base + s] = 0.0
        return
    f = q.face
    i0 = faces[3 * f + 0]
    i1 = faces[3 * f + 1]
    i2 = faces[3 * f + 2]
    a = verts[i0]
    e0 = verts[i1] - a
    e1 = verts[i2] - a
    cp = wp.mesh_eval_position(mesh, f, q.u, q.v)
    v2 = cp - a
    d00 = wp.dot(e0, e0)
    d01 = wp.dot(e0, e1)
    d11 = wp.dot(e1, e1)
    d20 = wp.dot(v2, e0)
    d21 = wp.dot(v2, e1)
    den = d00 * d11 - d01 * d01
    b1 = float(1.0 / 3.0)
    b2 = float(1.0 / 3.0)
    if wp.abs(den) > 1.0e-30:
        b1 = (d11 * d20 - d01 * d21) / den
        b2 = (d00 * d21 - d01 * d20) / den
    b1 = wp.clamp(b1, 0.0, 1.0)
    b2 = wp.clamp(b2, 0.0, 1.0 - b1)
    b0 = 1.0 - b1 - b2
    for s in range(4):
        out_j[base + s] = v_joints[4 * i0 + s]
        out_w[base + s] = b0 * v_weights[4 * i0 + s]
        out_j[base + 4 + s] = v_joints[4 * i1 + s]
        out_w[base + 4 + s] = b1 * v_weights[4 * i1 + s]
        out_j[base + 8 + s] = v_joints[4 * i2 + s]
        out_w[base + 8 + s] = b2 * v_weights[4 * i2 + s]


@wp.kernel
def _motion_penalty_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    num_poses: int,
    num_bones: int,
    offset: int,
    att_j: wp.array(dtype=wp.int32),
    att_w: wp.array(dtype=wp.float32),
    skin_j: wp.array(dtype=wp.int32),
    skin_w: wp.array(dtype=wp.float32),
    mats: wp.array(dtype=wp.mat44),
    quats: wp.array(dtype=wp.quat),
    tol: float,
    coeff: float,
    loss: wp.array(dtype=wp.float32),
):
    # One thread per (primitive, probe, test pose).  Squared drift beyond the
    # tolerance, scaled by ``coeff`` (= weight / (count * probes * poses * dx)).
    tid = wp.tid()
    p = tid % num_poses
    rest = tid // num_poses
    k = rest % num_dirs
    i = offset + rest // num_dirs
    x = _primitive_probe(i, k, centers, radii, rot_flat, eps, bend,
                         use_eps, use_bend, capsule, dirs)
    d = _motion_mismatch(x, centers[i], i, i * num_dirs + k, p, num_bones,
                         att_j, att_w, skin_j, skin_w, mats, quats)
    excess = wp.max(d - tol, 0.0)
    wp.atomic_add(loss, 0, coeff * excess * excess)


@wp.kernel
def _motion_score_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    num_poses: int,
    num_bones: int,
    att_j: wp.array(dtype=wp.int32),
    att_w: wp.array(dtype=wp.float32),
    skin_j: wp.array(dtype=wp.int32),
    skin_w: wp.array(dtype=wp.float32),
    mats: wp.array(dtype=wp.mat44),
    quats: wp.array(dtype=wp.quat),
    out_drift: wp.array(dtype=wp.float32),      # (N * num_dirs) mean over poses
):
    tid = wp.tid()
    p = tid % num_poses
    rest = tid // num_poses
    k = rest % num_dirs
    i = rest // num_dirs
    x = _primitive_probe(i, k, centers, radii, rot_flat, eps, bend,
                         use_eps, use_bend, capsule, dirs)
    d = _motion_mismatch(x, centers[i], i, i * num_dirs + k, p, num_bones,
                         att_j, att_w, skin_j, skin_w, mats, quats)
    wp.atomic_add(out_drift, rest, d / float(num_poses))


# ── Posed-skin distance bricks: cached tangent planes ───────────────────────
#
# A lookup's tangent plane depends only on the pose and the point, not on the
# primitives.  :class:`PosedSkinGrid` therefore samples the signed distance of
# every posed skin (and of the base skin) once, on sparse brick grids — one
# box per skin around the region the fit covers, bricks within ``reach`` of
# the skin or inside it — and the lookup interpolates them.  Points in no
# stored brick take the exact BVH query in a second pass.

GRID_BRICK = wp.constant(4)              # cells per brick edge
GRID_NODES = wp.constant(125)            # (GRID_BRICK + 1)^3 nodes stored per brick
GRID_MISSING = wp.constant(1.0e30)       # no distance stored here (plane offset marker)


@wp.func
def _brick_cell(lin: int, bdims: wp.vec3i) -> wp.vec3i:
    t = lin // bdims[2]
    return wp.vec3i(t // bdims[1], t % bdims[1], lin % bdims[2])


@wp.kernel
def _grid_mark_kernel(mesh: wp.uint64, origin: wp.vec3, h: float, bdims: wp.vec3i,
                      reach: float, offset: int, flags: wp.array(dtype=wp.int32)):
    # One thread per brick of one skin's box: keep it within reach of the skin or inside.
    tid = wp.tid()
    b = _brick_cell(tid, bdims)
    s = float(GRID_BRICK) * h
    c = origin + s * wp.vec3(float(b[0]) + 0.5, float(b[1]) + 0.5, float(b[2]) + 0.5)
    q = wp.mesh_query_point_no_sign(mesh, c, reach)
    if q.result:
        flags[offset + tid] = 1
    else:
        w = wp.mesh_query_point_sign_winding_number(mesh, c, 1.0e8, 2.0, 0.5)
        if w.result and w.sign < 0.0:
            flags[offset + tid] = 1


@wp.kernel
def _grid_fill_kernel(meshes: wp.array(dtype=wp.uint64), origins: wp.array(dtype=wp.vec3),
                      h: float, bdims: wp.array(dtype=wp.vec3i), offsets: wp.array(dtype=wp.int32),
                      codes: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
                      values: wp.array(dtype=wp.float32)):
    # One thread per stored node: winding-number signed distance, as _signed_plane.
    tid = wp.tid()
    a = tid // GRID_NODES
    node = tid - a * GRID_NODES
    n1 = GRID_BRICK + 1
    slot = slots[a]
    b = _brick_cell(codes[a] - offsets[slot], bdims[slot])
    p = origins[slot] + h * wp.vec3(float(b[0] * GRID_BRICK + node // (n1 * n1)),
                                    float(b[1] * GRID_BRICK + (node // n1) % n1),
                                    float(b[2] * GRID_BRICK + node % n1))
    mesh = meshes[slot]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e8, 2.0, 0.5)
    v = GRID_MISSING
    if q.result:
        v = q.sign * wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
    values[tid] = v


@wp.func
def _grid_plane(index: wp.array(dtype=wp.int32), values: wp.array(dtype=wp.float32),
                origins: wp.array(dtype=wp.vec3), bdims_all: wp.array(dtype=wp.vec3i),
                offsets: wp.array(dtype=wp.int32), slot: int, h: float, x: wp.vec3) -> wp.vec4:
    """Tangent plane of the stored distance at ``x``.

    Offset ``GRID_MISSING``: outside the box, unknown; ``-GRID_MISSING``: no
    brick there, so the point lies outside the skin beyond ``reach``.

    At a kink of the distance field (the medial axis deep in a limb) the
    interpolated gradient may vanish: the plane is then the constant distance.
    """
    missing = wp.vec4(0.0, 0.0, 0.0, GRID_MISSING)
    bdims = bdims_all[slot]
    g = (x - origins[slot]) / h
    fx = wp.floor(g[0])
    fy = wp.floor(g[1])
    fz = wp.floor(g[2])
    ix = int(fx)
    iy = int(fy)
    iz = int(fz)
    if ix < 0 or iy < 0 or iz < 0:
        return missing
    bx = ix // GRID_BRICK
    by = iy // GRID_BRICK
    bz = iz // GRID_BRICK
    if bx >= bdims[0] or by >= bdims[1] or bz >= bdims[2]:
        return missing
    a = index[offsets[slot] + (bx * bdims[1] + by) * bdims[2] + bz]
    if a < 0:
        # In the box but no brick: farther than reach from every skin and not
        # inside (interior bricks are stored) -- known to lie outside.
        return wp.vec4(0.0, 0.0, 0.0, -GRID_MISSING)
    n1 = GRID_BRICK + 1
    n2 = n1 * n1
    base = (a * GRID_NODES + ((ix - bx * GRID_BRICK) * n1 + (iy - by * GRID_BRICK)) * n1
            + (iz - bz * GRID_BRICK))
    v000 = values[base]
    v001 = values[base + 1]
    v010 = values[base + n1]
    v011 = values[base + n1 + 1]
    v100 = values[base + n2]
    v101 = values[base + n2 + 1]
    v110 = values[base + n2 + n1]
    v111 = values[base + n2 + n1 + 1]
    top = wp.max(wp.max(wp.max(v000, v001), wp.max(v010, v011)),
                 wp.max(wp.max(v100, v101), wp.max(v110, v111)))
    if top > 0.5 * GRID_MISSING:
        return missing
    tx = g[0] - fx
    ty = g[1] - fy
    tz = g[2] - fz
    c00 = v000 + tz * (v001 - v000)
    c01 = v010 + tz * (v011 - v010)
    c10 = v100 + tz * (v101 - v100)
    c11 = v110 + tz * (v111 - v110)
    c0 = c00 + ty * (c01 - c00)
    c1 = c10 + ty * (c11 - c10)
    v = c0 + tx * (c1 - c0)
    gy0 = c01 - c00
    gy1 = c11 - c10
    gz0 = (v001 - v000) + ty * ((v011 - v010) - (v001 - v000))
    gz1 = (v101 - v100) + ty * ((v111 - v110) - (v101 - v100))
    grad = wp.vec3(c1 - c0, gy0 + tx * (gy1 - gy0), gz0 + tx * (gz1 - gz0)) / h
    length = wp.length(grad)
    n = wp.vec3(0.0, 0.0, 0.0)
    if length > 1.0e-6:
        n = grad / length
    return wp.vec4(n[0], n[1], n[2], v - wp.dot(n, x))


@wp.kernel
def _surface_lookup_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    num_poses: int,
    num_bones: int,
    att_j: wp.array(dtype=wp.int32),
    att_w: wp.array(dtype=wp.float32),
    mats: wp.array(dtype=wp.mat44),
    quats: wp.array(dtype=wp.quat),
    base_mesh: wp.uint64,
    posed_meshes: wp.array(dtype=wp.uint64),
    orient: float,
    fail_count: wp.array(dtype=wp.int32),       # fallback mode: number of entries in fail_list
    fail_list: wp.array(dtype=wp.int32),
    fallback: int,
    out_base: wp.array(dtype=wp.vec4),          # (N * num_dirs)        base tangent plane
    out_plane: wp.array(dtype=wp.vec4),         # (N * num_dirs * P)    posed tangent plane
):
    # One thread per (primitive, probe, slot); slot P is the base pose.  With
    # ``fallback`` thread j handles entry j of the grid kernel's failure list.
    tid = wp.tid()
    outside = int(0)
    if fallback != 0:
        if tid >= fail_count[0]:
            return
        code = fail_list[tid]
        tid = code // 2
        outside = code - 2 * tid
    slot = tid % (num_poses + 1)
    rest = tid // (num_poses + 1)
    k = rest % num_dirs
    i = rest // num_dirs
    x = _primitive_probe(i, k, centers, radii, rot_flat, eps, bend,
                         use_eps, use_bend, capsule, dirs)
    y = x
    mesh = base_mesh
    if slot < num_poses:
        y = _rigid_point(x, centers[i], i, slot, num_bones, att_j, att_w, mats, quats)
        mesh = posed_meshes[slot]
    pl = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if outside != 0:
        pl = _outside_plane(mesh, y, orient)
    else:
        pl = _signed_plane(mesh, y, orient)
    if slot == num_poses:
        out_base[rest] = pl
    else:
        out_plane[rest * num_poses + slot] = pl


@wp.kernel
def _surface_grid_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    num_poses: int,
    num_bones: int,
    att_j: wp.array(dtype=wp.int32),
    att_w: wp.array(dtype=wp.float32),
    mats: wp.array(dtype=wp.mat44),
    quats: wp.array(dtype=wp.quat),
    grid_index: wp.array(dtype=wp.int32),
    grid_values: wp.array(dtype=wp.float32),
    grid_origins: wp.array(dtype=wp.vec3),
    grid_bdims: wp.array(dtype=wp.vec3i),
    grid_offsets: wp.array(dtype=wp.int32),
    grid_h: float,
    fail_count: wp.array(dtype=wp.int32),
    fail_list: wp.array(dtype=wp.int32),
    out_base: wp.array(dtype=wp.vec4),
    out_plane: wp.array(dtype=wp.vec4),
):
    # Same threads as _surface_lookup_kernel, planes from the cached bricks
    # (grid slot P = base skin).  Points the grid cannot answer are listed for
    # the exact pass, so no warp waits on a BVH query here.
    tid = wp.tid()
    slot = tid % (num_poses + 1)
    rest = tid // (num_poses + 1)
    k = rest % num_dirs
    i = rest // num_dirs
    x = _primitive_probe(i, k, centers, radii, rot_flat, eps, bend,
                         use_eps, use_bend, capsule, dirs)
    y = x
    if slot < num_poses:
        y = _rigid_point(x, centers[i], i, slot, num_bones, att_j, att_w, mats, quats)
    pl = _grid_plane(grid_index, grid_values, grid_origins, grid_bdims, grid_offsets,
                     slot, grid_h, y)
    if wp.abs(pl[3]) > 0.5 * GRID_MISSING:
        code = 2 * tid
        if pl[3] < 0.0:
            code = code + 1           # known outside: no winding number needed
        fail_list[wp.atomic_add(fail_count, 0, 1)] = code
    if slot == num_poses:
        out_base[rest] = pl
    else:
        out_plane[rest * num_poses + slot] = pl


@wp.kernel
def _surface_penalty_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    num_poses: int,
    num_bones: int,
    offset: int,
    att_j: wp.array(dtype=wp.int32),
    att_w: wp.array(dtype=wp.float32),
    mats: wp.array(dtype=wp.mat44),
    quats: wp.array(dtype=wp.quat),
    base_planes: wp.array(dtype=wp.vec4),
    planes: wp.array(dtype=wp.vec4),
    tol: float,
    band: float,
    coeff_arr: wp.array(dtype=wp.float32),
    loss: wp.array(dtype=wp.float32),
):
    # One thread per (primitive, probe, test pose): squared poke-out / retreat
    # of the rigidly posed probe against the posed skin, beyond ``tol``.
    tid = wp.tid()
    p = tid % num_poses
    rest = tid // num_poses
    k = rest % num_dirs
    i = offset + rest // num_dirs
    x = _primitive_probe(i, k, centers, radii, rot_flat, eps, bend,
                         use_eps, use_bend, capsule, dirs)
    y = _rigid_point(x, centers[i], i, p, num_bones, att_j, att_w, mats, quats)
    probe = i * num_dirs + k
    s = _plane_distance(planes[probe * num_poses + p], y)
    e = _surface_excess(s, _plane_distance(base_planes[probe], x), tol, band)
    wp.atomic_add(loss, 0, coeff_arr[0] * (e[0] * e[0] + e[1] * e[1]))


@wp.kernel
def _surface_score_kernel(
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.vec3),
    rot_flat: wp.array(dtype=wp.float32),
    eps: wp.array(dtype=wp.float32),
    bend: wp.array(dtype=wp.float32),
    use_eps: int, use_bend: int, capsule: int,
    dirs: wp.array(dtype=wp.vec4),
    num_dirs: int,
    num_poses: int,
    num_bones: int,
    att_j: wp.array(dtype=wp.int32),
    att_w: wp.array(dtype=wp.float32),
    mats: wp.array(dtype=wp.mat44),
    quats: wp.array(dtype=wp.quat),
    base_mesh: wp.uint64,
    posed_meshes: wp.array(dtype=wp.uint64),
    orient: float,
    band: float,
    out_drift: wp.array(dtype=wp.float32),      # (N * num_dirs) mean over poses
):
    tid = wp.tid()
    p = tid % num_poses
    rest = tid // num_poses
    k = rest % num_dirs
    i = rest // num_dirs
    x = _primitive_probe(i, k, centers, radii, rot_flat, eps, bend,
                         use_eps, use_bend, capsule, dirs)
    s0 = _plane_distance(_signed_plane(base_mesh, x, orient), x)
    y = _rigid_point(x, centers[i], i, p, num_bones, att_j, att_w, mats, quats)
    s = _plane_distance(_signed_plane(posed_meshes[p], y, orient), y)
    e = _surface_excess(s, s0, 0.0, band)
    wp.atomic_add(out_drift, rest, wp.max(e[0], e[1]) / float(num_poses))


# ── Device-side helper used by the optimizer ────────────────────────────────

SHAPE_ELLIPSOID, SHAPE_SUPERQUADRIC, SHAPE_BENT, SHAPE_CAPSULE = 0, 1, 2, 3

GRID_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "posed_skin_grids"
# Grid cell and stored band in units of the field's visible band (2 fit voxels).
# SMPL-X, 200 SQ (2026-12-07): distance error near the skin p50 0.18 mm /
# p95 1.6 mm at a 4.6 mm fit voxel, penalty -0.1 %, lookup 17x faster, 106 MB,
# built in 0.6 s; only probes > 55 mm outside the posed skin query the BVH.
GRID_VOXEL_PER_BAND = 1.0
GRID_REACH_PER_BAND = 6.0
GRID_CACHE_KEEP = 12                  # newest grid files kept on disk (~50-90 MB each)
GRID_FORMAT = 2


class PosedSkinGrid:
    """Signed distance of every posed skin (slots ``0..P-1``) and the base skin (slot ``P``).

    Each skin gets its own brick box around the part of it that the fit
    covers (``roi``, a box in the fit frame; ``None`` = the whole mesh),
    carried into that pose.  Bricks of GRID_BRICK³ cells whose centre
    lies within ``reach`` of the skin or inside it store their
    (GRID_BRICK + 1)³ node distances (winding-number sign, as the exact
    lookup).  The grid depends only on the rig, its test poses, ``voxel``,
    ``reach`` and ``roi``; it is kept on disk under :data:`GRID_CACHE_DIR`,
    so the next fit of the same rig loads it.
    """

    def __init__(self, rig: "BoneMotionRig", voxel: float, reach: float, roi=None, *,
                 cache_dir: "Path | None | str" = "default"):
        self.device = rig.device
        self.voxel = float(voxel)
        self.reach = float(reach)
        self.roi = None if roi is None else np.asarray(roi, np.float64).reshape(2, 3)
        self.loaded_from_disk = False
        if isinstance(cache_dir, str) and cache_dir == "default":
            cache_dir = GRID_CACHE_DIR          # module setting at call time (tests: None)
        path = None if cache_dir is None else Path(cache_dir) / f"{self._key(rig.data)}.npz"
        arrays = self._load(path)
        if arrays is None:
            arrays = self._build(rig)
            self._save(path, arrays)
        else:
            self.loaded_from_disk = True
        origins, bdims, offsets, index, values = arrays
        dev = self.device
        self.num_bricks = int((index >= 0).sum())
        self.nbytes = int(index.size * 4 + values.size * 4)
        self.origins = wp.array(np.asarray(origins, np.float32), dtype=wp.vec3, device=dev)
        self.bdims = wp.array(np.asarray(bdims, np.int32), dtype=wp.vec3i, device=dev)
        self.offsets = wp.array(np.asarray(offsets, np.int32), dtype=wp.int32, device=dev)
        self.index = wp.array(np.asarray(index, np.int32), dtype=wp.int32, device=dev)
        self.values = wp.array(np.asarray(values, np.float32), dtype=wp.float32, device=dev)

    def _key(self, data: "RigMotionData") -> str:
        import hashlib
        digest = hashlib.sha1()
        for arr in (data.vertices, data.faces, data.pose_matrices, data.skin_joints, data.skin_weights):
            a = np.ascontiguousarray(arr)
            digest.update(str(a.dtype).encode() + str(a.shape).encode())
            digest.update(a.tobytes())
        roi = np.zeros(6) if self.roi is None else self.roi.reshape(-1)
        digest.update(np.concatenate([[self.voxel, self.reach, float(GRID_BRICK), GRID_FORMAT],
                                      [self.roi is not None], roi]).astype(np.float64).tobytes())
        return digest.hexdigest()[:24]

    def _build(self, rig: "BoneMotionRig"):
        data, dev, h = rig.data, self.device, self.voxel
        meshes, _ids = rig.posed_meshes()
        slots = list(meshes) + [rig.signed_mesh()]
        pts = [m.points.numpy() for m in meshes] + [np.asarray(data.vertices, np.float32)]
        brick = float(GRID_BRICK) * h
        pad = self.reach + brick
        keep = np.ones(len(data.vertices), bool)
        if self.roi is not None:
            v = np.asarray(data.vertices, np.float64)
            keep = np.all((v >= self.roi[0] - pad) & (v <= self.roi[1] + pad), axis=1)
            if not keep.any():
                keep[:] = True
        origins, bdims = [], []
        for p in pts:
            q = p[keep].astype(np.float64)
            lo = q.min(axis=0) - pad
            origins.append(lo)
            bdims.append(np.maximum(np.ceil((q.max(axis=0) + pad - lo) / brick), 1).astype(np.int64))
        per = np.array([int(np.prod(d)) for d in bdims], np.int64)
        offsets = np.concatenate([[0], np.cumsum(per)[:-1]]).astype(np.int64)
        total = int(per.sum())
        if total >= 2 ** 31 - 1:
            raise ValueError("posed skin grid too fine for its extent")
        flags = wp.zeros(total, dtype=wp.int32, device=dev)
        mark_reach = float(self.reach + 0.5 * np.sqrt(3.0) * brick)
        for k, mesh in enumerate(slots):
            wp.launch(_grid_mark_kernel, dim=int(per[k]),
                      inputs=[mesh.id, wp.vec3(*origins[k]), h, wp.vec3i(*[int(x) for x in bdims[k]]),
                              mark_reach, int(offsets[k]), flags], device=dev)
        codes = np.flatnonzero(flags.numpy()).astype(np.int32)
        index = np.full(total, -1, dtype=np.int32)
        index[codes] = np.arange(len(codes), dtype=np.int32)
        slot_of = (np.searchsorted(offsets, codes, side="right") - 1).astype(np.int32)
        values = np.zeros(0, np.float32)
        if len(codes):
            ids = wp.array(np.array([m.id for m in slots], dtype=np.uint64), dtype=wp.uint64, device=dev)
            out = wp.empty(len(codes) * int(GRID_NODES), dtype=wp.float32, device=dev)
            wp.launch(_grid_fill_kernel, dim=len(codes) * int(GRID_NODES),
                      inputs=[ids, wp.array(np.asarray(origins, np.float32), dtype=wp.vec3, device=dev), h,
                              wp.array(np.asarray(bdims, np.int32), dtype=wp.vec3i, device=dev),
                              wp.array(offsets.astype(np.int32), dtype=wp.int32, device=dev),
                              wp.array(codes, dtype=wp.int32, device=dev),
                              wp.array(slot_of, dtype=wp.int32, device=dev), out], device=dev)
            values = out.numpy()
        return (np.asarray(origins), np.asarray(bdims), offsets, index, values)

    @staticmethod
    def _load(path):
        if path is None or not path.exists():
            return None
        try:
            with np.load(path) as z:
                index = np.full(int(z["total"]), -1, dtype=np.int32)
                codes = z["codes"]
                index[codes] = np.arange(len(codes), dtype=np.int32)
                arrays = (z["origins"], z["bdims"], z["offsets"], index, z["values"])
            os.utime(path)                      # most recently used
            return arrays
        except Exception:  # noqa: BLE001 - a broken cache file is rebuilt
            return None

    @staticmethod
    def _save(path, arrays) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            origins, bdims, offsets, index, values = arrays
            tmp = path.with_name(path.stem + ".tmp.npz")
            # Stored bricks only, float16 (~1e-3 relative); the GPU copy is float32.
            np.savez(tmp, origins=origins, bdims=bdims, offsets=offsets,
                     total=np.int64(index.size), codes=np.flatnonzero(index >= 0).astype(np.int32),
                     values=values.astype(np.float16))
            os.replace(tmp, path)
            files = sorted((f for f in path.parent.glob("*.npz") if not f.name.endswith(".tmp.npz")),
                           key=lambda f: f.stat().st_mtime)
            for old in files[:-GRID_CACHE_KEEP]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def launch_args(self) -> list:
        """The grid inputs of ``_surface_grid_kernel``."""
        return [self.index, self.values, self.origins, self.bdims, self.offsets, self.voxel]


@wp.kernel
def _zero_int_kernel(a: wp.array(dtype=wp.int32)):
    a[wp.tid()] = 0


class BoneMotionRig:
    """Rig data uploaded once per optimisation run and shared by all loops."""

    def __init__(self, data: RigMotionData, device):
        self.data = data
        self.device = device
        self.num_dirs = len(PROBE_DIRECTIONS)
        self.dirs = wp.array(_direction_params(PROBE_DIRECTIONS), dtype=wp.vec4, device=device)
        self.verts = wp.array(data.vertices, dtype=wp.vec3, device=device)
        self.faces = wp.array(data.faces.reshape(-1), dtype=wp.int32, device=device)
        self.mesh = wp.Mesh(points=self.verts, indices=self.faces)
        self.v_joints = wp.array(data.skin_joints.reshape(-1), dtype=wp.int32, device=device)
        self.v_weights = wp.array(data.skin_weights.reshape(-1), dtype=wp.float32, device=device)
        self.mats = wp.array(data.pose_matrices.reshape(-1, 4, 4), dtype=wp.mat44, device=device)
        self.quats = wp.array(data.pose_quats.reshape(-1, 4), dtype=wp.quat, device=device)
        tri = data.vertices.astype(np.float64)[data.faces]
        volume = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum())
        # Fallback normal direction when a probe lies exactly on the surface.
        self.orient = -1.0 if volume < 0.0 else 1.0
        self._posed = None
        self._signed = None
        self._grids = {}

    def skin_grid(self, voxel: float, reach: float, roi=None) -> PosedSkinGrid:
        """The posed-skin distance bricks for ``voxel`` / ``reach`` / ``roi`` (built on first use)."""
        key = (round(float(voxel), 9), round(float(reach), 9),
               None if roi is None else tuple(np.round(np.asarray(roi, np.float64).reshape(-1), 9)))
        if key not in self._grids:
            self._grids[key] = PosedSkinGrid(self, voxel, reach, roi)
        return self._grids[key]

    def posed_meshes(self):
        """One BVH per test pose (built on first use; ``(meshes, id array)``)."""
        if self._posed is None:
            meshes = []
            faces = wp.array(self.data.faces.reshape(-1), dtype=wp.int32, device=self.device)
            for p in range(self.data.num_poses):
                pts = wp.array(self.data.posed_vertices(p), dtype=wp.vec3, device=self.device)
                meshes.append(wp.Mesh(points=pts, indices=faces, support_winding_number=True))
            ids = wp.array(np.array([m.id for m in meshes], dtype=np.uint64),
                           dtype=wp.uint64, device=self.device)
            self._posed = (meshes, ids, faces)
        return self._posed[0], self._posed[1]

    def signed_mesh(self):
        """The base-pose mesh with winding-number support (built on first use)."""
        if self._signed is None:
            self._signed = wp.Mesh(points=self.verts, indices=self.faces,
                                   support_winding_number=True)
        return self._signed


class BoneMotionField:
    """Per-population GPU state for the motion-consistency term.

    Per step the optimizer calls :meth:`refresh` (outside the tape; it looks up
    the skin weights under every probe point and, every few steps, the
    attachment bones of every primitive) and :meth:`launch_penalty` inside
    the tape.  Skin weights and attachments are treated as constants for the
    gradient — like the runtime, which fixes them once per primitive.
    """

    def __init__(self, rig: "BoneMotionRig | RigMotionData", device=None, *,
                 shape_kind: int = SHAPE_ELLIPSOID, attachment_every: int = 25,
                 measure: str = MEASURE_SURFACE, visible_band: float | None = None,
                 surface_every: int | None = None, async_planes: bool | None = None,
                 skin_grid: bool | None = None, grid_voxel: float | None = None,
                 grid_reach: float | None = None, grid_roi=None):
        if isinstance(rig, RigMotionData):
            rig = BoneMotionRig(rig, device)
        if measure not in MEASURES:
            raise ValueError(f"unknown drift measure {measure!r}")
        self.rig = rig
        self.data = rig.data
        self.device = rig.device
        self.shape_kind = int(shape_kind)
        self.attachment_every = max(1, int(attachment_every))
        self.measure = measure
        if visible_band is None or float(visible_band) <= 0.0:
            extent = float(np.ptp(self.data.vertices, axis=0).max()) if len(self.data.vertices) else 1.0
            visible_band = 0.01 * max(extent, 1.0e-6)
        self.visible_band = float(visible_band)
        # Cached posed-skin distances (PosedSkinGrid, DPC_SKIN_GRID): the
        # lookup interpolates bricks built once per rig instead of querying
        # the BVHs, so the planes are cheap enough for every refresh.
        if skin_grid is None:
            skin_grid = os.environ.get("DPC_SKIN_GRID", "1") != "0"
        self.skin_grid = bool(skin_grid) and measure == MEASURE_SURFACE
        self.grid_voxel = float(grid_voxel if grid_voxel is not None
                                else GRID_VOXEL_PER_BAND * self.visible_band)
        self.grid_reach = float(grid_reach if grid_reach is not None
                                else GRID_REACH_PER_BAND * self.visible_band)
        self.grid_roi = grid_roi            # the fit's box: the grid covers the skin around it
        self._grid_obj = None
        self._fail_count = self._fail_list = None
        # The posed tangent planes are re-queried every ``surface_every``
        # refreshes (and whenever forced); in between the penalty uses the
        # last planes, a first-order model of the posed skin around each probe.
        if surface_every is None:
            surface_every = int(os.environ.get(
                "DPC_SURFACE_EVERY", 1 if self.skin_grid else SURFACE_EVERY))
        self.surface_every = max(1, int(surface_every))
        self._since_planes = self.surface_every
        self._base_planes = self._planes = None
        # Async planes (CUDA): the winding-number queries of a due refresh run
        # on a side stream from a snapshot of the parameters, next to the
        # following optimizer steps, and are published at the next due
        # refresh (the planes are then one refresh period older).  Forced
        # refreshes (attachments, new population) still query in line.
        if async_planes is None:
            async_planes = os.environ.get("DPC_ASYNC_PLANES", "0" if self.skin_grid else "1") != "0"
        self.async_planes = bool(async_planes) and wp.get_device(self.device).is_cuda
        self._side = self._side_done = None
        self._pending = False         # an async lookup is writing / has written the back planes
        self._front_valid = False     # the front planes belong to the current population
        self._back_base = self._back_planes = None
        self._snap = None             # parameter snapshot read by the async lookup
        self.num_dirs = rig.num_dirs
        self._dirs = rig.dirs
        self._verts = rig.verts
        self._faces = rig.faces
        self._mesh = rig.mesh
        self._v_joints = rig.v_joints
        self._v_weights = rig.v_weights
        self._mats = rig.mats
        self._quats = rig.quats
        self._count = -1
        self._since_attach = 0
        self._points = self._skin_j = self._skin_w = None
        self._att_j = self._att_w = None
        # Coefficient of the surface penalty on the device; with external_coeff
        # the optimizer sets it (set_penalty_coeff) outside a captured CUDA graph.
        self._coeff = None
        self.external_coeff = False
        self.attachment_joints = None
        self.attachment_weights = None

    # ---- flags ----
    @property
    def _flags(self):
        kind = self.shape_kind
        return (int(kind in (SHAPE_SUPERQUADRIC, SHAPE_BENT)),
                int(kind == SHAPE_BENT), int(kind == SHAPE_CAPSULE))

    def _ensure(self, count: int):
        if count == self._count:
            return
        self._drain()                 # the old buffers may still be read by an async lookup
        n = max(int(count), 1) * self.num_dirs
        if self.measure == MEASURE_SURFACE:
            self._base_planes = wp.zeros(n, dtype=wp.vec4, device=self.device)
            self._planes = wp.zeros(n * self.data.num_poses, dtype=wp.vec4, device=self.device)
            self._since_planes = self.surface_every       # force planes
            self._front_valid = False
            if self.skin_grid:
                self._fail_count = wp.zeros(1, dtype=wp.int32, device=self.device)
                self._fail_list = wp.zeros(n * (self.data.num_poses + 1), dtype=wp.int32,
                                           device=self.device)
            if self.async_planes:
                m = max(int(count), 1)
                self._back_base = wp.zeros_like(self._base_planes)
                self._back_planes = wp.zeros_like(self._planes)
                self._snap = (wp.zeros(m, dtype=wp.vec3, device=self.device),
                              wp.zeros(m, dtype=wp.vec3, device=self.device),
                              wp.zeros(4 * m, dtype=wp.float32, device=self.device),
                              wp.zeros(2 * m, dtype=wp.float32, device=self.device),
                              wp.zeros(2 * m, dtype=wp.float32, device=self.device))
        else:
            self._points = wp.zeros(n, dtype=wp.vec3, device=self.device)
            self._skin_j = wp.zeros(n * SKIN_SLOTS, dtype=wp.int32, device=self.device)
            self._skin_w = wp.zeros(n * SKIN_SLOTS, dtype=wp.float32, device=self.device)
        self._count = int(count)
        self._since_attach = self.attachment_every   # force attachments

    def _drain(self, publish: bool = False) -> None:
        """Order the current stream after the last async lookup; *publish* its planes or drop them."""
        if self._pending and self._side_done is not None:
            wp.get_stream(self.device).wait_event(self._side_done)
            if publish:
                wp.copy(self._base_planes, self._back_base)
                wp.copy(self._planes, self._back_planes)
        self._pending = False

    def __del__(self):
        # Buffers are freed on the current stream, which does not wait for the side stream.
        try:
            if self._pending and self._side_done is not None:
                wp.synchronize_event(self._side_done)
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def set_attachments(self, centers_np: np.ndarray):
        self._drain(publish=True)     # the async lookup reads the attachment arrays
        joints, weights = attachments_for_centers(self.data, centers_np)
        self.attachment_joints, self.attachment_weights = joints, weights
        flat_j = np.ascontiguousarray(joints.reshape(-1), dtype=np.int32)
        flat_w = np.ascontiguousarray(weights.reshape(-1), dtype=np.float32)
        # Overwrite in place when the size is unchanged, so arrays captured in
        # a CUDA graph by the optimizer stay valid.
        if self._att_j is not None and int(self._att_j.shape[0]) == flat_j.size:
            self._att_j.assign(flat_j)
            self._att_w.assign(flat_w)
        else:
            self._att_j = wp.array(flat_j, dtype=wp.int32, device=self.device)
            self._att_w = wp.array(flat_w, dtype=wp.float32, device=self.device)
        self._since_attach = 0

    def refresh(self, centers, radii, rot_flat, eps, bend, count: int, *, force: bool = False):
        """Per-probe constants for the next penalty (and attachments when due).

        Surface measure: base SDF at every probe and the posed tangent plane
        under every rigidly posed probe.  Material measure: skin weights
        under every probe.
        """
        count = int(count)
        self._ensure(count)
        if count <= 0:
            return
        attach = force or self._since_attach >= self.attachment_every or self._att_j is None
        if attach:
            self.set_attachments(centers.numpy()[:count])
        self._since_attach += 1
        use_eps, use_bend, capsule = self._flags
        n = count * self.num_dirs
        if self.measure == MEASURE_SURFACE:
            if not (attach or not self._front_valid or self._since_planes >= self.surface_every):
                self._since_planes += 1
                return
            self._since_planes = 1
            # In line when the front planes belong to other primitives (new
            # population, maintenance); periodic attachment votes go async.
            if self.async_planes and self._front_valid and not force:
                self._lookup_async(centers, radii, rot_flat, eps, bend, count)
                return
            self._drain()             # fresher planes than the pending ones follow now
            self._launch_lookup(centers, radii, rot_flat, eps, bend, count,
                                self._base_planes, self._planes, None)
            self._front_valid = True
            return
        wp.launch(_probe_points_kernel, dim=n,
                  inputs=[centers, radii, rot_flat, eps, bend, use_eps, use_bend, capsule,
                          self._dirs, self.num_dirs, self._points],
                  device=self.device)
        wp.launch(_skin_lookup_kernel, dim=n,
                  inputs=[self._mesh.id, self._verts, self._faces, self._v_joints,
                          self._v_weights, self._points, self._skin_j, self._skin_w],
                  device=self.device)

    def _launch_lookup(self, centers, radii, rot_flat, eps, bend, count, out_base, out_planes, stream):
        """Base SDF plane and posed tangent planes under every probe of ``count`` primitives.

        With the skin grid: planes from the cached bricks, then the exact BVH
        query only for the points the grid listed as unanswered.
        """
        use_eps, use_bend, capsule = self._flags
        _meshes, ids = self.rig.posed_meshes()
        poses = self.data.num_poses
        dim = int(count) * self.num_dirs * (poses + 1)
        common = [centers, radii, rot_flat, eps, bend, use_eps, use_bend, capsule,
                  self._dirs, self.num_dirs, poses, self.data.num_bones,
                  self._att_j, self._att_w, self._mats, self._quats]
        exact = [self.rig.signed_mesh().id, ids, float(self.rig.orient)]
        grid = self._grid()
        if grid is None or self._fail_count is None:
            dummy = wp.zeros(1, dtype=wp.int32, device=self.device)
            wp.launch(_surface_lookup_kernel, dim=dim,
                      inputs=common + exact + [dummy, dummy, 0, out_base, out_planes],
                      device=self.device, stream=stream)
            return
        wp.launch(_zero_int_kernel, dim=1, inputs=[self._fail_count],
                  device=self.device, stream=stream)
        wp.launch(_surface_grid_kernel, dim=dim,
                  inputs=common + grid.launch_args()
                  + [self._fail_count, self._fail_list, out_base, out_planes],
                  device=self.device, stream=stream)
        wp.launch(_surface_lookup_kernel, dim=dim,
                  inputs=common + exact + [self._fail_count, self._fail_list, 1, out_base, out_planes],
                  device=self.device, stream=stream)

    def _grid(self) -> "PosedSkinGrid | None":
        """The rig's posed-skin bricks for this field (built or loaded on first use)."""
        if not self.skin_grid:
            return None
        if self._grid_obj is None:
            self._grid_obj = self.rig.skin_grid(self.grid_voxel, self.grid_reach, self.grid_roi)
        return self._grid_obj

    def _lookup_async(self, centers, radii, rot_flat, eps, bend, count: int) -> None:
        """Publish the planes of the previous async lookup, then start the next one."""
        main = wp.get_stream(self.device)
        if self._side is None:
            self._side = wp.Stream(self.device)
            self._side_done = wp.Event(self.device)
        self._drain(publish=True)
        use_eps, use_bend, _capsule = self._flags
        c, r, q, e, b = self._snap
        wp.copy(c, centers, count=count)
        wp.copy(r, radii, count=count)
        wp.copy(q, rot_flat, count=4 * count)
        if use_eps and eps is not None:
            wp.copy(e, eps, count=2 * count)
            eps = e
        if use_bend and bend is not None:
            wp.copy(b, bend, count=2 * count)
            bend = b
        # The side stream starts after the snapshot and after the back planes were published.
        self._side.wait_stream(main)
        self._launch_lookup(c, r, q, eps, bend, count, self._back_base, self._back_planes, self._side)
        self._side.record_event(self._side_done)
        self._pending = True

    def set_penalty_coeff(self, weight: float, count: int, dx: float) -> None:
        """Write the penalty coefficient for ``count`` primitives (see ``launch_penalty``)."""
        if self._coeff is None:
            self._coeff = wp.zeros(1, dtype=wp.float32, device=self.device)
        n = int(count) * self.num_dirs * self.data.num_poses
        self._coeff.fill_(float(weight) / (float(max(n, 1)) * max(float(dx), 1.0e-12)))

    def launch_penalty(self, centers, radii, rot_flat, eps, bend, loss, *,
                       offset: int, count: int, weight: float, tol: float, dx: float):
        """Add the drift penalty of primitives ``[offset, offset+count)``."""
        count = int(count)
        if count <= 0 or weight <= 0.0 or self._att_j is None:
            return
        use_eps, use_bend, capsule = self._flags
        poses = self.data.num_poses
        n = count * self.num_dirs * poses
        coeff = float(weight) / (float(n) * max(float(dx), 1.0e-12))
        if self.measure == MEASURE_SURFACE:
            if self._planes is None:
                return
            if self._coeff is None:
                self._coeff = wp.zeros(1, dtype=wp.float32, device=self.device)
            if not self.external_coeff:
                self._coeff.fill_(coeff)
            wp.launch(_surface_penalty_kernel, dim=n,
                      inputs=[centers, radii, rot_flat, eps, bend, use_eps, use_bend, capsule,
                              self._dirs, self.num_dirs, poses, self.data.num_bones, int(offset),
                              self._att_j, self._att_w, self._mats, self._quats,
                              self._base_planes, self._planes, float(tol),
                              float(self.visible_band), self._coeff, loss],
                      device=self.device)
            return
        wp.launch(_motion_penalty_kernel, dim=n,
                  inputs=[centers, radii, rot_flat, eps, bend, use_eps, use_bend, capsule,
                          self._dirs, self.num_dirs, poses, self.data.num_bones, int(offset),
                          self._att_j, self._att_w, self._skin_j, self._skin_w,
                          self._mats, self._quats, float(tol), coeff, loss],
                  device=self.device)

    def probe_drift(self, centers_np, radii_np, rotations_np, eps_np=None, bend_np=None) -> np.ndarray:
        """Mean drift over the test poses, per primitive and probe (N, probes).

        Surface measure: poke-out / visible retreat against the posed skin
        (no tolerance).  Material measure: ``|rigid - skin|``.
        """
        c = np.ascontiguousarray(centers_np, dtype=np.float32).reshape(-1, 3)
        count = len(c)
        if count == 0:
            return np.zeros((0, self.num_dirs), np.float32)
        r = np.ascontiguousarray(radii_np, dtype=np.float32).reshape(count, 3)
        q = np.ascontiguousarray(rotations_np, dtype=np.float32).reshape(count, 4)
        e = (np.ones((count, 2), np.float32) if eps_np is None
             else np.ascontiguousarray(eps_np, dtype=np.float32).reshape(count, 2))
        b = (np.zeros((count, 2), np.float32) if bend_np is None
             else np.ascontiguousarray(bend_np, dtype=np.float32).reshape(count, 2))
        dev = self.device
        wc = wp.array(c, dtype=wp.vec3, device=dev)
        wr = wp.array(r, dtype=wp.vec3, device=dev)
        wq = wp.array(q.reshape(-1), dtype=wp.float32, device=dev)
        we = wp.array(e.reshape(-1), dtype=wp.float32, device=dev)
        wb = wp.array(b.reshape(-1), dtype=wp.float32, device=dev)
        joints, weights = attachments_for_centers(self.data, c)
        aj = wp.array(joints.reshape(-1), dtype=wp.int32, device=dev)
        aw = wp.array(weights.reshape(-1), dtype=wp.float32, device=dev)
        n = count * self.num_dirs
        if self.measure == MEASURE_SURFACE:
            use_eps, use_bend, capsule = self._flags
            _meshes, ids = self.rig.posed_meshes()
            drift = wp.zeros(n, dtype=wp.float32, device=dev)
            wp.launch(_surface_score_kernel, dim=n * self.data.num_poses,
                      inputs=[wc, wr, wq, we, wb, use_eps, use_bend, capsule,
                              self._dirs, self.num_dirs, self.data.num_poses, self.data.num_bones,
                              aj, aw, self._mats, self._quats, self.rig.signed_mesh().id, ids,
                              float(self.rig.orient), float(self.visible_band), drift],
                      device=dev)
            return drift.numpy().reshape(count, self.num_dirs)
        pts = wp.zeros(n, dtype=wp.vec3, device=dev)
        sj = wp.zeros(n * SKIN_SLOTS, dtype=wp.int32, device=dev)
        sw = wp.zeros(n * SKIN_SLOTS, dtype=wp.float32, device=dev)
        use_eps, use_bend, capsule = self._flags
        wp.launch(_probe_points_kernel, dim=n,
                  inputs=[wc, wr, wq, we, wb, use_eps, use_bend, capsule,
                          self._dirs, self.num_dirs, pts], device=dev)
        wp.launch(_skin_lookup_kernel, dim=n,
                  inputs=[self._mesh.id, self._verts, self._faces, self._v_joints,
                          self._v_weights, pts, sj, sw], device=dev)
        drift = wp.zeros(n, dtype=wp.float32, device=dev)
        wp.launch(_motion_score_kernel, dim=n * self.data.num_poses,
                  inputs=[wc, wr, wq, we, wb, use_eps, use_bend, capsule,
                          self._dirs, self.num_dirs, self.data.num_poses, self.data.num_bones,
                          aj, aw, sj, sw, self._mats, self._quats, drift], device=dev)
        return drift.numpy().reshape(count, self.num_dirs)

    def joint_split(self, center, radius, axis_rows) -> tuple[int, float] | None:
        """Where to cut a primitive that straddles a mobile joint.

        Returns ``(axis, s)``: cut perpendicular to local ``axis`` at signed
        offset ``s`` from the centre, or ``None`` when no mobile joint lies
        inside the primitive's inner cross-section.
        """
        c = np.asarray(center, dtype=np.float64).reshape(3)
        r = np.abs(np.asarray(radius, dtype=np.float64).reshape(3))
        R = np.asarray(axis_rows, dtype=np.float64).reshape(3, 3)   # columns = local axes
        axis = int(np.argmax(r))
        a = R[:, axis]
        others = [k for k in range(3) if k != axis]
        cross = float(max(r[others[0]], r[others[1]]))
        best = None
        for j in np.flatnonzero(self.data.joint_mobile):
            rel = self.data.joint_positions[j].astype(np.float64) - c
            s = float(np.dot(rel, a))
            rho = float(np.linalg.norm(rel - s * a))
            if abs(s) > 0.75 * r[axis] or rho > cross:
                continue
            if best is None or rho < best[1]:
                best = (s, rho)
        if best is None:
            return None
        return axis, float(best[0])
