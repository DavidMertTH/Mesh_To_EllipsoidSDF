"""Mirror ties for the left/right twins of a posable primitive set.

The base fit lays a symmetric mesh out symmetrically (on-plane primitives plus
exact mirror twins), but the later stages saw each twin on its own: the bind
refit of the motion split fitted every half independently, and the direct fit
gave every primitive its own joint function.  On the SMPL-X rigs the twins
ended up to 0.86 x their smallest radius apart at the bind pose (Mixamo
T-Pose: 0.03 x), midline primitives slid off the plane, and the twins moved
differently in mirrored poses.

* ``find_pairs``: twins of a layout at the bind pose (mutual nearest mirrored
  centres, alike radii), plus the axis map that turns a mirrored primitive
  into its twin's axis convention (signed permutation that keeps the z axis,
  so superquadric exponents carry over).
* ``symmetrize``: the layout with every pair (and every on-plane primitive)
  made an exact mirror image, in bone-local parameters.
* ``mirror_pose`` / ``mirrored_pose_set``: the mirror image of a pose and a
  pose list closed under mirroring (the direct fit pairs pose ``s`` with
  ``mirror_index[s]``).

The plane is world axis-aligned (``bone_symmetry.detect_mirror_plane``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skeleton import Pose

# Axis maps from a mirrored primitive to its twin: twin axis k = sign[k] x mirrored axis perm[k].
# z stays z (superquadric exponents: e1 belongs to z, e2 to the xy plane), x and y may swap.
_AXIS_MAPS = []
for _perm in ((0, 1, 2), (1, 0, 2)):
    for _sx in (1.0, -1.0):
        for _sy in (1.0, -1.0):
            for _sz in (1.0, -1.0):
                _sign = np.array([_sx, _sy, _sz])
                _D = np.zeros((3, 3))
                _D[list(_perm), [0, 1, 2]] = _sign
                if np.linalg.det(_D) < 0:          # mirror (det -1) times D must be a rotation
                    _AXIS_MAPS.append((np.array(_perm), _sign, _D))


@dataclass
class MirrorPairs:
    """Twins of one layout: ``target`` is the mirror image of ``source`` (equal on the plane)."""
    axis: int
    plane: float
    source: np.ndarray          # (K,) int64
    target: np.ndarray          # (K,) int64, source <= target
    perm: np.ndarray            # (K, 3) twin axis k = sign[k] * mirrored source axis perm[k]
    sign: np.ndarray            # (K, 3)
    count: int = 0              # primitives in the layout

    def __len__(self):
        return len(self.source)

    def partners(self) -> np.ndarray:
        """Partner per primitive: its twin, itself on the plane, -1 for none."""
        out = np.full(self.count, -1, np.int64)
        out[self.source] = self.target
        out[self.target] = self.source
        return out

    @property
    def reflect(self) -> np.ndarray:
        r = np.ones(3)
        r[self.axis] = -1.0
        return r

    @property
    def shift(self) -> np.ndarray:
        s = np.zeros(3)
        s[self.axis] = 2.0 * self.plane
        return s


# ── quaternions / matrices (xyzw) ───────────────────────────────────────────

def _quat_matrix(q):
    q = np.asarray(q, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-15)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _matrix_quat(m):
    """xyzw quaternions of rotation matrices ``(..., 3, 3)`` (Shepperd, w >= 0)."""
    m = np.asarray(m, np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    out = np.empty((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = 2.0 * np.sqrt(1.0 + t)
            q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, .25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
            q = [.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
            q = [(r[0, 1] + r[1, 0]) / s, .25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
            q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, .25 * s, (r[1, 0] - r[0, 1]) / s]
        q = np.asarray(q)
        out[i] = q * (1.0 if q[3] >= 0 else -1.0)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out.reshape(*shape, 4)


def _nearest_rotation(m):
    """The rotation closest to ``m`` (polar factor; used to average rotations)."""
    u, _s, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    u = u.copy()
    u[..., :, 2] *= d[..., None]
    return u @ vt


def _q_mul(a, b):
    xyz = a[..., 3:4] * b[..., :3] + b[..., 3:4] * a[..., :3] + np.cross(a[..., :3], b[..., :3])
    w = a[..., 3:4] * b[..., 3:4] - np.sum(a[..., :3] * b[..., :3], axis=-1, keepdims=True)
    return np.concatenate([xyz, w], -1)


# ── pairs ───────────────────────────────────────────────────────────────────

def mirror_plane(rigged, base_pose=None):
    """``(axis, coord)`` of the skinned mesh at *base_pose*, or None (not symmetric)."""
    from bone_symmetry import detect_mirror_plane
    from skinning import deform_mesh
    verts = deform_mesh(rigged.vertices, rigged.skin_joints, rigged.skin_weights,
                        rigged.skeleton.compute_skin_matrices(base_pose))
    return detect_mirror_plane(np.asarray(verts, np.float64))


def _world(rigged, base, base_pose):
    from rig_world_transform import RigWorldTransform
    transform = RigWorldTransform(rigged.skeleton, base)
    pose_map = transform.pose_map(base_pose)
    centers, radii, rotations = transform.apply(base, pose_map)
    return (np.asarray(centers, np.float64), np.asarray(radii, np.float64),
            _quat_matrix(rotations), pose_map)


def find_pairs(rigged, base, base_pose=None, *, tolerance: float = 0.25, plane=None) -> MirrorPairs | None:
    """Twins of *base* at *base_pose*: mutual nearest mirrored centres closer than
    *tolerance* x the smallest radius, with radii (after the axis map) within 15 %.

    ``plane`` = ``(axis, coord)``; None detects it on the skinned mesh.  Returns
    None when the mesh is not mirror-symmetric.
    """
    count = int(base.num_ellipsoids)
    plane = mirror_plane(rigged, base_pose) if plane is None else plane
    if plane is None or count == 0:
        return None
    axis, coord = int(plane[0]), float(plane[1])
    centers, radii, R, _ = _world(rigged, base, base_pose)
    mirrored = centers.copy()
    mirrored[:, axis] = 2 * coord - mirrored[:, axis]
    distance = np.linalg.norm(mirrored[:, None] - centers[None], axis=-1)
    nearest = distance.argmin(axis=1)
    rows = np.arange(count)
    smallest = radii.min(axis=1)
    reflect = np.ones(3)
    reflect[axis] = -1.0
    source, target, perms, signs = [], [], [], []
    for i in rows:
        j = int(nearest[i])
        if j < i or nearest[j] != i or distance[i, j] >= tolerance * min(smallest[i], smallest[j]):
            continue
        mR = reflect[:, None] * R[i]                       # mirrored axes (det -1)
        best = min(_AXIS_MAPS, key=lambda m: float(np.sum((R[j] - mR @ m[2]) ** 2)))
        perm, sign, _D = best
        if np.abs(radii[j] - radii[i][perm]).max() >= .15 * radii[i].max():
            continue
        source.append(i)
        target.append(j)
        perms.append(perm)
        signs.append(sign)
    if not source:
        return None
    return MirrorPairs(axis, coord, np.array(source, np.int64), np.array(target, np.int64),
                       np.array(perms, np.int64), np.array(signs, np.float64), count)


def symmetrize(rigged, base, base_pose, pairs: MirrorPairs, fixed=None):
    """*base* with every pair an exact mirror image (the mean of both; on the plane: of itself).

    ``fixed`` (indices): these primitives keep their parameters; a twin of a
    fixed primitive becomes its mirror image (both fixed: the pair is left alone).
    """
    from bone_ellipsoid_mapper import BoneLocalEllipsoids
    if pairs is None or not len(pairs):
        return base
    fixed = np.zeros(base.num_ellipsoids, bool) if fixed is None else np.isin(
        np.arange(base.num_ellipsoids), np.asarray(fixed, np.int64))
    centers, radii, R, (linear, offset, prefix) = _world(rigged, base, base_pose)
    log_r = np.log(np.maximum(radii, 1e-12))
    exps = (np.ones((base.num_ellipsoids, 2)) if base.shape_exponents is None
            else np.asarray(base.shape_exponents, np.float64).copy())
    log_e = np.log(np.maximum(exps, 1e-12))
    reflect, shift = pairs.reflect, pairs.shift
    changed = np.zeros(base.num_ellipsoids, bool)
    for s, t, perm, sign in zip(pairs.source, pairs.target, pairs.perm, pairs.sign):
        if fixed[s] and fixed[t]:
            continue
        D = np.zeros((3, 3))
        D[perm, [0, 1, 2]] = sign
        inverse = np.argsort(perm)
        # The source mirrored into the target's convention, and the target mirrored back.
        c_from_s, R_from_s, r_from_s = centers[s] * reflect + shift, (reflect[:, None] * R[s]) @ D, log_r[s][perm]
        if fixed[s]:
            c_t, R_t, r_t, e_t = c_from_s, R_from_s, r_from_s, log_e[s]
        elif fixed[t]:
            c_t, R_t, r_t, e_t = centers[t], R[t], log_r[t], log_e[t]
        else:
            c_t = .5 * (centers[t] + c_from_s)
            R_t = _nearest_rotation(R[t] + R_from_s)
            r_t = .5 * (log_r[t] + r_from_s)
            e_t = .5 * (log_e[t] + log_e[s])
        centers[t], R[t], log_r[t], log_e[t] = c_t, R_t, r_t, e_t
        centers[s] = c_t * reflect + shift
        R[s] = (reflect[:, None] * R_t) @ D.T
        log_r[s] = r_t[inverse]
        log_e[s] = e_t
        changed[[s, t]] = True
    # Back to bone-local parameters (only where something changed: the rest stays bit-identical).
    local_c = np.asarray(base.local_centers, np.float64).copy()
    local_q = np.asarray(base.local_rotations, np.float64).copy()
    local_r = np.asarray(base.local_radii, np.float64).copy()
    idx = np.flatnonzero(changed)
    if len(idx):
        local_c[idx] = np.linalg.solve(linear[idx], (centers[idx] - offset[idx])[..., None])[..., 0]
        prefix_inv = np.asarray(prefix, np.float64)[idx] * [-1, -1, -1, 1]
        q = _q_mul(prefix_inv, _matrix_quat(R[idx]))
        local_q[idx] = q / np.linalg.norm(q, axis=1, keepdims=True)
        local_r[idx] = np.exp(log_r[idx])
        exps[idx] = np.exp(log_e[idx])
    return BoneLocalEllipsoids(
        local_centers=local_c.astype(np.float32), local_radii=local_r.astype(np.float32),
        local_rotations=local_q.astype(np.float32), bone_assignments=base.bone_assignments,
        attachment_joints=base.attachment_joints, attachment_weights=base.attachment_weights,
        primitive_type=base.primitive_type,
        shape_exponents=None if base.shape_exponents is None else exps.astype(np.float32))


def asymmetry(rigged, base, base_pose, pairs: MirrorPairs) -> np.ndarray:
    """Per pair: centre distance to the mirrored twin over the smaller smallest radius."""
    centers, radii, _R, _ = _world(rigged, base, base_pose)
    mirrored = centers[pairs.source] * pairs.reflect + pairs.shift
    smallest = np.minimum(radii[pairs.source].min(1), radii[pairs.target].min(1))
    return np.linalg.norm(mirrored - centers[pairs.target], axis=1) / smallest


# ── poses ───────────────────────────────────────────────────────────────────

def mirror_bones(skeleton, plane, tolerance: float = 0.01) -> np.ndarray | None:
    """Mirror bone of every bone (itself on the plane): mutual nearest mirrored bind joint,
    closer than *tolerance* x the skeleton size.  None if a bone has no mirror."""
    axis, coord = int(plane[0]), float(plane[1])
    joints = skeleton.compute_world_transforms(None)[:, :3, 3].astype(np.float64)
    mirrored = joints.copy()
    mirrored[:, axis] = 2 * coord - mirrored[:, axis]
    distance = np.linalg.norm(mirrored[:, None] - joints[None], axis=-1)
    nearest = distance.argmin(1)
    size = float(np.linalg.norm(np.ptp(joints, axis=0)))
    ok = (nearest[nearest] == np.arange(len(joints))) & (distance[np.arange(len(joints)), nearest] < tolerance * size)
    if not ok.all():
        return None
    parents = np.array([b.parent_index for b in skeleton.bones])
    expected = np.where(parents >= 0, nearest[np.maximum(parents, 0)], -1)    # m(parent(b))
    if np.any(parents[nearest] != expected):                                  # parent(m(b))
        return None                                       # the hierarchy is not mirror-symmetric
    return nearest


def mirror_pose(skeleton, pose, plane, bones=None) -> Pose:
    """The mirror image of *pose*: every bone turns like its mirror bone, mirrored.

    Skin matrices satisfy ``S'[m(b)] = M S[b] M`` (``M`` the reflection), so a
    mirror-symmetric bind mesh is skinned into the mirror image of the posed
    mesh.  Local translations stay at the bind values (except the root's).
    """
    bones = mirror_bones(skeleton, plane) if bones is None else bones
    if bones is None:
        raise ValueError("the skeleton is not mirror-symmetric")
    axis, coord = int(plane[0]), float(plane[1])
    M = np.eye(4)
    M[axis, axis] = -1.0
    M[axis, 3] = 2.0 * coord
    bind = skeleton.compute_world_transforms(None)
    posed = skeleton.compute_world_transforms(pose)
    skin = posed @ np.linalg.inv(bind)
    world = np.empty_like(bind)
    for b in range(len(bones)):
        world[bones[b]] = M @ skin[b] @ M @ bind[bones[b]]
    locals_ = {}
    for b, bone in enumerate(skeleton.bones):
        p = bone.parent_index
        rel = world[b] if p < 0 else np.linalg.inv(world[p]) @ world[b]
        local = np.asarray(bone.local_bind_transform, np.float64).copy()
        local[:3, :3] = _nearest_rotation(rel[:3, :3]) if p >= 0 else rel[:3, :3]
        if p < 0:
            local[:3, 3] = rel[:3, 3]
        locals_[b] = local
    return Pose(name=f"{getattr(pose, 'name', 'pose')} (mirrored)", bone_locals=locals_)


def mirrored_pose_set(skeleton, poses, plane):
    """``(poses, mirror_index)``: ``poses[0]`` (the base pose, its own mirror), then
    the first half of ``poses[1:]`` and their mirror images (an odd one out is dropped).

    None when the skeleton has no mirror map.
    """
    bones = mirror_bones(skeleton, plane)
    if bones is None or len(poses) < 3:
        return None
    half = (len(poses) - 1) // 2
    first = list(poses[1:1 + half])
    out = [poses[0]] + first + [mirror_pose(skeleton, p, plane, bones) for p in first]
    index = np.r_[0, np.arange(1 + half, 1 + 2 * half), np.arange(1, 1 + half)]
    return out, index
