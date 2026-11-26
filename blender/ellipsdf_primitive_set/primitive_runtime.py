"""Place a primitive set on a Blender armature and evaluate it per frame.

Pure NumPy (no ``bpy``): Blender hands in armature-space bone matrices
(``Bone.matrix_local`` for the rest pose, ``PoseBone.matrix`` for the current
pose) and gets back armature-space primitives.  This keeps the math testable
against the app's reference outside Blender.

Binding
    The file's bones live in the app's model space (Y-up, normalized units),
    Blender's in armature space (usually Z-up, centimetres or metres), and
    Blender's bone axes differ from the file's (Blender bones point along +Y;
    the FBX importer may reorient them).  The binding therefore measures

    * one similarity ``S`` (rotation, uniform scale, translation) from the
      file's bind joint positions to Blender's rest heads, and whether the file
      must be mirrored first (Unity-space files are left-handed);
    * per bone the fixed offset ``C_j = inverse(rest_j) @ S @ bind_world_j``
      from Blender's bone frame to the file's bone frame.

Per frame (same math as the app and Unity's ``EllipSDFPrimitiveSet``)
    * joint inputs: the bone's rotation since the rest pose, relative to its
      file parent, expressed in the file's bone frame and convention, then
      ``q = inverse(curve_base) * bind_local * since_rest`` (canonical w >= 0)
      and the 13 polynomial features of ``q``;
    * curves: ``delta = clip(x @ weights + bias, low, high)`` with ``x`` the
      features of the curve's joints (neural curves first apply their tanh
      layer: ``x = tanh(x @ hidden_weights + hidden_bias)``) gives centre/size,
      log radii, rotation log and log exponents offsets;
    * skinning: the bone-local centre goes to the rest pose through
      ``S @ bind_world``, then follows its attachment bones like a skinned
      vertex; the rotation blends the attachment bones' rotations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .primitive_set_data import (EPS_MAX, EPS_MIN, FEATURES_PER_JOINT, OUTPUTS, PrimitiveSetData,
                                 canonical_bone_name)

MIRROR_X = np.diag([-1.0, 1.0, 1.0, 1.0])
_LOG_EPS_MIN, _LOG_EPS_MAX = np.log(EPS_MIN), np.log(EPS_MAX)


class BindingError(ValueError):
    """The primitive set cannot be placed on this armature."""


# ── quaternions [x, y, z, w] ────────────────────────────────────────────────

def quat_multiply(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + bw * ax + ay * bz - az * by,
                     aw * by + bw * ay + az * bx - ax * bz,
                     aw * bz + bw * az + ax * by - ay * bx,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def quat_conjugate(q):
    return np.asarray(q, dtype=np.float64) * np.array([-1.0, -1.0, -1.0, 1.0])


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    identity = np.zeros_like(q)
    identity[..., 3] = 1.0
    return np.where(norm > 1e-12, q / np.maximum(norm, 1e-300), identity)


def mirror_quaternions(q):
    """Reflection across X maps a rotation (x, y, z, w) to (x, -y, -z, w); its own inverse."""
    return np.asarray(q, dtype=np.float64) * np.array([1.0, -1.0, -1.0, 1.0])


def canonical_quaternions(q):
    """w >= 0; at a half turn the sign follows x, then y, then z (as the app and Unity)."""
    q = quat_normalize(q)
    epsilon = 1e-7
    x, y, z, w = np.moveaxis(q, -1, 0)
    half_turn = np.abs(w) <= epsilon
    xyz_negative = ((x < 0) | ((np.abs(x) <= epsilon) & (y < 0))
                    | ((np.abs(x) <= epsilon) & (np.abs(y) <= epsilon) & (z < 0)))
    negate = np.where(half_turn, xyz_negative, w < 0)
    return np.where(negate[..., None], -q, q)


def rotation_exp(v):
    v = np.asarray(v, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    factor = np.divide(np.sin(angle * 0.5), angle, out=np.full_like(angle, 0.5), where=angle > 1e-12)
    return np.concatenate((v * factor, np.cos(angle * 0.5)), axis=-1)


def quat_from_matrices(m):
    """Unit quaternions of proper rotation matrices ``(..., 3, 3)``."""
    m = np.asarray(m, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i, r in enumerate(m):
        t = trace[i]
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-300)) * 2
            q[i] = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-300)) * 2
            q[i] = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = np.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-300)) * 2
            q[i] = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return quat_normalize(q).reshape(shape + (4,))


def matrices_from_quat(q):
    x, y, z, w = np.moveaxis(quat_normalize(q), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def polar_rotations(m):
    """Proper rotation part (no scale/shear) of ``(..., 3, 3)`` or ``(..., 4, 4)`` matrices."""
    m = np.asarray(m, dtype=np.float64)[..., :3, :3]
    u, _s, vh = np.linalg.svd(m)
    correction = np.broadcast_to(np.eye(3), u.shape).copy()
    correction[..., 2, 2] = np.linalg.det(u @ vh)
    return u @ correction @ vh


def joint_features(q):
    """The 13 polynomial features of canonical joint quaternions ``(..., 4)``."""
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    return np.stack([x, y, z, w - 1, x * x, y * y, z * z, x * y, x * z, y * z,
                     x ** 3, y ** 3, z ** 3], axis=-1)


def similarity_fit(source, target):
    """Least-squares ``target ≈ s * R @ source + t`` (Umeyama, proper rotation).

    Returns ``(scale, rotation, translation, rms)``.
    """
    x = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    spread = np.linalg.svd(xc, compute_uv=False)
    if len(x) < 3 or spread[0] <= 1e-12 or spread[1] <= 1e-6 * spread[0]:
        raise BindingError("Too few matching bones to measure scale and orientation "
                           "(need at least three joints that are not on one line)")
    u, d, vh = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.eye(3)
    sign[2, 2] = 1.0 if np.linalg.det(u) * np.linalg.det(vh) > 0 else -1.0
    rotation = u @ sign @ vh
    scale = float(np.trace(np.diag(d) @ sign) / np.mean(np.sum(xc * xc, axis=1)))
    translation = my - scale * rotation @ mx
    residual = y - (scale * x @ rotation.T + translation)
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return scale, rotation, translation, rms


# ── binding ─────────────────────────────────────────────────────────────────

CONVERSIONS = ("AUTO", "MIRROR_X", "NONE")


def match_bones(file_names, blender_names):
    """File bone index -> Blender bone index (exact name, else unique name without namespace)."""
    exact = {name: i for i, name in enumerate(blender_names)}
    short = {}
    for i, name in enumerate(blender_names):
        short.setdefault(canonical_bone_name(name), []).append(i)
    mapping = np.full(len(file_names), -1, dtype=np.int64)
    used = set()
    for j, name in enumerate(file_names):
        index = exact.get(name)
        if index is None:
            candidates = short.get(canonical_bone_name(name), [])
            index = candidates[0] if len(candidates) == 1 else None
        if index is not None and index not in used:
            mapping[j] = index
            used.add(index)
    return mapping


@dataclass
class BindingReport:
    mapped: int
    total: int
    missing: list[str]
    mirrored: bool
    mirror_source: str          # "measured", "file", "set by hand"
    scale: float                # Blender armature units per file unit
    residual: float             # rms joint distance after the fit, armature units
    relative_residual: float    # residual / skeleton size
    other_residual: float       # residual of the other mirror choice (nan if not measured)
    warnings: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = [f"Bones: {self.mapped}/{self.total} found."]
        if self.missing:
            shown = ", ".join(self.missing[:8]) + (f" … (+{len(self.missing) - 8})" if len(self.missing) > 8 else "")
            lines.append(f"Missing bones: {shown}")
        mirror = "Mirror X" if self.mirrored else "no mirror"
        lines.append(f"Coordinates: {mirror} ({self.mirror_source}); scale {self.scale:.4g} "
                     f"armature units per file unit.")
        lines.append(f"Joint positions match to {self.relative_residual:.2%} of the skeleton size.")
        lines.extend(self.warnings)
        return lines


class Binding:
    """A primitive set bound to one armature's rest pose."""

    def __init__(self, data: PrimitiveSetData, blender_names, rest_matrices, conversion: str = "AUTO"):
        if conversion not in CONVERSIONS:
            raise BindingError(f"Unknown coordinate conversion {conversion!r}")
        self.data = data
        rest = np.asarray(rest_matrices, dtype=np.float64).reshape(-1, 4, 4)
        self.blender_names = list(blender_names)
        if len(self.blender_names) != len(rest):
            raise BindingError("Bone names and rest matrices differ in length")
        self.rest_signature = rest.copy()
        self.blender_index = match_bones(data.bone_names, self.blender_names)
        mapped = np.flatnonzero(self.blender_index >= 0)
        if not len(mapped):
            raise BindingError(f"None of the {data.bone_count} bones of the set exist in this armature "
                               "(select the armature of the model the set was saved from)")

        # Similarity file model space -> armature space, with or without mirroring the file.
        heads = rest[self.blender_index[mapped], :3, 3]
        file_heads = data.bind_world[mapped, :3, 3]
        fits = {mirror: similarity_fit(file_heads * ([-1.0, 1.0, 1.0] if mirror else 1.0), heads)
                for mirror in (False, True)}
        size = float(np.max(np.linalg.norm(heads - heads.mean(axis=0), axis=1))) or 1.0
        hint = data.coordinate_system == "unity_world"
        if conversion == "MIRROR_X":
            mirrored, source_text = True, "set by hand"
        elif conversion == "NONE":
            mirrored, source_text = False, "set by hand"
        elif abs(fits[True][3] - fits[False][3]) > 1e-3 * size:
            mirrored, source_text = fits[True][3] < fits[False][3], "measured"
        else:
            mirrored, source_text = hint, f"from file: {data.coordinate_system}"
        scale, rotation, translation, rms = fits[mirrored]
        if scale <= 0:
            raise BindingError("Could not measure the armature scale")
        self.mirrored = mirrored
        self.scale = scale

        similarity = np.eye(4)
        similarity[:3, :3] = scale * rotation
        similarity[:3, 3] = translation
        self.similarity = similarity
        mirror = MIRROR_X if mirrored else np.eye(4)
        bind = mirror @ data.bind_world @ mirror                 # right-handed file bone frames
        self.mesh_bind = similarity @ bind                       # file bone frames in armature space (rest)
        self.mesh_bind_rotation = quat_from_matrices(polar_rotations(self.mesh_bind))

        count = data.bone_count
        self.rest = np.tile(np.eye(4), (count, 1, 1))
        self.rest[mapped] = rest[self.blender_index[mapped]]
        self.rest_inverse = np.linalg.inv(self.rest)
        self.rest_rotation = quat_from_matrices(polar_rotations(self.rest))
        offsets = self.rest_inverse @ self.mesh_bind             # Blender bone frame -> file bone frame
        self.offset_rotation = quat_from_matrices(polar_rotations(offsets))
        parents = np.asarray(data.bone_parents, dtype=np.int64)
        self.parent = np.where((parents >= 0) & (self.blender_index[np.maximum(parents, 0)] >= 0), parents, -1)
        self.mapped = self.blender_index >= 0
        self.curve_adjust = quat_multiply(quat_conjugate(data.curve_base_rotation), data.bind_local_rotation)

        # Primitives in the right-handed file convention.
        self.centers = data.centers * ([-1.0, 1.0, 1.0] if mirrored else 1.0)
        self.rotations = mirror_quaternions(data.rotations) if mirrored else data.rotations.copy()
        self.log_radii = np.log(data.radii)
        self.log_exponents = np.log(np.clip(data.exponents, EPS_MIN, EPS_MAX))
        self.superquadric = data.primitive_type == "superquadric"
        self.curve_size = (np.array([c.size for c in data.curves]) if data.curves
                           else np.zeros(data.count))

        missing = [data.bone_names[j] for j in np.flatnonzero(~self.mapped)]
        warnings = []
        relative = rms / size
        if relative > 0.02:
            warnings.append("Warning: the joint positions do not match well; the armature's rest pose "
                            "may differ from the model's bind pose, or this is another model.")
        unmapped_primary = int(np.sum(~self.mapped[data.primary]))
        if unmapped_primary:
            warnings.append(f"{unmapped_primary} primitives belong to missing bones and stay at the rest pose.")
        if data.curves:
            inputs = {int(j) for c in data.curves for j in c.joints}
            lost = sorted(j for j in inputs if not self.mapped[j])
            if lost:
                warnings.append(f"{len(lost)} curve input joints are missing; they stay at the base pose.")
        other = fits[not mirrored][3]
        self.report = BindingReport(
            mapped=int(len(mapped)), total=count, missing=missing, mirrored=mirrored,
            mirror_source=source_text, scale=scale, residual=rms, relative_residual=relative,
            other_residual=other, warnings=warnings)

    # ── helpers ──
    def rest_changed(self, rest_matrices, tolerance=1e-5) -> bool:
        rest = np.asarray(rest_matrices, dtype=np.float64).reshape(-1, 4, 4)
        if rest.shape != self.rest_signature.shape:
            return True
        scale = max(1.0, float(np.abs(self.rest_signature).max()))
        return not np.allclose(rest, self.rest_signature, rtol=0.0, atol=tolerance * scale)

    def file_pose(self, pose_matrices):
        """File bone world matrices for a Blender pose, in the right-handed (mirrored) file frame."""
        pose = self._bone_matrices(pose_matrices)
        world = np.linalg.inv(self.similarity) @ pose @ self.rest_inverse @ self.mesh_bind
        return world

    def _bone_matrices(self, pose_matrices):
        pose = np.asarray(pose_matrices, dtype=np.float64).reshape(-1, 4, 4)
        out = self.rest.copy()
        mapped = np.flatnonzero(self.mapped)
        out[mapped] = pose[self.blender_index[mapped]]
        return out

    # ── per frame ──
    def joint_quaternions(self, pose_matrices) -> np.ndarray:
        """Canonical curve inputs ``q`` per file bone (identity-feature bones get w = 1)."""
        pose = self._bone_matrices(pose_matrices)
        current = quat_from_matrices(polar_rotations(pose))
        rest = self.rest_rotation
        identity = np.array([0.0, 0.0, 0.0, 1.0])
        has_parent = self.parent >= 0
        parent_current = np.where(has_parent[:, None], current[np.maximum(self.parent, 0)], identity)
        parent_rest = np.where(has_parent[:, None], rest[np.maximum(self.parent, 0)], identity)
        local_current = quat_multiply(quat_conjugate(parent_current), current)
        local_rest = quat_multiply(quat_conjugate(parent_rest), rest)
        since_rest = quat_multiply(quat_conjugate(local_rest), local_current)      # Blender bone frame
        offset = self.offset_rotation
        since_file = quat_multiply(quat_multiply(quat_conjugate(offset), since_rest), offset)
        if self.mirrored:
            since_file = mirror_quaternions(since_file)                             # file convention
        q = canonical_quaternions(quat_multiply(self.curve_adjust, since_file))
        # Missing bones stay at the curves' base pose (zero features), like Unity.
        q[~self.mapped] = identity
        return q

    def deltas(self, pose_matrices) -> np.ndarray:
        """Curve outputs ``(N, 11)`` in the file convention (zeros without curves)."""
        data = self.data
        out = np.zeros((data.count, OUTPUTS))
        if not data.curves:
            return out
        features = joint_features(self.joint_quaternions(pose_matrices))
        features[~self.mapped] = 0.0
        for i, curve in enumerate(data.curves):
            row = np.zeros(OUTPUTS)
            if len(curve.joints) and len(curve.outputs):
                row[curve.outputs] = curve.inputs(features[curve.joints].reshape(-1)) @ curve.weights + curve.bias
            out[i] = np.clip(row, curve.low, curve.high)
        return out

    def evaluate(self, pose_matrices, apply_curves=True, smooth_attachments=True):
        """Armature-space primitives for a pose.

        *pose_matrices* are the armature-space matrices of Blender's bones,
        indexed like the names the binding was built with.  Returns
        ``(centers (N,3), rotations xyzw (N,4), radii (N,3), exponents (N,2))``.
        """
        data = self.data
        count = data.count
        pose = self._bone_matrices(pose_matrices)
        skin = pose @ self.rest_inverse
        skin_rotation = quat_multiply(quat_from_matrices(polar_rotations(pose)),
                                      quat_conjugate(self.rest_rotation))

        delta = self.deltas(pose_matrices) if apply_curves else np.zeros((count, OUTPUTS))
        center_offset = delta[:, :3] * self.curve_size[:, None]
        rotation_log = delta[:, 6:9].copy()
        if self.mirrored:
            center_offset[:, 0] *= -1.0
            rotation_log[:, 1:] *= -1.0
        centers = self.centers + center_offset
        radii = np.exp(self.log_radii + delta[:, 3:6])
        rotations = quat_multiply(self.rotations, rotation_exp(rotation_log))
        if self.superquadric:
            exponents = np.exp(np.clip(self.log_exponents + delta[:, 9:11], _LOG_EPS_MIN, _LOG_EPS_MAX))
        else:
            exponents = np.ones((count, 2))

        primary = data.primary
        bind = self.mesh_bind[primary]
        rest_centers = np.einsum("nij,nj->ni", bind[:, :3, :3], centers) + bind[:, :3, 3]
        if smooth_attachments:
            joints, weights = data.attachment_joints, data.attachment_weights
            moved = (np.einsum("nkij,nj->nki", skin[joints][:, :, :3, :3], rest_centers)
                     + skin[joints][:, :, :3, 3])
            positions = np.einsum("nk,nki->ni", weights, moved)
            quats = skin_rotation[joints]                                   # (N, K, 4)
            sign = np.where(np.sum(quats * quats[:, :1], axis=-1) < 0, -1.0, 1.0)
            blended = quat_normalize(np.einsum("nk,nkq->nq", weights * sign, quats))
        else:
            positions = np.einsum("nij,nj->ni", skin[primary][:, :3, :3], rest_centers) + skin[primary][:, :3, 3]
            blended = skin_rotation[primary]
        orientations = quat_normalize(quat_multiply(quat_multiply(blended, self.mesh_bind_rotation[primary]),
                                                    rotations))
        skin_scale = np.mean(np.linalg.norm(skin[primary][:, :3, :3], axis=1), axis=1)
        radii = radii * (self.scale * skin_scale)[:, None]
        return positions, orientations, radii, exponents
