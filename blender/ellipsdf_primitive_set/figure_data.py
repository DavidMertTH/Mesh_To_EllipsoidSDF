"""The character inside an ``.ellipsdf`` file, as Blender needs it (no ``bpy``).

An ``.ellipsdf`` file (EllipSDF app: Export → Export for Blender) is a
primitive set plus a ``figure`` block: skeleton bind transforms, the skin's
inverse bind matrices, the bind-pose mesh with up to four influences per vertex
and one baked motion (parent-relative T, R xyzw, S per frame and bone).

Blender bones cannot carry scale in their rest matrices, and the app's bones
may (e.g. a Mixamo hips bone with the FBX unit scale).  The rest pose therefore
uses the scale-free bind matrices ``N(inverse(inverse_bind))`` and every frame
the scale-free world matrices of the motion; with the same bone scale in bind
and motion, ``pose @ inverse(rest)`` equals the app's skinning matrix
``world @ inverse_bind`` exactly.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np

FIGURE_FORMAT = "ellipsdf-figure"
SUPPORTED_VERSION = 1


class FigureError(ValueError):
    """The file's figure block cannot be used."""


@dataclass
class FigureData:
    names: list
    parents: np.ndarray            # (B,) int, -1 for roots
    inverse_binds: np.ndarray      # (B, 4, 4)
    positions: np.ndarray          # (V, 3) bind pose, set coordinates
    triangles: np.ndarray          # (F, 3)
    joints: np.ndarray             # (V, K)
    weights: np.ndarray            # (V, K)
    fps: float
    motion_t: np.ndarray           # (N, B, 3)
    motion_r: np.ndarray           # (N, B, 4) xyzw
    motion_s: np.ndarray           # (N, B, 3)
    clip_name: str
    name: str

    @property
    def frame_count(self) -> int:
        return len(self.motion_t)


def _decode(text, dtype, count, label):
    try:
        raw = base64.b64decode(text or "", validate=True)
    except (ValueError, TypeError) as exc:
        raise FigureError(f"{label}: not base64") from exc
    dtype = np.dtype(dtype)
    if len(raw) != count * dtype.itemsize:
        raise FigureError(f"{label}: expected {count} values, found {len(raw) / dtype.itemsize:g}")
    values = np.frombuffer(raw, dtype=dtype.newbyteorder("<"))
    values = values.astype(np.dtype(dtype))
    if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
        raise FigureError(f"{label} has non-finite values")
    return values


def _list(values, count, label):
    array = np.asarray(values if values is not None else [], dtype=np.float64).reshape(-1)
    if array.size != count or not np.isfinite(array).all():
        raise FigureError(f"{label}: expected {count} finite values")
    return array


def parse_figure(data: dict) -> FigureData | None:
    """The figure of a parsed ``.ellipsdf`` file, or None for a plain primitive set."""
    figure = data.get("figure") if isinstance(data, dict) else None
    if figure is None:
        return None
    if not isinstance(figure, dict) or figure.get("format") != FIGURE_FORMAT:
        raise FigureError("The file's figure block is not an EllipSDF figure")
    version = figure.get("version")
    if type(version) is not int or not 1 <= version <= SUPPORTED_VERSION:
        raise FigureError(f"Figure version {version!r} is newer than this add-on; update it")
    if figure.get("coordinate_system") != "right_hand_y_up":
        raise FigureError(f"Unsupported figure coordinate system {figure.get('coordinate_system')!r}")
    bones = data.get("bones")
    if not isinstance(bones, list) or not bones:
        raise FigureError("The file has no skeleton")
    count = len(bones)
    if figure.get("bone_count") != count:
        raise FigureError("The figure's skeleton does not match the primitive set")
    names = [str(b.get("name") or f"bone {i}") for i, b in enumerate(bones)]
    if len(set(names)) != count:
        raise FigureError("Bone names must be unique")
    parents = np.array([int(b.get("parent_index", -1)) for b in bones], dtype=np.int64)
    if np.any(parents >= count) or np.any(parents == np.arange(count)):
        raise FigureError("A bone has an invalid parent")
    inverse_binds = _list(figure.get("inverse_binds"), count * 16, "inverse_binds").reshape(count, 4, 4)

    mesh = figure.get("mesh") or {}
    vertices, faces, k = (int(mesh.get(key) or 0) for key in ("vertex_count", "triangle_count", "influences"))
    if vertices < 1 or faces < 1 or k < 1:
        raise FigureError("The figure has no mesh")
    positions = _decode(mesh.get("positions"), np.float32, vertices * 3, "positions").reshape(vertices, 3)
    triangles = _decode(mesh.get("triangles"), np.uint32, faces * 3, "triangles").reshape(faces, 3)
    joints = _decode(mesh.get("joints"), np.uint16, vertices * k, "joints").reshape(vertices, k)
    weights = _decode(mesh.get("weights"), np.float32, vertices * k, "weights").reshape(vertices, k)
    if triangles.max() >= vertices:
        raise FigureError("A triangle refers to a missing vertex")
    if joints.max() >= count:
        raise FigureError("A vertex refers to a missing bone")

    animation = figure.get("animation") or {}
    frames = int(animation.get("frame_count") or 0)
    fps = float(animation.get("fps") or 0.0)
    if frames < 1 or fps <= 0:
        raise FigureError("The figure has no motion frames")
    motion_t = _decode(animation.get("translations"), np.float32, frames * count * 3, "motion translations")
    motion_r = _decode(animation.get("rotations"), np.float32, frames * count * 4, "motion rotations")
    motion_s = _decode(animation.get("scales"), np.float32, frames * count * 3, "motion scales")
    return FigureData(
        names=names, parents=parents, inverse_binds=inverse_binds,
        positions=positions.astype(np.float64), triangles=triangles.astype(np.int64),
        joints=joints.astype(np.int64), weights=weights.astype(np.float64), fps=fps,
        motion_t=motion_t.reshape(frames, count, 3).astype(np.float64),
        motion_r=motion_r.reshape(frames, count, 4).astype(np.float64),
        motion_s=motion_s.reshape(frames, count, 3).astype(np.float64),
        clip_name=str(animation.get("name") or "Motion"),
        name=str(figure.get("name") or "figure"),
    )


# ── matrices ────────────────────────────────────────────────────────────────

def compose(t, r, s) -> np.ndarray:
    """``(..., 4, 4)`` from T ``(..., 3)``, R xyzw ``(..., 4)`` and S ``(..., 3)``."""
    q = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = (q[..., i] for i in range(4))
    rot = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)
    out = np.zeros(q.shape[:-1] + (4, 4))
    out[..., :3, :3] = rot * s[..., None, :]
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def unscaled(matrices) -> np.ndarray:
    """The matrices with unit-length rotation columns (scale removed, translation kept)."""
    out = np.array(matrices, dtype=np.float64, copy=True)
    norms = np.linalg.norm(out[..., :3, :3], axis=-2, keepdims=True)
    out[..., :3, :3] /= np.maximum(norms, 1e-12)
    return out


def bone_order(parents) -> list:
    """Bone indices with every parent before its children."""
    order, placed = [], set()
    pending = list(range(len(parents)))
    while pending:
        rest = [i for i in pending if parents[i] >= 0 and parents[i] not in placed]
        ready = [i for i in pending if i not in rest]
        if not ready:
            raise FigureError("The skeleton has a parent cycle")
        order += ready
        placed.update(ready)
        pending = rest
    return order


def world_matrices(parents, local) -> np.ndarray:
    """World ``(..., B, 4, 4)`` from parent-relative ``(..., B, 4, 4)``."""
    world = np.empty_like(local)
    for i in bone_order(parents):
        p = parents[i]
        world[..., i, :, :] = local[..., i, :, :] if p < 0 else world[..., p, :, :] @ local[..., i, :, :]
    return world


def relative(parents, world) -> np.ndarray:
    """Parent-relative matrices of world matrices (roots: unchanged)."""
    local = np.empty_like(world)
    for i in range(len(parents)):
        p = parents[i]
        local[..., i, :, :] = world[..., i, :, :] if p < 0 else np.linalg.inv(world[..., p, :, :]) @ world[..., i, :, :]
    return local


def rest_matrices(figure: FigureData) -> np.ndarray:
    """Armature-space rest matrices ``(B, 4, 4)`` without scale: the skin's bind pose."""
    return unscaled(np.linalg.inv(figure.inverse_binds))


def pose_bases(figure: FigureData) -> np.ndarray:
    """Blender ``matrix_basis`` per frame and bone ``(N, B, 4, 4)`` that reproduce the motion."""
    world = unscaled(world_matrices(figure.parents, compose(figure.motion_t, figure.motion_r, figure.motion_s)))
    pose_local = relative(figure.parents, world)
    rest_local = relative(figure.parents, rest_matrices(figure))
    return np.linalg.inv(rest_local)[None] @ pose_local


def bone_lengths(figure: FigureData, rest: np.ndarray) -> np.ndarray:
    """Display length per bone: to its nearest child, else half its parent's (≥ 1 % of the height)."""
    heads = rest[:, :3, 3]
    height = float(np.ptp(figure.positions, axis=0).max()) or 1.0
    floor = 0.01 * height
    lengths = np.zeros(len(heads))
    for i in range(len(heads)):
        children = np.flatnonzero(figure.parents == i)
        distances = np.linalg.norm(heads[children] - heads[i], axis=1) if len(children) else []
        distances = [d for d in distances if d > floor]
        lengths[i] = min(distances) if distances else 0.0
    for i in bone_order(figure.parents):
        if lengths[i] <= floor:
            p = figure.parents[i]
            lengths[i] = max(0.5 * lengths[p], floor) if p >= 0 else max(0.05 * height, floor)
    return lengths


def skinned_positions(figure: FigureData, frame: int) -> np.ndarray:
    """The app's LBS of the bind mesh at *frame* (reference for checks)."""
    world = world_matrices(figure.parents, compose(figure.motion_t[frame], figure.motion_r[frame],
                                                   figure.motion_s[frame]))
    skin = world @ figure.inverse_binds
    homogeneous = np.c_[figure.positions, np.ones(len(figure.positions))]
    out = np.zeros_like(figure.positions)
    for k in range(figure.joints.shape[1]):
        moved = np.einsum("vij,vj->vi", skin[figure.joints[:, k]], homogeneous)[:, :3]
        out += figure.weights[:, k:k + 1] * moved
    return out


def quaternions_wxyz(rotations) -> np.ndarray:
    """Unit quaternions ``(..., 4)`` (w, x, y, z) of rotation matrices ``(..., 3, 3)``."""
    m = np.asarray(rotations, dtype=np.float64)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    candidates = np.stack([
        np.stack([1 + trace, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                  m[..., 1, 0] - m[..., 0, 1]], -1),
        np.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                  m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0],
                  1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
        np.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0],
                  m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1),
    ], -2)                                                    # (..., 4 candidates, 4)
    pick = np.argmax(np.stack([trace, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], -1), axis=-1)
    q = np.take_along_axis(candidates, pick[..., None, None], axis=-2)[..., 0, :]
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return np.where(q[..., :1] < 0, -q, q)


def basis_channels(bases):
    """Location, rotation (w, x, y, z; continuous over frames) and scale of ``(N, B, 4, 4)``."""
    location = bases[..., :3, 3]
    scale = np.linalg.norm(bases[..., :3, :3], axis=-2)
    rotation = quaternions_wxyz(bases[..., :3, :3] / np.maximum(scale[..., None, :], 1e-12))
    for f in range(1, len(rotation)):
        flip = np.sum(rotation[f] * rotation[f - 1], axis=-1) < 0
        rotation[f, flip] *= -1.0
    return location, rotation, scale
