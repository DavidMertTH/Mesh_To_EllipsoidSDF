"""Drag-and-drop figure files for Unity and Blender (``.ellipsdf``).

An ``.ellipsdf`` file is a complete primitive set (``primitive_set_io``) with
one extra top-level block, ``figure``: the skinned character and one baked
motion.  Readers of plain primitive sets ignore that block, so the same file
also opens in the app, in Unity's ``EllipSDFPrimitiveSet`` and in the Blender
add-on's set import.

``figure`` holds

* ``bind_translations`` / ``bind_rotations`` / ``bind_scales``: every bone's
  parent-relative bind transform as T, R (xyzw), S, flat lists;
* ``inverse_binds``: the skin's inverse bind matrices (row-major 4x4, flat);
* ``mesh``: bind-pose positions, triangles and up to four skin influences per
  vertex (base64, little-endian float32 / uint32 / uint16);
* ``animation``: per frame and bone the parent-relative T, R (xyzw), S
  (base64 float32, frame-major), sampled at ``fps``; the last frame equals the
  first, so the motion loops.

Everything stays in the set's coordinate system (right-handed, Y up, the app's
units).  Unity's importer mirrors X like its own FBX import; Blender keeps the
data and turns the armature object Z-up.

Unity: ``EllipSDFFigureImporter`` turns the file into a prefab (bones,
skinned mesh, legacy Animation, placed primitives).  Blender: the add-on's file
handler builds armature, mesh and action and imports the primitives onto them.
"""

from __future__ import annotations

import base64

import numpy as np

from bone_ellipsoid_mapper import BoneLocalEllipsoids
from morph_function import JointFunctionModel
from primitive_set_io import (
    _dump, _floats, primitive_set_from_json, primitive_set_to_json, write_text_atomic,
)
from skeleton import Pose, mat4_decompose

FIGURE_FORMAT = "ellipsdf-figure"
FIGURE_VERSION = 1
EXTENSION = ".ellipsdf"
FILE_FILTER = "EllipSDF figure (*.ellipsdf)"
MAX_INFLUENCES = 4
DEFAULT_FPS = 30.0
MAX_SECONDS = 60.0


def _b64(array, dtype) -> str:
    values = np.asarray(array)
    if np.issubdtype(np.dtype(dtype), np.floating) and not np.isfinite(values).all():
        raise ValueError("Figure values must be finite")
    data = np.ascontiguousarray(values.reshape(-1).astype(np.dtype(dtype).newbyteorder("<")))
    return base64.b64encode(data.tobytes()).decode("ascii")


def decode_array(text: str, dtype, shape) -> np.ndarray:
    """Inverse of the base64 fields (used by tests and the Blender add-on's twin)."""
    raw = np.frombuffer(base64.b64decode(text), dtype=np.dtype(dtype).newbyteorder("<"))
    return raw.astype(np.dtype(dtype)).reshape(shape)


def _top_influences(joints, weights, keep=MAX_INFLUENCES):
    """The *keep* strongest influences per vertex, renormalized (Unity's default skin quality)."""
    joints = np.asarray(joints, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if joints.ndim == 1:
        joints, weights = joints[:, None], weights[:, None]
    if joints.shape[1] > keep:
        order = np.argsort(-weights, axis=1)[:, :keep]
        joints = np.take_along_axis(joints, order, axis=1)
        weights = np.take_along_axis(weights, order, axis=1)
    elif joints.shape[1] < keep:
        pad = keep - joints.shape[1]
        joints = np.pad(joints, ((0, 0), (0, pad)))
        weights = np.pad(weights, ((0, 0), (0, pad)))
    weights = np.where(weights > 0, weights, 0.0)
    total = weights.sum(axis=1, keepdims=True)
    weights = np.where(total > 1e-12, weights / np.maximum(total, 1e-12), 0.0)
    weights[total[:, 0] <= 1e-12, 0] = 1.0          # unweighted vertex: first bone keeps it
    joints = np.where(weights > 0, joints, 0)
    return joints, weights


def _trs(matrices):
    """T (n,3), R xyzw (n,4) and S (n,3) of parent-relative matrices; quaternions keep w ≥ 0."""
    t, r, s = [], [], []
    for matrix in matrices:
        translation, rotation, scale = mat4_decompose(matrix)
        rotation = np.asarray(rotation, dtype=np.float64)
        rotation /= max(np.linalg.norm(rotation), 1e-12)
        t.append(translation)
        r.append(rotation if rotation[3] >= 0 else -rotation)
        s.append(scale)
    return np.array(t), np.array(r), np.array(s)


def _pose_locals(skeleton, pose: Pose | None):
    bind = [bone.local_bind_transform for bone in skeleton.bones]
    if pose is None:
        return bind
    return [np.asarray(pose.bone_locals.get(i, bind[i]), dtype=np.float64) for i in range(len(bind))]


def _slerp_rows(a, b, w):
    """Shortest-path slerp of quaternion rows (as ``skeleton.quat_slerp``, per row)."""
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin = np.sin(theta)
    near = dot > 0.9995
    safe = np.where(near, 1.0, sin)
    wa = np.where(near, 1.0 - w, np.sin((1.0 - w) * theta) / safe)
    wb = np.where(near, w, np.sin(w * theta) / safe)
    out = wa * a + wb * b
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


def bake_track(skeleton, track, fps=DEFAULT_FPS, max_seconds=MAX_SECONDS):
    """Per-frame T, R, S ``(F, B, ·)`` of *track* (None: one bind-pose frame), name and frame rate.

    Samples like ``AnimationTrack.pose_at`` (TRS blend of neighbouring keys,
    optional smoothstep), but decomposes every key only once.  The frame rate
    is *fps* adjusted so that the frames span the track exactly.
    """
    if track is None or len(getattr(track, "poses", [])) < 2 or track.duration <= 0:
        t, r, s = _trs(_pose_locals(skeleton, None))
        return t[None], r[None], s[None], "Bind pose", float(fps)
    keys = [_trs(_pose_locals(skeleton, pose)) for pose in track.poses]
    key_t = np.array([k[0] for k in keys])
    key_r = np.array([k[1] for k in keys])
    key_s = np.array([k[2] for k in keys])
    duration = min(float(track.duration), float(max_seconds))
    count = max(2, int(round(duration * fps)) + 1)
    # The track loops: its last frame is its first (a cut-off track jumps back).
    times = np.linspace(0.0, duration, count)[:-1]
    frame = np.array([track.frame_at(float(x)) for x in times])
    i0 = np.floor(frame).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(track.poses) - 1)
    w = frame - i0
    if getattr(track, "ease", False):
        w = w * w * (3 - 2 * w)
    w = w[:, None, None]
    t = (1 - w) * key_t[i0] + w * key_t[i1]
    s = (1 - w) * key_s[i0] + w * key_s[i1]
    r = _slerp_rows(key_r[i0], key_r[i1], w)
    t = np.concatenate([t, key_t[:1]])
    s = np.concatenate([s, key_s[:1]])
    r = np.concatenate([r, key_r[:1]])
    for f in range(1, len(r)):                       # continuous signs for interpolation
        flip = np.sum(r[f] * r[f - 1], axis=1) < 0
        r[f, flip] *= -1.0
    return t, r, s, str(track.name), (count - 1) / duration


def figure_to_json(rigged, track=None, *, fps=DEFAULT_FPS, max_seconds=MAX_SECONDS) -> dict:
    """The ``figure`` block for *rigged* and one baked *track* (an ``AnimationTrack`` or None)."""
    skeleton = rigged.skeleton
    vertices = np.asarray(rigged.vertices, dtype=np.float64)
    faces = np.asarray(rigged.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("The rig has no mesh to export")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("The rig mesh has no triangles to export")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("The rig mesh has triangles with missing vertices")
    joints, weights = _top_influences(rigged.skin_joints, rigged.skin_weights)
    if joints.shape[0] != len(vertices):
        raise ValueError("The skin weights do not match the mesh")
    if joints.max() >= skeleton.num_bones:
        raise ValueError("The skin refers to a missing bone")
    bind_t, bind_r, bind_s = _trs(_pose_locals(skeleton, None))
    inverse_binds = np.array([np.asarray(bone.inverse_bind_matrix, dtype=np.float64)
                              for bone in skeleton.bones])
    anim_t, anim_r, anim_s, clip, fps = bake_track(skeleton, track, fps, max_seconds)
    frames = len(anim_t)
    return {
        "format": FIGURE_FORMAT,
        "version": FIGURE_VERSION,
        "name": str(getattr(rigged, "mesh_name", "") or "figure"),
        "coordinate_system": "right_hand_y_up",
        "bone_count": int(skeleton.num_bones),
        "bind_translations": _floats(bind_t),
        "bind_rotations": _floats(bind_r),
        "bind_scales": _floats(bind_s),
        "inverse_binds": _floats(inverse_binds),
        "mesh": {
            "vertex_count": int(len(vertices)),
            "triangle_count": int(len(faces)),
            "influences": MAX_INFLUENCES,
            "positions": _b64(vertices, np.float32),
            "triangles": _b64(faces, np.uint32),
            "joints": _b64(joints, np.uint16),
            "weights": _b64(weights, np.float32),
        },
        "animation": {
            "name": clip,
            "fps": float(fps),
            "frame_count": int(frames),
            "duration": float((frames - 1) / fps) if frames > 1 else 0.0,
            "loop": frames > 1,
            "translations": _b64(anim_t, np.float32),
            "rotations": _b64(anim_r, np.float32),
            "scales": _b64(anim_s, np.float32),
        },
    }


def figure_bundle_to_json(rigged, base: BoneLocalEllipsoids, *, base_pose: Pose | None = None,
                          curves: JointFunctionModel | None = None, track=None,
                          fps=DEFAULT_FPS) -> dict:
    data = primitive_set_to_json(rigged, base, base_pose=base_pose, curves=curves)
    if data["coordinate_system"] != "right_hand_y_up":
        raise ValueError("Figures can only be exported from rigs loaded in the app (not from Unity's live rig)")
    data["figure"] = figure_to_json(rigged, track, fps=fps)
    return data


def save_figure_bundle(path, rigged, base: BoneLocalEllipsoids, *, base_pose: Pose | None = None,
                       curves: JointFunctionModel | None = None, track=None, fps=DEFAULT_FPS):
    """Write an ``.ellipsdf`` file; the primitive set inside must reopen first."""
    data = figure_bundle_to_json(rigged, base, base_pose=base_pose, curves=curves, track=track, fps=fps)
    primitive_set_from_json(rigged, data)
    return write_text_atomic(path, _dump(data) + "\n")


def describe(data: dict) -> str:
    figure = data.get("figure") or {}
    mesh = figure.get("mesh") or {}
    animation = figure.get("animation") or {}
    seconds = float(animation.get("duration") or 0.0)
    motion = (f"{animation.get('name', 'motion')} ({seconds:.0f} s)" if seconds > 0
              else "no motion")
    curves = "joint functions" if data.get("curves") else "no joint functions"
    return (f"{data.get('count', 0)} primitives · {curves} · "
            f"{mesh.get('vertex_count', 0):,} vertices · {motion}")
