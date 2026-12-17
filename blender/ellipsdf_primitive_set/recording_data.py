"""Unity scene recordings (``.ellipsdfrec``) without ``bpy``.

Written by ``EllipSDFSceneRecorder.cs`` in the Unity project: animated bodies
and simulation meshes as per-frame vertex positions, primitives (ellipsoids /
superquadrics) as per-frame world position, rotation, half axes and exponents.
All in Unity world space (left-handed, Y up, metres).

Layout (little endian)::

    8 bytes  b"ELLSDFR1"
    uint32   header length
    header   UTF-8 JSON, format "ellipsdf-recording"
    blob     per mesh: uint32 indices, [float32 uv (V,2)], [float32 colours (V,4)],
             float32 positions (frames, V, 3); then float32 primitives (frames, P, 13)

This module reads the file and converts to Blender space (right-handed, Z up):
``(x, y, z) -> (-x, -z, y)``, a reflection, so triangle winding is reversed and
rotations are re-expressed as proper rotations (see ``primitive_transforms``).
It also writes PC2 point caches for Blender's Mesh Cache modifier.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"ELLSDFR1"
FORMAT = "ellipsdf-recording"
VERSION = 1
EXTENSION = ".ellipsdfrec"
PRIMITIVE_FLOATS = 13          # px py pz qx qy qz qw hx hy hz e1 e2 visible

# Unity → Blender: x_b = -x_u, y_b = -z_u, z_b = y_u  (det -1: a reflection)
UNITY_TO_BLENDER = np.array([[-1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0],
                             [0.0, 1.0, 0.0]])


class RecordingError(Exception):
    pass


@dataclass
class RecordingMesh:
    name: str
    kind: str                       # "body" | "simulation"
    path: str
    vertex_count: int
    indices: np.ndarray             # (T, 3) uint32, Unity winding
    uv: np.ndarray | None           # (V, 2)
    colors: np.ndarray | None       # (V, 4)
    submeshes: list[dict]
    frames_offset: int              # absolute file offset of the (frames, V, 3) float32 block
    note: str = ""
    face_colors: np.ndarray | None = None   # (T, 4) linear RGBA per triangle (optional)
    face_colors_name: str = ""

    @property
    def triangles(self) -> np.ndarray:
        """Triangles with Blender winding (the axis conversion mirrors)."""
        return self.indices[:, [0, 2, 1]]

    def triangle_materials(self) -> np.ndarray:
        """Submesh (material slot) index per triangle."""
        slots = np.zeros(len(self.indices), dtype=np.int32)
        for slot, sub in enumerate(self.submeshes):
            start, count = int(sub["start"]) // 3, int(sub["count"]) // 3
            slots[start:start + count] = slot
        return slots


@dataclass
class Recording:
    path: Path
    header: dict
    fps: int
    frame_count: int
    meshes: list[RecordingMesh] = field(default_factory=list)
    primitive_items: list[dict] = field(default_factory=list)
    primitive_offset: int = -1      # absolute file offset of the (frames, P, 13) float32 block

    @property
    def primitive_count(self) -> int:
        return len(self.primitive_items)

    # ── raw access (Unity space) ──────────────────────────────────────────
    def mesh_frames(self, mesh: RecordingMesh, start: int = 0, stop: int | None = None) -> np.ndarray:
        """(stop - start, V, 3) float32 positions in Unity space."""
        stop = self.frame_count if stop is None else min(stop, self.frame_count)
        count = max(0, stop - start)
        values = 3 * mesh.vertex_count
        with open(self.path, "rb") as f:
            f.seek(mesh.frames_offset + 4 * values * start)
            data = np.fromfile(f, dtype="<f4", count=values * count)
        if data.size != values * count:
            raise RecordingError(f"{self.path.name}: '{mesh.name}' frames are truncated")
        return data.reshape(count, mesh.vertex_count, 3)

    def primitive_frames(self) -> np.ndarray:
        """(frames, P, 13) float32 in Unity space."""
        if self.primitive_count == 0:
            return np.zeros((self.frame_count, 0, PRIMITIVE_FLOATS), dtype=np.float32)
        values = PRIMITIVE_FLOATS * self.primitive_count * self.frame_count
        with open(self.path, "rb") as f:
            f.seek(self.primitive_offset)
            data = np.fromfile(f, dtype="<f4", count=values)
        if data.size != values:
            raise RecordingError(f"{self.path.name}: primitive frames are truncated")
        return data.reshape(self.frame_count, self.primitive_count, PRIMITIVE_FLOATS)

    # ── Blender space ─────────────────────────────────────────────────────
    def blender_mesh_frames(self, mesh: RecordingMesh, start: int = 0, stop: int | None = None) -> np.ndarray:
        return unity_points_to_blender(self.mesh_frames(mesh, start, stop))

    def blender_primitives(self):
        """Per frame and primitive: location (F,P,3), rotation wxyz (F,P,4), scale (F,P,3), exponents (F,P,2)."""
        return primitive_transforms(self.primitive_frames())


def unity_points_to_blender(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points)
    out = np.empty(points.shape, dtype=np.float32)
    out[..., 0] = -points[..., 0]
    out[..., 1] = -points[..., 2]
    out[..., 2] = points[..., 1]
    return out


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions (broadcasting)."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


# M R N with N = diag(-1, 1, 1) is a proper rotation that keeps every local axis on
# its own axis (local x flips its sign, which a primitive symmetric in x ignores):
# M R N = (M R Mᵀ)(M N); M R Mᵀ has the quaternion (w, x, z, -y) and M N is +90° about x.
_X90 = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])


def unity_rotations_to_blender(xyzw: np.ndarray) -> np.ndarray:
    """Unity world rotations (xyzw) → Blender object rotations (wxyz), local axes kept."""
    q = np.asarray(xyzw, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(norm > 1e-12, q / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    conjugated = np.stack([q[..., 3], q[..., 0], q[..., 2], -q[..., 1]], axis=-1)
    return _quat_multiply(conjugated, _X90)


def continuous_quaternions(wxyz: np.ndarray) -> np.ndarray:
    """Flip signs along axis 0 (frames) so neighbouring keys never interpolate the long way."""
    out = np.array(wxyz, dtype=np.float64, copy=True)
    for f in range(1, len(out)):
        flip = np.sum(out[f] * out[f - 1], axis=-1) < 0
        out[f, flip] *= -1.0
    return out


def primitive_transforms(frames: np.ndarray):
    """(F, P, 13) Unity primitive frames → location, rotation wxyz, scale (half axes; 0 when hidden), exponents."""
    frames = np.asarray(frames, dtype=np.float64)
    location = unity_points_to_blender(frames[..., 0:3]).astype(np.float64)
    rotation = continuous_quaternions(unity_rotations_to_blender(frames[..., 3:7]))
    visible = (frames[..., 12:13] > 0.5).astype(np.float64)
    scale = np.abs(frames[..., 7:10]) * visible
    exponents = frames[..., 10:12]
    return location, rotation, scale, exponents


def blender_object_matrix(location, rotation_wxyz, scale) -> np.ndarray:
    """4×4 world matrix of a Blender object (for tests; no mathutils)."""
    w, x, y, z = rotation_wxyz
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(scale)[None, :]
    m[:3, 3] = location
    return m


# ── reading ─────────────────────────────────────────────────────────────────

def is_recording(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def read_recording(path) -> Recording:
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise RecordingError(f"{path.name} is not an EllipSDF recording")
        (header_length,) = struct.unpack("<I", f.read(4))
        raw = f.read(header_length)
    if len(raw) != header_length:
        raise RecordingError(f"{path.name}: header is truncated")
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecordingError(f"{path.name}: header is not valid JSON ({exc})") from exc
    if header.get("format") != FORMAT:
        raise RecordingError(f"{path.name}: unknown format {header.get('format')!r}")
    if int(header.get("version", 0)) > VERSION:
        raise RecordingError(f"{path.name}: version {header.get('version')} is newer than this add-on "
                             f"(reads {VERSION}); update the add-on")
    blob = len(MAGIC) + 4 + header_length
    if size < blob + int(header.get("blob_size", 0)):
        raise RecordingError(f"{path.name} is truncated ({size} bytes, header expects "
                             f"{blob + int(header.get('blob_size', 0))}); was Unity still writing it?")

    frames = int(header["frame_count"])
    recording = Recording(path=path, header=header, fps=max(1, int(header.get("fps", 30))), frame_count=frames)
    with open(path, "rb") as f:
        def read(offset, dtype, count):
            f.seek(blob + int(offset))
            data = np.fromfile(f, dtype=dtype, count=count)
            if data.size != count:
                raise RecordingError(f"{path.name}: data block at {offset} is truncated")
            return data

        for entry in header.get("meshes", []):
            v = int(entry["vertex_count"])
            indices = read(entry["indices_offset"], "<u4", int(entry["index_count"]))
            if indices.size % 3 or (indices.size and int(indices.max()) >= v):
                raise RecordingError(f"{path.name}: '{entry.get('name')}' has invalid triangles")
            uv = read(entry["uv_offset"], "<f4", 2 * v).reshape(v, 2) if entry.get("uv_offset", -1) >= 0 else None
            colors = (read(entry["colors_offset"], "<f4", 4 * v).reshape(v, 4)
                      if entry.get("colors_offset", -1) >= 0 else None)
            face_colors = None
            if entry.get("face_colors_offset", -1) >= 0:
                t = indices.size // 3
                face_colors = read(entry["face_colors_offset"], "<f4", 4 * t).reshape(t, 4)
            recording.meshes.append(RecordingMesh(
                name=str(entry.get("name", "Mesh")), kind=str(entry.get("kind", "simulation")),
                path=str(entry.get("path", "")), vertex_count=v,
                indices=indices.reshape(-1, 3), uv=uv, colors=colors,
                submeshes=list(entry.get("submeshes", [])),
                frames_offset=blob + int(entry["frames_offset"]), note=str(entry.get("note", "")),
                face_colors=face_colors, face_colors_name=str(entry.get("face_colors_name", "") or "FaceColor")))
    primitives = header.get("primitives", {}) or {}
    recording.primitive_items = list(primitives.get("items", []))
    if recording.primitive_items:
        if int(primitives.get("floats_per_frame", PRIMITIVE_FLOATS)) != PRIMITIVE_FLOATS:
            raise RecordingError(f"{path.name}: unexpected primitive layout")
        recording.primitive_offset = blob + int(primitives["frames_offset"])
    return recording


# ── PC2 point cache (Blender's Mesh Cache modifier) ─────────────────────────

def write_pc2(path, recording: Recording, mesh: RecordingMesh, chunk: int = 64) -> Path:
    """Write the mesh's frames (Blender space) as a PC2 cache: sample i = frame i."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    with open(temp, "wb") as f:
        f.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, mesh.vertex_count, 0.0, 1.0,
                            recording.frame_count))
        for start in range(0, recording.frame_count, chunk):
            block = recording.blender_mesh_frames(mesh, start, start + chunk)
            f.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
    temp.replace(path)
    return path


def read_pc2(path) -> np.ndarray:
    with open(path, "rb") as f:
        signature, version, points, _start, _rate, samples = struct.unpack("<12siiffi", f.read(32))
        if signature != b"POINTCACHE2\0":
            raise RecordingError(f"{path} is not a PC2 file")
        return np.fromfile(f, dtype="<f4", count=points * samples * 3).reshape(samples, points, 3)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
