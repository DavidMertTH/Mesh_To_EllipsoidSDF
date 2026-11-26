"""Triangle meshes and the normalized input mesh every method receives."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..paths import ensure_repo_on_path


@dataclass
class TriMesh:
    """A plain triangle mesh: float32 vertices and int32 faces."""

    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32).reshape(-1, 3)

    @property
    def n_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    def face_cross(self) -> np.ndarray:
        t = self.triangles().astype(np.float64)
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    def face_areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.face_cross(), axis=1)

    def face_normals(self) -> np.ndarray:
        c = self.face_cross()
        n = np.linalg.norm(c, axis=1, keepdims=True)
        return (c / np.maximum(n, 1e-30)).astype(np.float32)

    def area(self) -> float:
        return float(self.face_areas().sum())

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n_vertices == 0:
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def diagonal(self) -> float:
        lo, hi = self.bounds()
        return float(np.linalg.norm(hi - lo))

    def compact(self) -> "TriMesh":
        """Drop vertices that no face references."""
        used = np.unique(self.faces.ravel())
        remap = np.full(self.n_vertices, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        return TriMesh(self.vertices[used], remap[self.faces])


@dataclass
class InputMesh:
    """The loaded object in the normalized frame shared by all methods.

    Like EllipSDF, the mesh is centred on its bounding-box midpoint and scaled
    uniformly so its longest axis spans [-1, 1].  ``scale`` maps original
    lengths to normalized ones (``normalized = (original - center) * scale``).
    """

    name: str
    path: str
    mesh: TriMesh
    center: np.ndarray
    scale: float
    watertight: bool = False
    info: dict = field(default_factory=dict)

    @property
    def diagonal(self) -> float:
        return self.mesh.diagonal()

    def to_original_length(self, value):
        return np.asarray(value) / self.scale


def _load_trimesh(path: str):
    """Load any mesh file with EllipSDF's robust loader (FBX, GLB, OBJ, ...)."""
    ensure_repo_on_path()
    try:
        import mesh_io  # EllipSDF
        scene = mesh_io.as_trimesh_scene(path)
        return mesh_io.scene_to_single_mesh(scene)
    except ImportError:
        import trimesh
        return trimesh.load(path, force="mesh")


def load_input_mesh(path: str) -> InputMesh:
    tm = _load_trimesh(path)
    vertices = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"{path}: the file contains no triangles")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center = 0.5 * (lo + hi)
    extent = float(np.max(hi - lo))
    scale = 2.0 / extent if extent > 0 else 1.0
    normalized = (vertices - center) * scale
    try:
        watertight = bool(tm.is_watertight)
    except Exception:
        watertight = False
    mesh = TriMesh(normalized, faces)
    info = {
        "vertices": mesh.n_vertices,
        "faces": mesh.n_faces,
        "extent_original": (hi - lo).tolist(),
    }
    return InputMesh(Path(path).name, str(path), mesh, center, scale, watertight, info)
