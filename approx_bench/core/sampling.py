"""Random sampling on surfaces and in boxes."""

from __future__ import annotations

import numpy as np

from .mesh import TriMesh


def sample_surface(mesh: TriMesh, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform points on the surface; returns ``(points, face_index)``."""
    areas = mesh.face_areas()
    total = float(areas.sum())
    if total <= 0.0 or n <= 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int64)
    faces = rng.choice(mesh.n_faces, size=int(n), p=areas / total)
    tri = mesh.triangles()[faces].astype(np.float64)
    r1 = np.sqrt(rng.random(len(faces)))
    r2 = rng.random(len(faces))
    pts = ((1.0 - r1)[:, None] * tri[:, 0]
           + (r1 * (1.0 - r2))[:, None] * tri[:, 1]
           + (r1 * r2)[:, None] * tri[:, 2])
    return pts.astype(np.float32), faces


def sample_box(lo: np.ndarray, hi: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    return (lo + rng.random((int(n), 3)) * (hi - lo)).astype(np.float32)
