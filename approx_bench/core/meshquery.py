"""Exact point-to-mesh queries on the GPU with NVIDIA Warp.

``closest`` returns the unsigned distance to the nearest surface point and its
face; ``contains`` uses the generalized winding number, so it also works for
meshes that are not perfectly watertight.
"""

from __future__ import annotations

import threading

import numpy as np
import warp as wp

from .mesh import TriMesh

_init_lock = threading.Lock()
_initialized = False
_MAX_DIST = 1.0e6
_CHUNK = 1 << 20


def _ensure_init() -> str:
    global _initialized
    with _init_lock:
        if not _initialized:
            wp.config.quiet = True
            wp.init()
            _initialized = True
    return "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"


@wp.kernel
def _closest_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), max_dist: float,
                    out_dist: wp.array(dtype=wp.float32), out_face: wp.array(dtype=wp.int32),
                    out_point: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    p = points[tid]
    q = wp.mesh_query_point_no_sign(mesh, p, max_dist)
    if q.result:
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        out_dist[tid] = wp.length(p - c)
        out_face[tid] = q.face
        out_point[tid] = c
    else:
        out_dist[tid] = max_dist
        out_face[tid] = -1
        out_point[tid] = p


@wp.kernel
def _sign_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), max_dist: float,
                 out_sign: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, points[tid], max_dist, 2.0, 0.5)
    if q.result:
        out_sign[tid] = q.sign
    else:
        out_sign[tid] = 1.0


class MeshQuery:
    """Distance and inside queries against one triangle mesh."""

    def __init__(self, mesh: TriMesh, winding: bool = True):
        self.device = _ensure_init()
        self.mesh = mesh
        self._points = wp.array(mesh.vertices, dtype=wp.vec3, device=self.device)
        self._indices = wp.array(mesh.faces.ravel(), dtype=wp.int32, device=self.device)
        self._wp_mesh = wp.Mesh(points=self._points, indices=self._indices,
                                support_winding_number=bool(winding))
        self._winding = bool(winding)

    def closest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unsigned distance, face index and closest point for every query point."""
        pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        dist = np.empty(len(pts), np.float32)
        face = np.empty(len(pts), np.int32)
        closest = np.empty((len(pts), 3), np.float32)
        for start in range(0, len(pts), _CHUNK):
            chunk = pts[start:start + _CHUNK]
            n = len(chunk)
            p = wp.array(chunk, dtype=wp.vec3, device=self.device)
            d = wp.empty(n, dtype=wp.float32, device=self.device)
            f = wp.empty(n, dtype=wp.int32, device=self.device)
            c = wp.empty(n, dtype=wp.vec3, device=self.device)
            wp.launch(_closest_kernel, dim=n, inputs=[self._wp_mesh.id, p, _MAX_DIST, d, f, c],
                      device=self.device)
            dist[start:start + n] = d.numpy()
            face[start:start + n] = f.numpy()
            closest[start:start + n] = c.numpy()
        return dist, face, closest

    def sign(self, points: np.ndarray) -> np.ndarray:
        """-1 inside, +1 outside (winding number)."""
        if not self._winding:
            raise RuntimeError("this MeshQuery was built without winding-number support")
        pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        out = np.empty(len(pts), np.float32)
        for start in range(0, len(pts), _CHUNK):
            chunk = pts[start:start + _CHUNK]
            n = len(chunk)
            p = wp.array(chunk, dtype=wp.vec3, device=self.device)
            s = wp.empty(n, dtype=wp.float32, device=self.device)
            wp.launch(_sign_kernel, dim=n, inputs=[self._wp_mesh.id, p, _MAX_DIST, s],
                      device=self.device)
            out[start:start + n] = s.numpy()
        return out

    def contains(self, points: np.ndarray) -> np.ndarray:
        return self.sign(points) < 0.0

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        dist, _, _ = self.closest(points)
        return dist * self.sign(points)
