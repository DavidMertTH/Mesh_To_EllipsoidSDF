"""Unions of spheres, ellipsoids and superquadrics.

Conventions match EllipSDF: quaternions are ``(x, y, z, w)`` and rotate local
into world coordinates; a superquadric with radii ``a`` and exponents
``(e1, e2)`` has the inside-outside function

    f(x) = ((|x|/a1)^(2/e2) + (|y|/a2)^(2/e2))^(e2/e1) + (|z|/a3)^(2/e1)

Spheres and ellipsoids are superquadrics with ``e1 = e2 = 1``.  The union is
the hard union (a point is inside if it is inside any primitive).  Instead of
``f`` the code uses ``g = f^(e1/2)``, which is the radial scale factor: ``g < 1``
inside, ``g = 1`` on the surface, and ``g`` equals the normalized radius for
ellipsoids.  It is evaluated in log space so small exponents do not overflow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .device import torch_device
from .mesh import TriMesh

KINDS = ("sphere", "ellipsoid", "superquadric", "cuboid", "cylinder", "mixed")
# Degrees of freedom per primitive (rotation counted with 3 parameters).
PARAMS_PER_PRIMITIVE = {"sphere": 4, "ellipsoid": 9, "superquadric": 11, "cuboid": 9,
                        "cylinder": 9, "mixed": 9}

# Per-primitive shape type.  ROUND covers spheres, ellipsoids and
# superquadrics (shape from ``eps``); a cuboid has half extents ``radii``; a
# cylinder has its axis along local z, elliptic cross-section radii x/y and
# half height z.
ROUND, CUBOID, CYLINDER = 0, 1, 2
_KIND_TYPE = {"cuboid": CUBOID, "cylinder": CYLINDER}


# ── rotations ────────────────────────────────────────────────────────────────

def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(n > 1e-15, q / np.maximum(n, 1e-15), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (N,3,3) to ``xyzw`` quaternions (Shepperd's method)."""
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    out = np.empty((len(R), 4))
    for i, m in enumerate(R):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0:
            s = 2.0 * np.sqrt(tr + 1.0)
            w, x = 0.25 * s, (m[2, 1] - m[1, 2]) / s
            y, z = (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w, x = (m[2, 1] - m[1, 2]) / s, 0.25 * s
            y, z = (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w, x = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s
            y, z = 0.25 * s, (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w, x = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s
            y, z = (m[1, 2] + m[2, 1]) / s, 0.25 * s
        q = np.array([x, y, z, w])
        out[i] = q / np.linalg.norm(q)
    return out


def euler_zyx_to_matrix(angles: np.ndarray) -> np.ndarray:
    """``R = Rz(a0) @ Ry(a1) @ Rx(a2)`` (MATLAB ``eul2rotm`` default)."""
    a = np.asarray(angles, dtype=np.float64).reshape(-1, 3)
    cz, sz = np.cos(a[:, 0]), np.sin(a[:, 0])
    cy, sy = np.cos(a[:, 1]), np.sin(a[:, 1])
    cx, sx = np.cos(a[:, 2]), np.sin(a[:, 2])
    return np.stack([
        np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        np.stack([-sy, cy * sx, cy * cx], -1),
    ], axis=1)


# ── inside-outside function ──────────────────────────────────────────────────

def log_g(local: torch.Tensor, radii: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """``log g`` for points in primitive-local coordinates (broadcasting)."""
    absolute = torch.maximum(local.abs(), radii * 1e-7)
    ln = torch.log(absolute) - torch.log(radii)
    e1 = eps[..., 0]
    e2 = eps[..., 1]
    lx = (2.0 / e2) * ln[..., 0]
    ly = (2.0 / e2) * ln[..., 1]
    lz = (2.0 / e1) * ln[..., 2]
    la = torch.logaddexp(lx, ly) * (e2 / e1)
    return 0.5 * e1 * torch.logaddexp(la, lz)


def log_g_typed(local: torch.Tensor, radii: torch.Tensor, eps: torch.Tensor,
                types: torch.Tensor) -> torch.Tensor:
    """``log g`` for mixed primitive types (``g`` = radial scale, < 1 inside)."""
    round_ = log_g(local, radii, eps)
    ln = torch.log(torch.maximum(local.abs(), radii * 1e-7)) - torch.log(radii)
    cuboid = ln.max(dim=-1).values
    cylinder = torch.maximum(0.5 * torch.logaddexp(2 * ln[..., 0], 2 * ln[..., 1]), ln[..., 2])
    return torch.where(types == CUBOID, cuboid, torch.where(types == CYLINDER, cylinder, round_))


# ── primitive set ────────────────────────────────────────────────────────────

@dataclass
class PrimitiveSet:
    kind: str
    centers: np.ndarray
    radii: np.ndarray
    rotations: np.ndarray
    eps: np.ndarray | None = None
    types: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown primitive kind {self.kind!r}")
        self.centers = np.ascontiguousarray(self.centers, np.float32).reshape(-1, 3)
        n = len(self.centers)
        self.radii = np.ascontiguousarray(self.radii, np.float32).reshape(n, 3)
        self.rotations = np.ascontiguousarray(self.rotations, np.float32).reshape(n, 4)
        if self.eps is None or self.kind != "superquadric":
            self.eps = np.ones((n, 2), np.float32)
        else:
            self.eps = np.ascontiguousarray(self.eps, np.float32).reshape(n, 2)
        if self.types is None or self.kind != "mixed":
            self.types = np.full(n, _KIND_TYPE.get(self.kind, ROUND), np.int8)
        else:
            self.types = np.ascontiguousarray(self.types, np.int8).reshape(n)

    @classmethod
    def spheres(cls, centers: np.ndarray, radius: np.ndarray) -> "PrimitiveSet":
        c = np.asarray(centers, np.float32).reshape(-1, 3)
        r = np.asarray(radius, np.float32).reshape(-1)
        rot = np.tile(np.array([0, 0, 0, 1], np.float32), (len(c), 1))
        return cls("sphere", c, np.repeat(r[:, None], 3, axis=1), rot)

    def __len__(self) -> int:
        return int(len(self.centers))

    def num_params(self) -> int:
        return len(self) * PARAMS_PER_PRIMITIVE[self.kind]

    def rotation_matrices(self) -> np.ndarray:
        return quat_to_matrix(self.rotations)

    def subset(self, mask) -> "PrimitiveSet":
        return PrimitiveSet(self.kind, self.centers[mask], self.radii[mask],
                            self.rotations[mask], self.eps[mask], self.types[mask])

    @property
    def has_mixed_types(self) -> bool:
        return bool(np.any(self.types != ROUND))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Conservative AABB (a superquadric with e <= 2 lies in its radii box)."""
        if len(self) == 0:
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        ext = np.einsum("nij,nj->ni", np.abs(self.rotation_matrices()), self.radii)
        return (self.centers - ext).min(0), (self.centers + ext).max(0)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "centers": self.centers.tolist(),
            "radii": self.radii.tolist(),
            "rotations_xyzw": self.rotations.tolist(),
            "eps": self.eps.tolist(),
            "types": self.types.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PrimitiveSet":
        return cls(d["kind"], np.asarray(d["centers"]), np.asarray(d["radii"]),
                   np.asarray(d["rotations_xyzw"]), np.asarray(d.get("eps")),
                   None if d.get("types") is None else np.asarray(d["types"]))

    def torch_params(self, device=None, dtype=torch.float32):
        device = device or torch_device()
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)  # noqa: E731
        return (t(self.centers), t(self.rotation_matrices()),
                t(np.maximum(self.radii, 1e-9)), t(self.eps),
                torch.as_tensor(self.types.astype(np.int64), device=device))


def union_log_g(prims: PrimitiveSet, points: np.ndarray, owner: np.ndarray | None = None,
                device=None) -> np.ndarray:
    """``min_i log g_i(p)`` over the primitives.  ``owner`` excludes, per point,
    the primitive the point belongs to (used to find hidden surface parts)."""
    pts = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
    if len(prims) == 0:
        return np.full(len(pts), np.inf, np.float32)
    device = device or torch_device()
    C, R, A, E, T = prims.torch_params(device)
    mixed = prims.has_mixed_types
    n = len(prims)
    chunk = max(512, 6_000_000 // max(1, n))
    out = np.empty(len(pts), np.float32)
    with torch.no_grad():
        for s in range(0, len(pts), chunk):
            p = torch.as_tensor(pts[s:s + chunk], device=device)
            local = torch.einsum("pnk,nkj->pnj", p[:, None, :] - C[None], R)
            lg = (log_g_typed(local, A[None], E[None], T[None]) if mixed
                  else log_g(local, A[None], E[None]))
            if owner is not None:
                o = torch.as_tensor(np.asarray(owner[s:s + chunk], np.int64), device=device)
                lg[torch.arange(len(o), device=device), o] = float("inf")
            out[s:s + chunk] = lg.min(dim=1).values.float().cpu().numpy()
    return out


def contains(prims: PrimitiveSet, points: np.ndarray) -> np.ndarray:
    return union_log_g(prims, points) < 0.0


# ── tessellation ─────────────────────────────────────────────────────────────

_UNIT_SPHERES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _unit_sphere(subdiv: int) -> tuple[np.ndarray, np.ndarray]:
    if subdiv not in _UNIT_SPHERES:
        import trimesh
        s = trimesh.creation.icosphere(subdivisions=int(subdiv))
        _UNIT_SPHERES[subdiv] = (np.asarray(s.vertices, np.float64), np.asarray(s.faces, np.int64))
    return _UNIT_SPHERES[subdiv]


def _signed_pow(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** p


def tessellate(prims: PrimitiveSet, subdiv: int = 3) -> tuple[TriMesh, np.ndarray]:
    """One closed surface per primitive (concatenated) and each vertex's owner."""
    n = len(prims)
    if n == 0:
        return TriMesh(np.zeros((0, 3)), np.zeros((0, 3))), np.zeros(0, np.int64)
    U, F = _unit_sphere(subdiv)
    m = len(U)
    eta = np.arcsin(np.clip(U[:, 2], -1.0, 1.0))
    omega = np.arctan2(U[:, 1], U[:, 0])
    ce, se, co, so = np.cos(eta), np.sin(eta), np.cos(omega), np.sin(omega)
    e1 = prims.eps[:, 0:1].astype(np.float64)
    e2 = prims.eps[:, 1:2].astype(np.float64)
    local = np.stack([
        _signed_pow(ce[None], e1) * _signed_pow(co[None], e2),
        _signed_pow(ce[None], e1) * _signed_pow(so[None], e2),
        _signed_pow(se[None], e1) * np.ones_like(co[None]),
    ], axis=-1) * prims.radii[:, None, :].astype(np.float64)
    if prims.has_mixed_types:
        cube = U / np.abs(U).max(axis=1, keepdims=True)
        cyl = U / np.maximum(np.hypot(U[:, 0], U[:, 1]), np.abs(U[:, 2]))[:, None]
        unit = np.where((prims.types == CUBOID)[:, None, None], cube[None],
                        np.where((prims.types == CYLINDER)[:, None, None], cyl[None], 0.0))
        is_round = (prims.types == ROUND)[:, None, None]
        local = np.where(is_round, local, unit * prims.radii[:, None, :].astype(np.float64))
    world = np.einsum("njk,nmk->nmj", prims.rotation_matrices(), local) + prims.centers[:, None, :]
    faces = F[None] + (np.arange(n) * m)[:, None, None]
    owner = np.repeat(np.arange(n), m)
    return TriMesh(world.reshape(-1, 3), faces.reshape(-1, 3)), owner


def outer_surface(prims: PrimitiveSet, subdiv: int = 4, tol: float = 1e-4) -> TriMesh:
    """Surface of the union: triangles hidden inside other primitives removed.

    Triangles that cross another primitive's surface are kept, so the result has
    no holes; the parts of them that lie inside are smaller than one triangle.
    """
    mesh, owner = tessellate(prims, subdiv)
    if mesh.n_faces == 0:
        return mesh
    lg = union_log_g(prims, mesh.vertices, owner=owner)
    hidden = lg < -tol
    keep = ~hidden[mesh.faces].all(axis=1)
    return TriMesh(mesh.vertices, mesh.faces[keep]).compact()


def primitive_colors(n: int, saturation: float = 0.5, value: float = 0.95) -> np.ndarray:
    """Distinct pastel RGBA colours (golden-ratio hue spacing)."""
    h = (np.arange(n) * 0.618033988749895 + 0.13) % 1.0
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    v = np.full(n, value)
    p = v * (1 - saturation)
    q = v * (1 - f * saturation)
    t = v * (1 - (1 - f) * saturation)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b, np.ones(n)], axis=1).astype(np.float32)
