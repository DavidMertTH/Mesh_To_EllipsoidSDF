"""Field error of an approximation in a band around the true surface (replaces Chamfer distance).

A collision solver reads three things from the distance field of a body near its surface: the
distance (and penetration depth), its sign, and its gradient (the contact normal).  This metric
measures exactly these, at query points that depend only on the true surface, so every method is
evaluated at the same points:

* query points  p = s + t n:  s uniform by area on the *visible* skin (skin folded into the body
  by skinning is excluded as before), n its outward normal, t uniform in [-t_in, +t_out]
  (default -20 ... +50 mm for a body of height 1.80 m, the band of the collision benchmark);
* phi(p): exact signed distance to the true (posed) mesh, winding-number sign;
* psi(p): exact signed distance to the approximation, i.e. to the outer surface of the union of
  its primitives (tessellated), with the sign of the union's inside test.  The same computation
  for every method, including DPC (its cheap distance estimate is not used here).

Reported, separately (different units, no arbitrary weighting):

* MAE  = mean |psi - phi|                     typical distance / depth error   [mm]
* RMS  = sqrt(mean (psi - phi)^2)             sensitive to large deviations     [mm]
* NE   = mean angle(grad psi(s), n(s))        contact-normal error at the skin  [deg]
         (grad psi by central differences, step 0.5 mm; it points to the nearest part of the
         approximation, i.e. the direction a solver would push a point on the skin)

plus the share of query points on the wrong side (sign errors) and the 95th percentile of
|psi - phi|.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from approx_bench.core.mesh import TriMesh
from approx_bench.core.meshquery import MeshQuery
from approx_bench.core.primitives import outer_surface, union_log_g
from approx_bench.core.sampling import sample_surface
from direct_morph_fit import BURIED_OFFSET


@dataclass
class FieldTarget:
    surface: np.ndarray        # (S, 3) visible skin samples
    normals: np.ndarray        # (S, 3) outward unit normals
    points: np.ndarray         # (Q, 3) band query points
    phi: np.ndarray            # (Q,) exact signed distance to the true surface
    unit_mm: float             # mm per unit (static meshes: % of the diagonal per unit)
    step: float                # finite-difference step (units)
    regions: np.ndarray | None = None   # (S,) body region of every surface sample (query point k uses sample k)


def field_target(setup, pose, n_surface, rng, t_in_mm=20.0, t_out_mm=50.0, vertices=None) -> FieldTarget:
    v = setup.skinned(pose) if vertices is None else vertices
    mm = 1800.0 / setup.height
    mesh = TriMesh(v, setup.faces)
    setup.sdf.set_mesh(v.astype(np.float32), setup.faces.astype(np.int32))
    pts, faces = sample_surface(mesh, int(n_surface * 1.2) + 64, rng)
    normals = mesh.face_normals()[faces] * setup.face_sign[faces, None]
    probe = pts + np.float32(BURIED_OFFSET * setup.h) * normals
    keep = np.flatnonzero(setup.sdf.query_points(probe.astype(np.float32)) >= 0)[:n_surface]
    s, n = pts[keep].astype(np.float64), normals[keep].astype(np.float64)
    t = rng.uniform(-t_in_mm, t_out_mm, len(s)) / mm
    q = s + n * t[:, None]
    phi = setup.sdf.query_points(q.astype(np.float32)).astype(np.float64)
    return FieldTarget(s, n, q, phi, mm, 0.5 / mm, setup.face_region[faces[keep]])


def static_target(mesh_vertices, faces, sdf, face_sign, n_surface, rng, t_in=0.005, t_out=0.015):
    """Static benchmark mesh (normalized frame): band [-0.5 %, +1.5 %] of the bounding-box
    diagonal, errors in % of the diagonal."""
    diag = float(np.linalg.norm(mesh_vertices.max(0) - mesh_vertices.min(0)))
    mesh = TriMesh(mesh_vertices, faces)
    pts, fidx = sample_surface(mesh, n_surface, rng)
    n = mesh.face_normals()[fidx] * face_sign[fidx, None]
    s, n = pts.astype(np.float64), n.astype(np.float64)
    t = rng.uniform(-t_in, t_out, len(s)) * diag
    q = s + n * t[:, None]
    phi = sdf.query_points(q.astype(np.float32)).astype(np.float64)
    return FieldTarget(s, n, q, phi, 100.0 / diag, 2e-4 * diag)


class PrimitiveField:
    """psi for a PrimitiveSet: exact distance to the tessellated outer surface, union inside test."""

    def __init__(self, prims, subdiv=4):
        self.prims = prims
        self.query = MeshQuery(outer_surface(prims, subdiv=subdiv), winding=False)

    def __call__(self, p):
        d, _, _ = self.query.closest(p)
        inside = union_log_g(self.prims, p) < 0.0
        return np.where(inside, -d, d).astype(np.float64)


class MeshUnionField:
    """psi for a union of closed meshes (SuperFit's primitives): outer surface of the soup,
    inside test by the winding number of the soup."""

    def __init__(self, meshes, eps):
        import bench_superfit as bsf
        from sdf_compute import SdfComputer
        surf = bsf.union_surface(meshes, eps)
        self.query = MeshQuery(surf, winding=False)
        V = np.concatenate([v for v, _ in meshes])
        offs = np.cumsum([0] + [len(v) for v, _ in meshes])
        F = np.concatenate([f + o for (_, f), o in zip(meshes, offs)])
        self.sdf = SdfComputer(winding_sign=True)
        self.sdf.set_mesh(V.astype(np.float32), F.astype(np.int32))

    def __call__(self, p):
        d, _, _ = self.query.closest(p)
        inside = self.sdf.query_points(np.asarray(p, np.float32)) < 0.0
        return np.where(inside, -d, d).astype(np.float64)


def field_metrics(target: FieldTarget, psi) -> dict:
    mm = target.unit_mm
    e = (psi(target.points) - target.phi) * mm
    s, h = target.surface, target.step
    grad = np.zeros_like(s)
    for k in range(3):
        off = np.zeros(3)
        off[k] = h
        grad[:, k] = psi(s + off) - psi(s - off)
    grad /= np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-20)
    angle = np.degrees(np.arccos(np.clip(np.sum(grad * target.normals, axis=1), -1.0, 1.0)))
    phi = target.phi
    out = {"mae": float(np.mean(np.abs(e))), "rms": float(np.sqrt(np.mean(e ** 2))),
           "ne": float(np.mean(angle)), "e95": float(np.percentile(np.abs(e), 95)),
           "sign": float(np.mean(np.sign(phi + e / mm) != np.sign(phi))),
           "ne30": float(np.mean(angle > 30.0))}
    if target.regions is not None:
        for r in range(int(target.regions.max()) + 1):
            m = target.regions == r
            out[f"r{r}_sum"], out[f"r{r}_n"] = float(np.abs(e[m]).sum()), int(m.sum())
    return out
