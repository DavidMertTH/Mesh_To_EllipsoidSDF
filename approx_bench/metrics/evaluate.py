"""Measure an approximation against the input mesh.

Surface metrics use exact point-to-triangle distances in both directions:
``settings.surface_samples`` area-uniform samples on the input surface are
projected onto the approximation's outer surface, and as many samples on the
approximation's outer surface onto the input.  For primitive unions the outer
surface is the tessellated union with hidden triangles removed (see
:func:`approx_bench.core.primitives.outer_surface`), so surfaces buried inside
other primitives do not count.  Volume metrics are Monte-Carlo estimates on
``settings.volume_samples`` uniform points in the joint bounding box; the input
uses the generalized winding number, primitives their exact inside test.
"""

from __future__ import annotations

import time

import numpy as np

from ..core.mesh import InputMesh
from ..core.meshquery import MeshQuery
from ..core.sampling import sample_box, sample_surface
from ..methods.base import ApproxResult
from .definitions import EvalResult, EvalSettings


class GroundTruth:
    """Input-mesh data shared by all evaluations of one mesh."""

    def __init__(self, inp: InputMesh, settings: EvalSettings):
        self.inp = inp
        self.settings = settings
        self.mesh = inp.mesh
        self.query = MeshQuery(inp.mesh)
        rng = np.random.default_rng(settings.seed)
        self.surf_pts, faces = sample_surface(inp.mesh, settings.surface_samples, rng)
        self.face_normals = inp.mesh.face_normals()
        self.surf_normals = self.face_normals[faces]
        self.diagonal = inp.mesh.diagonal()
        self.lo, self.hi = inp.mesh.bounds()
        self.tau = settings.fscore_tau_pct / 100.0 * self.diagonal


def evaluate(gt: GroundTruth, result: ApproxResult, settings: EvalSettings,
             check_cancel=None) -> EvalResult:
    t0 = time.perf_counter()
    check = check_cancel or (lambda: None)
    rng = np.random.default_rng(settings.seed + 1)

    surface = result.surface_mesh(settings.tessellation)
    if surface.n_faces == 0:
        raise ValueError("the approximation has no surface")
    approx_query = MeshQuery(surface, winding=False)
    approx_normals = surface.face_normals()
    check()

    # Surface distances in both directions.
    d_g2a, face_a, _ = approx_query.closest(gt.surf_pts)
    a_pts, a_faces = sample_surface(surface, settings.surface_samples, rng)
    d_a2g, face_g, _ = gt.query.closest(a_pts)
    check()
    d_g2a = d_g2a.astype(np.float64)
    d_a2g = d_a2g.astype(np.float64)

    nc_a = np.abs(np.sum(approx_normals[a_faces] * gt.face_normals[face_g], axis=1))
    nc_g = np.abs(np.sum(gt.surf_normals * approx_normals[face_a], axis=1))

    inside_at_gt = result.contains(gt.surf_pts)
    signed_g2a = np.where(inside_at_gt, -d_g2a, d_g2a)
    check()

    precision = float(np.mean(d_a2g < gt.tau))
    recall = float(np.mean(d_g2a < gt.tau))
    fscore = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    # Volume (Monte Carlo in the joint bounding box, outliers clamped).
    a_lo, a_hi = result.bounds()
    extent = gt.hi - gt.lo
    lo = np.maximum(np.minimum(gt.lo, a_lo), gt.lo - extent)
    hi = np.minimum(np.maximum(gt.hi, a_hi), gt.hi + extent)
    pad = 0.01 * (hi - lo)
    vol_pts = sample_box(lo - pad, hi + pad, settings.volume_samples, rng)
    in_g = gt.query.contains(vol_pts)
    in_a = result.contains(vol_pts)
    check()
    n_g, n_a = int(in_g.sum()), int(in_a.sum())
    n_and = int(np.count_nonzero(in_g & in_a))
    n_or = int(np.count_nonzero(in_g | in_a))

    # Per-vertex signed error for the heat maps.
    d_v, _, _ = approx_query.closest(gt.mesh.vertices)
    inside_v = result.contains(gt.mesh.vertices)
    vertex_error = np.where(inside_v, -d_v, d_v).astype(np.float32)

    acc, comp = float(d_a2g.mean()), float(d_g2a.mean())
    l2 = 0.5 * (float(np.mean(d_a2g ** 2)) + float(np.mean(d_g2a ** 2)))
    scalars = {
        "chamfer_l1": 0.5 * (acc + comp),
        "dist_approx_to_gt": acc,
        "dist_gt_to_approx": comp,
        "chamfer_l2": l2,
        "rms": float(np.sqrt(l2)),
        "hausdorff": float(max(d_a2g.max(), d_g2a.max())),
        "hausdorff95": float(max(np.percentile(d_a2g, 95), np.percentile(d_g2a, 95))),
        "signed_bias": float(signed_g2a.mean()),
        "normal_consistency": 0.5 * (float(nc_a.mean()) + float(nc_g.mean())),
        "fscore": float(fscore),
        "iou": n_and / n_or if n_or else 0.0,
        "vol_covered": n_and / n_g if n_g else 0.0,
        "vol_outside": (n_a - n_and) / n_a if n_a else 0.0,
        "volume_ratio": n_a / n_g if n_g else float("nan"),
        "num_primitives": float(result.num_primitives),
        "num_params": float(result.num_params),
        "fit_time": float(result.fit_time),
    }
    return EvalResult(
        scalars=scalars,
        gt_to_approx=d_g2a.astype(np.float32),
        approx_to_gt=d_a2g.astype(np.float32),
        vertex_error=vertex_error,
        tau=float(gt.tau),
        eval_time=time.perf_counter() - t0,
        extra={
            "surface_samples": int(settings.surface_samples),
            "volume_samples": int(settings.volume_samples),
            "precision": precision,
            "recall": recall,
            "outer_surface_faces": int(surface.n_faces),
            "volume_box": [lo.tolist(), hi.tolist()],
        },
    )
