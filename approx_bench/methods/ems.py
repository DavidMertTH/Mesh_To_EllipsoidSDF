"""EMS: probabilistic superquadric recovery, hierarchical (original code).

Liu, Wu, Ruan, Chirikjian, "Robust and Accurate Superquadric Recovery: a
Probabilistic Approach" (CVPR 2022), code github.com/bmlklwx/EMS-superquadric_fitting
(MIT), cloned to ``approx_bench/third_party/EMS``.  EMS fits one superquadric
to a point cloud with an outlier-aware EM plus a similarity "switch" step;
the hierarchical extension fits the outliers again, cluster by cluster, up to a
maximum depth.  It works on surface point clouds, so the mesh is sampled.

The Python core runs unchanged in its own environment
(``third_party/EMS/.venv``: numpy, scipy, numba); the hierarchical driver is a
port of the authors' MATLAB ``Hierarchical_EMS.m`` (``bridge/ems_run.py``).
The number of superquadrics follows from the depth and the cluster limits and
cannot be set directly.
"""

from __future__ import annotations

import time

import numpy as np

from ..core.primitives import PrimitiveSet
from ..core.sampling import sample_surface
from ..paths import PACKAGE_DIR
from ._bridge import run_bridge
from .base import ApproxMethod, ApproxResult, Param, register

ROOT = PACKAGE_DIR / "third_party" / "EMS"
BRIDGE = PACKAGE_DIR / "bridge" / "ems_run.py"


@register
class EMS(ApproxMethod):
    id = "ems"
    name = "EMS (hierarchical)"
    description = ("Probabilistic superquadric recovery on a surface point cloud, hierarchical "
                   "multi-superquadric version (original code, own environment).")
    reference = "Liu et al., EMS, CVPR 2022 (github.com/bmlklwx/EMS-superquadric_fitting)"
    color = (230, 180, 60)

    @classmethod
    def params(cls) -> list[Param]:
        return [
            Param("max_layer", "Max. depth", "int", 3, 1, 10,
                  tooltip="Hierarchy depth (MATLAB default 3); more depth = more superquadrics."),
            Param("n_points", "Surface points", "int", 6000, 500, 200000,
                  tooltip="The authors' example clouds have about 6,000 points."),
            Param("min_distance", "Cluster distance", "float", 1.0, 0.01, 10.0,
                  tooltip="pcsegdist distance, in the example scale (largest coordinate = 10)."),
            Param("min_points", "Min. cluster points", "int", 60, 1, 100000),
            Param("seed", "Seed", "int", 0, 0, 2**31 - 1, advanced=True),
            Param("outlier_ratio", "Outlier ratio", "float", 0.9, 0.0, 0.999, advanced=True),
            Param("max_iter_em", "EM iterations", "int", 20, 1, 500, advanced=True),
            Param("tolerance_em", "Tolerance", "float", 1e-3, 0.0, 1.0, decimals=6, advanced=True),
            Param("relative_tolerance_em", "Relative tolerance", "float", 0.2, 0.0, 1.0, advanced=True),
            Param("max_opti_iter", "Solver evaluations per M-step", "int", 2, 1, 100, advanced=True),
            Param("sigma", "Initial sigma^2", "float", 0.3, 0.0, 100.0, advanced=True),
            Param("max_switch", "Max. switches", "int", 2, 0, 10, advanced=True),
            Param("adaptive_upper_bound", "Adaptive upper bound", "bool", True, advanced=True),
        ]

    def run(self, inp, params, ctx):
        python = ROOT / ".venv" / "Scripts" / "python.exe"
        if not python.exists() or not (ROOT / "Python" / "src" / "EMS").is_dir():
            raise RuntimeError(f"EMS is not set up: expected its code and environment in {ROOT}.")
        t0 = time.perf_counter()
        rng = np.random.default_rng(int(params["seed"]))
        points, _ = sample_surface(inp.mesh, int(params["n_points"]), rng)

        def on_message(msg):
            if msg.get("type") == "stage":
                ctx.progress(float(msg.get("fraction", 0.0)), msg["stage"])

        result = run_bridge(BRIDGE, {"points": points}, {"params": params}, ctx, on_message,
                            "EMS", python=str(python))
        sqs = result["superquadrics"]
        if not sqs:
            raise RuntimeError("EMS returned no superquadric")
        # EMS allows exponents down to 0 (a degenerate box); clamp for tessellation / inside test.
        eps = np.clip(np.array([s["eps"] for s in sqs], np.float64), 0.01, 2.0)
        prims = PrimitiveSet("superquadric", [s["center"] for s in sqs], [s["radii"] for s in sqs],
                             [s["rotation_xyzw"] for s in sqs], eps)
        info = dict(result.get("info") or {})
        info["ems_time"] = result.get("time")
        return ApproxResult(primitives=prims, fit_time=time.perf_counter() - t0, info=info)
