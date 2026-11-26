"""MorphIt with the authors' original code, for cross-checking the
re-implementation in ``morphit.py``.

The sources are a clone of github.com/HIRO-group/MorphIt-1 (MIT licence) in
``approx_bench/third_party/MorphIt-1``; ``bridge/morphit_original.py`` runs
them unchanged in a subprocess.  Settings and working frame match the
re-implementation, so with the same preset both should give statistically
equal results (the random streams differ, so single runs do too).
"""

from __future__ import annotations

import time

import numpy as np

from ..core.primitives import PrimitiveSet
from ..paths import PACKAGE_DIR
from ._bridge import run_bridge
from .base import ApproxMethod, ApproxResult, Param, register

BRIDGE = PACKAGE_DIR / "bridge" / "morphit_original.py"
SOURCES = PACKAGE_DIR / "third_party" / "MorphIt-1" / "src"


@register
class MorphItOriginal(ApproxMethod):
    id = "morphit_original"
    name = "MorphIt (original code)"
    description = ("The authors' MorphIt code (HIRO-group/MorphIt-1), unchanged, in a "
                   "subprocess. Needs approx_bench/third_party/MorphIt-1.")
    reference = "github.com/HIRO-group/MorphIt-1 (MIT)"
    color = (205, 92, 120)

    @classmethod
    def params(cls) -> list[Param]:
        return [
            Param("preset", "Preset", "choice", "B",
                  choices=[("B", "MorphIt-B (balanced)"), ("V", "MorphIt-V (volume)"),
                           ("S", "MorphIt-S (surface)")]),
            Param("num_spheres", "Spheres", "int", 25, 1, 2000),
            Param("iterations", "Iterations", "int", 300, 10, 100000),
            Param("density_control", "Density control", "bool", True),
            Param("n_inside", "Interior samples", "int", 5000, 500, 200000, advanced=True),
            Param("n_surface", "Surface samples", "int", 5000, 500, 200000, advanced=True),
            Param("lr_centers", "LR centres", "float", 0.002, 1e-6, 1.0, decimals=5, advanced=True),
            Param("lr_radii", "LR radii", "float", 0.005, 1e-6, 1.0, decimals=5, advanced=True),
            Param("dc_interval", "Density-control interval", "int", 160, 10, 100000, advanced=True),
            Param("working_scale", "Working diagonal", "float", 1.0, 0.01, 100.0, advanced=True),
            Param("seed", "Seed", "int", 0, 0, 2**31 - 1, advanced=True),
        ]

    def run(self, inp, params, ctx):
        if not SOURCES.is_dir():
            raise RuntimeError(
                f"Original MorphIt sources missing: {SOURCES}\n"
                "git clone https://github.com/HIRO-group/MorphIt-1 approx_bench/third_party/MorphIt-1")
        t0 = time.perf_counter()

        def on_message(msg):
            if msg.get("type") == "stage":
                ctx.progress(0.0, msg["stage"])
            elif msg.get("type") == "frame":
                ctx.progress(msg["step"] / max(msg["total"], 1),
                             f"Iteration {msg['step']}/{msg['total']}  loss {msg['loss']:.4g}")
                ctx.preview(ApproxResult(
                    primitives=PrimitiveSet.spheres(np.asarray(msg["centers"]), np.asarray(msg["radii"])),
                    fit_time=time.perf_counter() - t0))

        result = run_bridge(BRIDGE, {"vertices": inp.mesh.vertices, "faces": inp.mesh.faces},
                            {"params": params}, ctx, on_message, "MorphIt original")
        spheres = PrimitiveSet.spheres(np.asarray(result["centers"]), np.asarray(result["radii"]))
        return ApproxResult(primitives=spheres, fit_time=time.perf_counter() - t0,
                            info={"training_time": result.get("fit_time")})
