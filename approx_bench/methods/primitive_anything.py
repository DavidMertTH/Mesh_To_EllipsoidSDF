"""PrimitiveAnything: learned primitive assembly (original code and weights).

Ye et al., "PrimitiveAnything: Human-Crafted 3D Primitive Assembly Generation
with Auto-Regressive Transformer" (SIGGRAPH 2025), code and weights GPL-3.0
(github.com/PrimitiveAnything/PrimitiveAnything, huggingface hyz317).  An
autoregressive transformer conditioned on a surface point cloud emits cuboids,
elliptic cylinders and ellipsoids, trained on human-made decompositions.

It needs its own Python environment (pytorch3d, x_transformers, ...), set up in
``approx_bench/third_party/PrimitiveAnything/.venv``.
``bridge/primitiveanything_run.py`` runs there as a subprocess and returns the
primitives in this app's normalized frame.  Unlike the other methods it was not
designed for geometric accuracy, and its primitive count can only be capped
(the model decides when to stop, at most 144).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..core.primitives import CUBOID, CYLINDER, ROUND, PrimitiveSet, matrix_to_quat, quat_to_matrix
from ..paths import PACKAGE_DIR
from ._bridge import run_bridge
from .base import ApproxMethod, ApproxResult, Param, register

ROOT = PACKAGE_DIR / "third_party" / "PrimitiveAnything"
BRIDGE = PACKAGE_DIR / "bridge" / "primitiveanything_run.py"
TYPES = {"cuboid": CUBOID, "cylinder": CYLINDER, "ellipsoid": ROUND}
# Z-up -> Y-up (the model was trained on Y-up shapes): (x, y, z) -> (x, z, -y).
Z_TO_Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _venv_python() -> Path:
    return ROOT / ".venv" / "Scripts" / "python.exe"


def to_primitive_set(primitives: list[dict]) -> PrimitiveSet:
    if not primitives:
        raise RuntimeError("PrimitiveAnything returned no primitives")
    return PrimitiveSet(
        "mixed",
        np.array([p["center"] for p in primitives], np.float64),
        np.array([p["half_extents"] for p in primitives], np.float64),
        np.array([p["rotation_xyzw"] for p in primitives], np.float64),
        None,
        np.array([TYPES[p["kind"]] for p in primitives], np.int8))


@register
class PrimitiveAnything(ApproxMethod):
    id = "primitive_anything"
    name = "PrimitiveAnything"
    description = ("Learned: transformer generates cuboids, cylinders and ellipsoids like a human "
                   "modeller (original code + weights, own environment).")
    reference = "Ye et al., PrimitiveAnything, SIGGRAPH 2025 (GPL-3.0)"
    color = (186, 104, 200)

    @classmethod
    def params(cls) -> list[Param]:
        return [
            Param("max_primitives", "Max. primitives", "int", 144, 1, 144,
                  tooltip="Upper limit; the model decides when to stop (trained limit 144). "
                          "A lower limit truncates the bottom-up sequence instead of "
                          "coarsening it."),
            Param("seed", "Seed", "int", 0, 0, 2**31 - 1,
                  tooltip="The model retries steps with random sampling, so results vary with "
                          "the seed even at temperature 0."),
            Param("input_up", "Input up axis", "choice", "y",
                  choices=[("y", "Y (as given)"), ("z", "Z (rotate to Y-up)")],
                  tooltip="The model was trained on Y-up shapes. For Z-up meshes (e.g. the "
                          "bunny) choose Z; the result is rotated back."),
            Param("sampler", "Surface sampler", "choice", "scan",
                  choices=[("scan", "scan (original, needs OpenGL)"),
                           ("visibility", "visibility (fallback)")], advanced=True),
            Param("watertight", "Make watertight first", "bool", True, advanced=True,
                  tooltip="Remesh the input as in the demo (mesh2sdf + marching cubes)."),
            Param("dilated_offset", "Dilation", "float", 0.015, 0.0, 0.2, decimals=4, advanced=True,
                  tooltip="Offset along vertex normals before sampling, as in the demo."),
            Param("temperature", "Sampling temperature", "float", 0.0, 0.0, 2.0, advanced=True,
                  tooltip="0 = greedy, as in the demo."),
        ]

    def run(self, inp, params, ctx):
        python = _venv_python()
        if not python.exists() or not BRIDGE.exists():
            raise RuntimeError(
                "PrimitiveAnything is not set up: expected its environment at "
                f"{python} and the runner at {BRIDGE}.")
        t0 = time.perf_counter()

        def on_message(msg):
            if msg.get("type") == "stage":
                ctx.progress(float(msg.get("fraction", 0.0)), msg["stage"])

        rotate = params.get("input_up") == "z"
        vertices = inp.mesh.vertices @ Z_TO_Y.T if rotate else inp.mesh.vertices
        result = run_bridge(BRIDGE, {"vertices": vertices.astype(np.float32), "faces": inp.mesh.faces},
                            {"params": params}, ctx, on_message, "PrimitiveAnything",
                            python=str(python))
        prims = to_primitive_set(result["primitives"])
        if rotate:                     # back to the input frame
            prims.centers = (prims.centers @ Z_TO_Y).astype(np.float32)
            prims.rotations = matrix_to_quat(
                Z_TO_Y.T @ quat_to_matrix(prims.rotations)).astype(np.float32)
        info = dict(result.get("info") or {})
        info["model_time"] = result.get("time")
        return ApproxResult(primitives=prims, fit_time=time.perf_counter() - t0, info=info)
