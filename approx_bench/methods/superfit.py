"""SuperFit: residual primitive fitting with SuperFrusta (original code).

Ganeshan et al., "Residual Primitive Fitting of 3D Shapes with SuperFrusta"
(CVPR 2026), github.com/BardOfCodes/superfit, Adobe Research License
(non-commercial research only).  ResFit seeds primitives from a morphological
shape decomposition, optimizes them by gradient descent on the SDF, prunes
them with a parsimony term and repeats on the uncovered residual.  The
primitive count is chosen by the method: the pruning objective is
``surface IoU - parsimony * N``, so a larger weight gives fewer primitives.

It needs its own Python environment (torch 2.9.1 + CUDA 12.8, cubvh built from
source), set up in ``approx_bench/third_party/superfit/.venv``.
``bridge/superfit_run.py`` runs there as a subprocess.  The primitives are
combined with a smooth union, so the result is the meshed assembly SDF; its
primitive and parameter counts are reported separately.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np

from ..core.mesh import TriMesh
from ..paths import PACKAGE_DIR
from ._bridge import run_bridge
from .base import ApproxMethod, ApproxResult, Param, register

ROOT = PACKAGE_DIR / "third_party" / "superfit"
BRIDGE = PACKAGE_DIR / "bridge" / "superfit_run.py"


def _venv_python() -> Path:
    return ROOT / ".venv" / "Scripts" / "python.exe"


def params_per_primitive(primitive: str) -> int | None:
    """Floats one fitted primitive of this family contributes to ``num_params``.

    ``primitive`` is the ``Primitive`` setting: ``superfrustum`` /
    ``superfrustum_cvpr`` (SuperFrustum: size 3, roundness, dilate_3d, taper,
    bulge, onion), ``superquadric`` (size 3, epsilon_1, epsilon_2), ``cuboid``
    (size 3) or ``supergeon`` (SuperFrustum + trapeze, taper_bulge, rot2d).
    Every primitive also has a placement (translation + rotation), and the
    VarAxis families pick one of three axes (a discrete choice).  The other
    methods count ``core.primitives.PARAMS_PER_PRIMITIVE``: ellipsoid 9,
    superquadric 11.  ``None`` falls back to counting the mesh.
    """
    # TODO(human)
    return None


@register
class SuperFit(ApproxMethod):
    id = "superfit"
    name = "SuperFit"
    description = ("ResFit with SuperFrusta: decompose, optimize, prune, refit the residual. "
                   "Chooses the primitive count itself (original code, own environment).")
    reference = "Ganeshan et al., SuperFit, CVPR 2026 (Adobe Research License, non-commercial)"
    color = (77, 182, 172)

    @classmethod
    def params(cls) -> list[Param]:
        return [
            Param("parsimony", "Parsimony weight", "float", 1e-3, 0.0, 0.1, step=5e-4, decimals=5,
                  tooltip="Pruning keeps the assembly that maximizes surface IoU - weight * N. "
                          "Larger = fewer primitives (paper default 0.001)."),
            Param("primitive", "Primitive", "choice", "superfrustum",
                  choices=[("superfrustum", "SuperFrustum (default, VarAxisSF)"),
                           ("superquadric", "Superquadric (ablation)"),
                           ("cuboid", "Cuboid (ablation)"),
                           ("supergeon", "SuperGeon (ablation)"),
                           ("superfrustum_cvpr", "SuperFrustum, CVPR submission settings")]),
            Param("seed", "Seed", "int", 42, 0, 2**31 - 1),
            Param("max_rounds", "Max. residual rounds", "int", 10, 1, 50, advanced=True,
                  tooltip="RESFIT_MAX_ITER; the loop also stops early when a round brings "
                          "no improvement."),
            Param("count_loss", "Primitive-count loss", "float", 2e-3, 0.0, 0.1, decimals=5,
                  advanced=True, tooltip="LOSS_PRIMITIVE_COUNT_ALPHA during optimization."),
            Param("mesh_resolution", "Output mesh grid", "int", 256, 64, 512, advanced=True,
                  tooltip="Grid on which the final assembly SDF is meshed (FlexiCubes)."),
            Param("torch_compile", "torch.compile (fastmode)", "bool", False, advanced=True,
                  tooltip="The README's --fastmode. Needs Triton, which is not installed on "
                          "Windows by default."),
        ]

    def run(self, inp, params, ctx):
        python = _venv_python()
        if not python.exists() or not BRIDGE.exists():
            raise RuntimeError(
                "SuperFit is not set up: expected its environment at "
                f"{python} and the runner at {BRIDGE}.")
        t0 = time.perf_counter()

        def on_message(msg):
            if msg.get("type") == "stage":
                ctx.progress(float(msg.get("fraction", 0.0)), msg["stage"])

        fd, out_path = tempfile.mkstemp(prefix="superfit_result_", suffix=".npz")
        os.close(fd)
        try:
            result = run_bridge(BRIDGE, {"vertices": inp.mesh.vertices.astype(np.float32),
                                         "faces": inp.mesh.faces},
                                {"params": params, "out_path": out_path}, ctx, on_message,
                                "SuperFit", python=str(python))
            with np.load(out_path) as data:
                mesh = TriMesh(data["vertices"], data["faces"])
                owner = data["owner"].astype(np.int64)
        finally:
            Path(out_path).unlink(missing_ok=True)
        n = int(result["n_primitives"])
        per = params_per_primitive(str(params.get("primitive", "superfrustum")))
        info = dict(result.get("info") or {})
        info["model_time"] = result.get("time")
        return ApproxResult(mesh=mesh, fit_time=time.perf_counter() - t0, info=info,
                            primitive_count=n, param_count=None if per is None else n * per,
                            mesh_owner=owner)
