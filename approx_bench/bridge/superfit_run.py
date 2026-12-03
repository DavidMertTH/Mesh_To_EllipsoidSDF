"""Run the original SuperFit (Ganeshan et al., CVPR 2026) on one mesh.

usage: <SuperFit venv>/python superfit_run.py <job.npz>

SuperFit ("Residual Primitive Fitting of 3D Shapes with SuperFrusta",
github.com/BardOfCodes/superfit, Adobe Research License: non-commercial
research only) runs in its own virtual environment
(``third_party/superfit/.venv``, torch 2.9.1 + CUDA 12.8, cubvh built from
source), so this script must not import ``approx_bench``; apart from
``_watch.py`` it is self-contained.  The repository code is imported unchanged
and ``scripts/mesh_to_assembly.py`` is reproduced step by step:

1. ``main_setting()`` + ``set_config_ablation(ablation)``, seeds;
2. ``cd_based_process_mesh_to_sdf``: SuperFit's own watertight remesh and
   target SDF on its 256^3 grid (it re-normalizes the mesh to [-0.9, 0.9]^3
   around the bounding-box centre);
3. ``resfit``: MSD initialization, optimization, pruning, residual rounds;
4. ``sampling_based_pruning``: the singular (hard) best program;
5. its SDF on a ``mesh_resolution``^3 grid, meshed with SuperFit's
   ``sdf_to_mesh`` (FlexiCubes).

Runtime substitution: ``kaolin.non_commercial.flexicubes.FlexiCubes`` comes
from ``superfit_shims/kaolin`` (standalone FlexiCubes, same algorithm), because
kaolin has no build for torch 2.9 on Windows.  ``torch.compile`` needs Triton,
which is optional on Windows, so ``params["torch_compile"]`` defaults to off
(the README's ``--fastmode``).

The primitives are blended with a smooth union, so the result is the meshed
assembly SDF, not a list of analytic shapes ApproxBench could evaluate.  Each
mesh vertex is assigned to the primitive with the smallest SDF there (for
colouring).

job.npz: ``vertices`` (V,3) float32 and ``faces`` (F,3) int32 in ApproxBench's
normalized frame, ``job`` = JSON ``{"params": {...}, "out_path": str}``.  The
result arrays go to ``out_path`` (.npz: ``vertices``, ``faces``, ``owner``),
in the input frame; the ``result`` message carries the counts and stats.
Messages to the parent are JSON lines prefixed with ``@@AB``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SF_DIR = HERE.parent / "third_party" / "superfit"
SHIMS = HERE / "superfit_shims"
SF_MARGIN = 0.9                        # normalize_to_unit_cube(margin=0.9)

# Primitive family -> SuperFit ablation number (utils/config.set_config_ablation).
ABLATION = {"superfrustum": 0, "cuboid": 1, "superquadric": 2, "supergeon": 4,
            "superfrustum_cvpr": 5}

PREFIX = "@@AB "


def emit(message: dict) -> None:
    sys.stdout.write(PREFIX + json.dumps(message) + "\n")
    sys.stdout.flush()


def stage(name: str, fraction: float | None = None) -> None:
    msg = {"type": "stage", "stage": name}
    if fraction is not None:
        msg["fraction"] = fraction
    emit(msg)


class _ProgressHandler(logging.Handler):
    """Turns SuperFit's log lines into stage messages for the progress bar."""

    def __init__(self, max_rounds: int):
        super().__init__(logging.INFO)
        self.max_rounds = max(1, max_rounds)
        self.round = 0

    def _fraction(self, within: float) -> float:
        # 0.05 preprocessing, 0.05..0.9 rounds (early stop usually ends sooner), 0.9.. meshing
        return 0.05 + 0.85 * min(1.0, (self.round + within) / self.max_rounds)

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if text.startswith("Found ") and text.endswith(" parts"):
            stage(f"Round {self.round + 1}: optimizing {text[6:]}", self._fraction(0.1))
        elif text.startswith("==== Sampling based pruning") or text.startswith("Initial OBJ"):
            stage(f"Round {self.round + 1}: pruning", self._fraction(0.8))
        elif text.startswith("Cur Iter:"):
            self.round += 1
            size = text.split("program_size:")[-1].split(",")[0].strip()
            stage(f"Round {self.round} done: {size} primitives", self._fraction(0.0))


def run(job_path: str) -> int:
    import numpy as np

    archive = np.load(job_path, allow_pickle=False)
    job = json.loads(str(archive["job"]))
    params, out_path = job["params"], job["out_path"]
    vertices = archive["vertices"].astype(np.float64)
    faces = archive["faces"].astype(np.int64)

    sys.path.insert(0, str(SHIMS))
    sys.path.insert(0, str(SF_DIR))
    stage("Loading SuperFit", 0.0)
    import torch as th
    import trimesh
    if not th.cuda.is_available():
        emit({"type": "error", "message": "SuperFit needs a CUDA GPU"})
        return 1
    from geolipi.torch_compute import Sketcher, recursive_evaluate
    # Not "import superfit.utils.config as ...": superfit/__init__ star-imports
    # superfit.symbolic, which rebinds the attribute superfit.utils to
    # superfit.symbolic.utils.  from-imports resolve through sys.modules.
    from superfit.utils import config as config_options
    from superfit.utils.config import AlgorithmConfig as AlgConf, initialize_seeds
    from superfit.utils.stats import Stats
    from superfit.utils.logger import logger
    from superfit.utils.mesh_sdf import sdf_to_mesh
    from superfit.utils.mesh_preprocess import cd_based_process_mesh_to_sdf
    from superfit.algos.resfit import resfit
    from superfit.algos.eval_tools import MeasurePack
    from superfit.algos.prune import sampling_based_pruning
    from superfit.symbolic.utils import gather_primitives

    th.set_float32_matmul_precision("medium")
    primitive = str(params.get("primitive", "superfrustum"))
    config_options.main_setting()
    config_options.set_config_ablation(ABLATION[primitive], fastmode=bool(params.get("torch_compile", False)))
    AlgConf.MPS_LEN_WEIGHT = -float(params.get("parsimony", 1e-3))
    AlgConf.LOSS_PRIMITIVE_COUNT_ALPHA = float(params.get("count_loss", AlgConf.LOSS_PRIMITIVE_COUNT_ALPHA))
    AlgConf.RESFIT_MAX_ITER = int(params.get("max_rounds", AlgConf.RESFIT_MAX_ITER))
    work = Path(tempfile.mkdtemp(prefix="superfit_"))
    AlgConf.AOT_ARTIFACT_FILE = str(work / f"aot_artifact_{ABLATION[primitive]}.pt")
    initialize_seeds(seed=int(params.get("seed", 42)))
    th.backends.cudnn.benchmark = True
    logger.addHandler(_ProgressHandler(AlgConf.RESFIT_MAX_ITER))

    # SuperFit loads the mesh from a file and normalizes it itself.
    mesh_file = work / "input.obj"
    trimesh.Trimesh(vertices, faces, process=False).export(mesh_file)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center, scale = 0.5 * (lo + hi), 2.0 * SF_MARGIN / float((hi - lo).max())

    t0 = time.perf_counter()
    stage("Preprocessing (watertight remesh, target SDF)", 0.01)
    sketcher = Sketcher(resolution=AlgConf.DATA_RESOLUTION, n_dims=3)
    mesh, target_sdf, _ = cd_based_process_mesh_to_sdf(str(mesh_file), sketcher)
    if not mesh.is_watertight:
        emit({"type": "error", "message": "SuperFit's preprocessing did not give a watertight mesh"})
        return 1
    if target_sdf.min().item() < -1.0 or target_sdf.max().item() > 1.0:
        emit({"type": "error", "message": "SuperFit's target SDF is out of range [-1, 1]"})
        return 1

    Stats.reset()
    best_program, _ = resfit(mesh, perform_eval=False)
    if best_program is None:
        emit({"type": "error", "message": "SuperFit found no primitive assembly"})
        return 1
    stage("Final pruning", 0.9)
    measure_pack = MeasurePack(measure=AlgConf.PRUNE_METRIC, target_mesh=mesh, original_mesh=mesh,
                               target_sdf=target_sdf, len_weight=AlgConf.MPS_LEN_WEIGHT)
    program, _, _, _ = sampling_based_pruning(best_program, sketcher, measure_pack)
    fit_time = time.perf_counter() - t0

    stage("Meshing the assembly", 0.95)
    out_sketcher = Sketcher(resolution=int(params.get("mesh_resolution", 256)), n_dims=3)
    with th.no_grad():
        sdf = recursive_evaluate(program.tensor(), out_sketcher)
        out = sdf_to_mesh(sdf, out_sketcher)
        del sdf
        prims = gather_primitives(program)
        pts = th.as_tensor(np.asarray(out.vertices), dtype=th.float32, device=out_sketcher.device)
        per_prim = th.stack([recursive_evaluate(p.tensor(), out_sketcher, coords=pts).reshape(-1)
                             for p in prims])
        owner = per_prim.argmin(dim=0).cpu().numpy().astype(np.int32)

    out_vertices = np.asarray(out.vertices, np.float64) / scale + center   # back to the input frame
    np.savez(out_path, vertices=out_vertices.astype(np.float32),
             faces=np.asarray(out.faces, np.int32), owner=owner)
    info = {"primitive": primitive, "ablation": ABLATION[primitive],
            "rounds": int(Stats.get("n_iters") or 0),
            "best_iou_prune_grid": float(Stats.get("best_iou") or 0.0),
            "superfit_time": fit_time,
            "prim_types": sorted({type(p).__name__ for p in prims})}
    emit({"type": "result", "n_primitives": len(prims), "time": fit_time, "info": info})
    return 0


def main() -> int:
    sys.path.insert(0, str(HERE))
    from _watch import watch_parent
    watch_parent()
    if len(sys.argv) != 2:
        emit({"type": "error", "message": "usage: superfit_run.py <job.npz>"})
        return 2
    try:
        return run(sys.argv[1])
    except Exception as exc:
        traceback.print_exc(file=sys.stdout)
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
