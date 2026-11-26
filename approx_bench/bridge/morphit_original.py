"""Run the original MorphIt code (``third_party/MorphIt-1``) on one mesh.

usage: python morphit_original.py <job.npz>

Started as a subprocess by ``methods/morphit_original.py``.  The MorphIt
sources are imported unchanged; only two runtime substitutions are made in
this process, because their compiled / optional dependencies are not part of
the EllipSDF environment:

* ``triangle_hash`` (Cython extension used by MorphIt's ``inside_mesh.py``)
  is replaced by the NumPy port in ``morphit_shims/triangle_hash.py``, which
  returns identical results;
* ``trimesh.Trimesh.contains`` (used by MorphIt's voxel initialization; it
  needs ``rtree``) is answered with the generalized winding number.

The mesh is written in the same working frame as the re-implementation
(bounding-box diagonal = ``working_scale``) so both see identical inputs.
Messages to the parent are JSON lines prefixed with ``@@AB``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REPO = PACKAGE.parent
SRC = PACKAGE / "third_party" / "MorphIt-1" / "src"

PREFIX = "@@AB "
FRAME_INTERVAL = 0.3


def emit(message: dict) -> None:
    sys.stdout.write(PREFIX + json.dumps(message) + "\n")
    sys.stdout.flush()


def run(job_path: str) -> int:
    import numpy as np

    archive = np.load(job_path, allow_pickle=False)
    params = json.loads(str(archive["job"]))["params"]
    vertices = np.asarray(archive["vertices"], dtype=np.float64)
    faces = np.asarray(archive["faces"], dtype=np.int64)
    if not SRC.is_dir():
        emit({"type": "error", "message": f"MorphIt sources not found at {SRC}"})
        return 2

    sys.path.insert(0, str(HERE / "morphit_shims"))
    sys.path.insert(1, str(SRC))
    sys.path.insert(2, str(REPO))

    import trimesh
    from approx_bench.core.mesh import TriMesh
    from approx_bench.core.meshquery import MeshQuery

    queries: dict[int, MeshQuery] = {}

    def contains(self, points):
        key = id(self)
        if key not in queries:
            queries[key] = MeshQuery(TriMesh(self.vertices, self.faces))
        return queries[key].contains(np.asarray(points, dtype=np.float32))

    trimesh.Trimesh.contains = contains

    lo, hi = vertices.min(0), vertices.max(0)
    k = float(params["working_scale"]) / float(np.linalg.norm(hi - lo))
    work = Path(tempfile.mkdtemp(prefix="morphit_original_"))
    cwd = os.getcwd()
    try:
        os.chdir(work)                      # MorphIt writes its logs relative to the cwd
        mesh_path = work / "mesh.ply"
        trimesh.Trimesh(vertices * k, faces, process=False).export(mesh_path)

        from config import get_config, update_config_from_dict
        from morphit import MorphIt
        from training import train_morphit

        iterations = int(params["iterations"])
        config = get_config(f"MorphIt-{params['preset']}")
        config = update_config_from_dict(config, {
            "model.num_spheres": int(params["num_spheres"]),
            "model.mesh_path": str(mesh_path),
            "model.num_inside_samples": int(params["n_inside"]),
            "model.num_surface_samples": int(params["n_surface"]),
            "training.iterations": iterations,
            "training.verbose_frequency": max(iterations, 1),
            "training.logging_enabled": False,
            "training.density_control_enabled": bool(params["density_control"]),
            "training.density_control_min_interval": int(params["dc_interval"]),
            "training.center_lr": float(params["lr_centers"]),
            "training.radius_lr": float(params["lr_radii"]),
            "visualization.enabled": False,
            "results_dir": str(work / "results"),
            "random_seed": int(params["seed"]),
        })
        emit({"type": "stage", "stage": "Initializing (original MorphIt)", "total": iterations})
        model = MorphIt(config)
        state = {"sent": 0.0}

        def on_iteration(iteration, mdl, info):
            now = time.perf_counter()
            if now - state["sent"] < FRAME_INTERVAL and iteration < iterations - 1:
                return
            state["sent"] = now
            emit({"type": "frame", "step": int(iteration) + 1, "total": iterations,
                  "loss": float(info["total_loss"]),
                  "centers": (mdl.centers.detach().cpu().numpy() / k).tolist(),
                  "radii": (mdl.radii.detach().cpu().numpy() / k).tolist()})

        t0 = time.perf_counter()
        train_morphit(model, iteration_callback=on_iteration)
        emit({"type": "result", "fit_time": time.perf_counter() - t0,
              "centers": (model.centers.detach().cpu().numpy() / k).tolist(),
              "radii": (model.radii.detach().cpu().numpy() / k).tolist()})
        return 0
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 64
    from _watch import watch_parent
    watch_parent()
    try:
        return run(sys.argv[1])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
