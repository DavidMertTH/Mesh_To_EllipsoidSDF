"""Step 2: fit the joint-function models on the base of step 1.

* JF (keys):    polynomial joint functions regressed on the 63 morph keys
                (ridge + leave-one-out, geometric gate on 30 random poses).
* JF (direct):  polynomial joint functions fitted directly, 1000 random poses.
* NJF (direct): neural joint functions (32 tanh units), same direct fit.

The direct fits run for several seeds (training poses, samples and
initialisation change with the seed).  The motion split of the app is off:
all models share the base of step 1 (thesis Sec. 4.2).

    .venv/Scripts/python.exe pose_eval/fit_models.py <run> [seed ...]
"""
from __future__ import annotations

import sys
import time

from common import Setup, write_json  # noqa: F401  (sets sys.path)

from PySide6 import QtCore  # noqa: E402

from direct_morph_fit import DirectFitSettings, DirectFunctionWorker  # noqa: E402
from morph_function import JointFunctionModel  # noqa: E402
from primitive_set_io import save_primitive_set  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "tpose200"
SEEDS = [int(s) for s in sys.argv[2:]] or [100, 200, 300]

app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
setup = Setup(RUN)
rig, base, library = setup.rig, setup.base, setup.library
info = {}

for key_name, key_library in (("jf_keys", library), ("jf_keys_locked", setup.library_locked())):
    if key_library is None:
        continue
    t = time.perf_counter()
    jf = JointFunctionModel(setup.skeleton, key_library)
    regression = time.perf_counter() - t
    off = jf.gate_by_geometry(rig)
    info[key_name] = {"regression_seconds": regression, "total_seconds": time.perf_counter() - t,
                      "gated_primitives": off, "gated_outputs": jf.gated_outputs,
                      "fitted_outputs": jf.fitted_outputs, "coefficients": jf.coefficient_count,
                      "explained_variance": jf.explained_variance, "summary": jf.summary()}
    save_primitive_set(setup.dir / f"model_{key_name}.json", rig, base, base_pose=setup.base_pose, curves=jf)
    print(key_name, jf.summary(), f"| {info[key_name]['total_seconds']:.1f} s", flush=True)

for hidden, name in ((0, "jf_direct"), (32, "njf_direct")):
    for seed in SEEDS:
        settings = DirectFitSettings(poses=1000, steps=6000, hidden=hidden, split=0, seed=seed,
                                     auto_stop=True, ignore_buried=True, fast=True)
        worker = DirectFunctionWorker(rigged_mesh=rig, base=base, base_pose=setup.base_pose,
                                      settings=settings, library=library)
        failures = []
        worker.failed.connect(failures.append, QtCore.Qt.DirectConnection)
        worker.run()                                    # synchronous, this thread
        if worker.result is None:
            raise RuntimeError(f"{name} seed {seed} failed: {failures}")
        model = worker.result
        assert worker.base is base, "the direct fit must keep the shared base"
        key = f"{name}_s{seed}"
        info[key] = {"seconds": worker.seconds, "steps": worker.steps_done, "plateau": worker.plateau_step,
                     "coefficients": model.coefficient_count, "summary": worker.summary(),
                     "validation_start": worker.start_stats.mean, "validation_best": worker.best_stats.mean}
        save_primitive_set(setup.dir / f"model_{key}.json", rig, base, base_pose=setup.base_pose, curves=model)
        print(key, worker.summary(), flush=True)
        write_json(setup.dir / "model_info.json", info)
write_json(setup.dir / "model_info.json", info)
print("done")
