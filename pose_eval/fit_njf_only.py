"""Fit neural joint functions (direct fit) on the base of a base-only run.

    .venv/Scripts/python.exe pose_eval/fit_njf_only.py <run> [seed]

Environment:
    DPC_NJF_AUTOSTOP=0   train all steps (default: stop on the validation plateau)
    DPC_NJF_STEPS=6000   planned steps
    DPC_LOCK_BONES=re    lock the joints of matching bones for the training poses (e.g. fingers,
                         jaw and eyes when the test poses keep them in the bind pose)
    DPC_NJF_TAG=_body    suffix of the output files (model_njf_direct<tag>_s<seed>.json)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

from common import Setup  # noqa: F401  (sets sys.path)

from PySide6 import QtCore  # noqa: E402

from direct_morph_fit import DirectFitSettings, DirectFunctionWorker  # noqa: E402
from primitive_set_io import save_primitive_set  # noqa: E402

run = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 100
tag = os.environ.get("DPC_NJF_TAG", "")
app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
setup = Setup(run)
lock = os.environ.get("DPC_LOCK_BONES")
if lock:
    locked = [b.name for b in setup.rig.skeleton.bones if re.search(lock, b.name)]
    for b in setup.rig.skeleton.bones:
        if re.search(lock, b.name):
            b.joint_dof.enabled[:] = False
    print(f"locked {len(locked)} bones for training", flush=True)
settings = DirectFitSettings(poses=1000, steps=int(os.environ.get("DPC_NJF_STEPS", 6000)), hidden=32, split=0,
                             seed=seed, auto_stop=os.environ.get("DPC_NJF_AUTOSTOP", "1") != "0",
                             ignore_buried=True, fast=True)
worker = DirectFunctionWorker(rigged_mesh=setup.rig, base=setup.base, base_pose=setup.base_pose,
                              settings=settings, library=None)
t0 = time.perf_counter()
worker.run()
seconds = time.perf_counter() - t0
if worker.result is None:
    raise SystemExit("direct fit failed")
path = setup.dir / f"model_njf_direct{tag}_s{seed}.json"
save_primitive_set(path, setup.rig, setup.base, base_pose=setup.base_pose, curves=worker.result)
(setup.dir / f"njf_timing{tag}_s{seed}.json").write_text(json.dumps({"njf_seconds": seconds}), encoding="utf-8")
print(worker.summary())
print("saved", path)
