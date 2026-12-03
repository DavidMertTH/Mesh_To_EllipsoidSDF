"""Ablations of the direct joint-function fit (polynomial, seed 100) on the shared base.

* abl_sys63:    trained on the 63 systematic morph-target poses instead of 1000 random ones
* abl_rand63:   trained on 63 random multi-axis poses (same count, other distribution)
* abl_nocentre: 1000 random poses, but centres fixed (like the morph keys)

They separate the training-pose distribution, the number of poses and the free
centres from "direct fit vs. keys".  Saved as model_abl_*.json next to the other
models, so evaluate.py picks them up.

    .venv/Scripts/python.exe pose_eval/jf_ablation.py <run>
"""
from __future__ import annotations

import sys

from common import Setup, write_json  # noqa: F401  (sets sys.path)

from PySide6 import QtCore  # noqa: E402

import direct_morph_fit as dmf  # noqa: E402
from primitive_set_io import save_primitive_set  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "final"
app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
setup = Setup(RUN)
rig, base, library = setup.rig, setup.base, setup.library
systematic = [k.pose for k in library.keys if k.pose is not None][1:]          # 62 moving poses
original_pose_set = dmf.training_pose_set
info = {}

variants = {
    "abl_sys63": (dict(poses=62), lambda skeleton, count, **kw: [kw.get("base_pose") or setup.base_pose] + systematic),
    "abl_rand63": (dict(poses=62), None),
    "abl_nocentre": (dict(poses=1000, optimize_centers=False), None),
}
for name, (overrides, pose_set) in variants.items():
    dmf.training_pose_set = pose_set or original_pose_set
    settings = dmf.DirectFitSettings(steps=6000, hidden=0, split=0, seed=100, auto_stop=True,
                                     ignore_buried=True, fast=True, **overrides)
    worker = dmf.DirectFunctionWorker(rigged_mesh=rig, base=base, base_pose=setup.base_pose,
                                      settings=settings, library=library)
    worker.run()
    if worker.result is None:
        raise RuntimeError(f"{name} failed")
    info[name] = {"seconds": worker.seconds, "steps": worker.steps_done, "poses": worker.pose_count,
                  "summary": worker.summary()}
    save_primitive_set(setup.dir / f"model_{name}.json", rig, base, base_pose=setup.base_pose,
                       curves=worker.result)
    print(name, worker.summary(), flush=True)
dmf.training_pose_set = original_pose_set
write_json(setup.dir / "ablation_info.json", info)
