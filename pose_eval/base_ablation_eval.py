"""Evaluate base-fit ablations: bind-pose accuracy and rigid motion in random poses.

    .venv/Scripts/python.exe pose_eval/base_ablation_eval.py run1 run2 ...

Writes pose_eval/out/base_ablation.json.  Metrics as in evaluate.py (M = 40 000).
"""
from __future__ import annotations

import json
import sys

from common import OUT_ROOT, Setup, composition_metrics, pose_target, random_test_poses, write_json

import numpy as np  # noqa: E402

M, POSES = 40000, 50
result = json.loads((OUT_ROOT / "base_ablation.json").read_text()) if (OUT_ROOT / "base_ablation.json").exists() else {}
for run in sys.argv[1:]:
    setup = Setup(run)
    rows = {"primitives": int(setup.base.num_ellipsoids)}
    timing = OUT_ROOT / run / "fit_timing.json"
    if timing.exists():
        rows["base_seconds"] = json.loads(timing.read_text())["base_seconds"]
    for label, poses in (("bind", [setup.base_pose]), ("random", random_test_poses(setup.skeleton, POSES, seed=9501))):
        vals = []
        for k, pose in enumerate(poses):
            target = pose_target(setup, pose, M, np.random.default_rng(77 + k))
            r = composition_metrics(setup, target, setup.world_primitives(setup.base, pose), M,
                                    np.random.default_rng(99 + k))
            vals.append([r["chamfer"], r["rms"], r["completeness"], r["accuracy"], r["hd95"]])
        v = np.mean(vals, axis=0)
        rows[label] = dict(zip(("chamfer", "rms", "gaps", "protrusions", "hd95"), map(float, v)))
    result[run] = rows
    print(run, json.dumps(rows), flush=True)
    write_json(OUT_ROOT / "base_ablation.json", result)
