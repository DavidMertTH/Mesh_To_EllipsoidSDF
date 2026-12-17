"""A/B of the mirror tie (direct_morph_fit mirror_weight) on one base-only run.

    .venv/Scripts/python.exe pose_eval/mirror_tie_ab.py <run> [weights ...] [--seeds 100,101] [--fixed-steps N]

Runs the app's direct fit (1000 poses, MLP 32, auto-stop, motion split 40,
motion penalty 3e-4 on hidden primitives, buried skin ignored, fast path) on
``out/<run>/base_primitive_set.json`` once per mirror weight and seed, and
reports for the result:

* test error: mean visible-surface |SDF| on 75 fresh random poses and their
  75 mirror images (% of height) and the 95th percentile;
* bind symmetry: centre distance of every twin to its partner's mirror image
  over the smallest radius (max / median);
* motion symmetry: ``mirror_penalty`` on the test poses (scale units²);
* fit time.

Writes ``out/<run>/mirror_tie_ab.json``.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from common import OUT_ROOT, Setup, random_test_poses

import direct_morph_fit as dmf  # noqa: E402
import mirror_tie  # noqa: E402


def main(argv):
    seeds = [100]
    fixed = None
    if "--fixed-steps" in argv:
        k = argv.index("--fixed-steps")
        fixed = int(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    if "--seeds" in argv:
        k = argv.index("--seeds")
        seeds = [int(s) for s in argv[k + 1].split(",")]
        argv = argv[:k] + argv[k + 2:]
    run = argv[0]
    weights = [float(w) for w in argv[1:]] or [0.0, 1.0]
    import torch
    setup = Setup(run)
    rig, base = setup.rig, setup.base
    sk = rig.skeleton
    plane = mirror_tie.mirror_plane(rig)
    # 75 random poses and their mirror images (the placeholder base pose is dropped again).
    test_poses, test_index = mirror_tie.mirrored_pose_set(
        sk, [None] + random_test_poses(sk, 150), plane)
    test_poses, test_index = test_poses[1:], test_index[1:] - 1
    scale = dmf.default_scale(rig.vertices)
    height = setup.height
    rows = []
    for seed in seeds:
        for weight in weights:
            fits = []
            original = dmf.DirectFunctionWorker._new_fit

            def capture(self, torch_, base_, device, _orig=original):
                fit = _orig(self, torch_, base_, device)
                fits.append(fit)
                return fit

            dmf.DirectFunctionWorker._new_fit = capture
            settings = dmf.DirectFitSettings(poses=1000, steps=fixed or 6000, hidden=32, auto_stop=fixed is None, split=40,
                                             motion=3e-4, motion_hidden=True, ignore_buried=True, fast=True,
                                             seed=seed, mirror_weight=weight)
            worker = dmf.DirectFunctionWorker(rigged_mesh=rig, base=base, base_pose=None, settings=settings)
            started = time.perf_counter()
            try:
                worker._run()
            finally:
                dmf.DirectFunctionWorker._new_fit = original
            seconds = time.perf_counter() - started
            fit, final = fits[-1], worker.base
            test = dmf.build_pose_data(torch, rig, final, None, test_poses, device="cuda", surface=6000,
                                       near=6000, wide=6000, scale=scale, seed=7, skip_buried=True, log=None)
            test.mirror = torch.as_tensor(test_index, device="cuda")
            fit.refresh_candidates(test)
            stats = fit.validation_stats(test, scale)
            pairs = mirror_tie.find_pairs(rig, final, None, plane=plane, tolerance=10.0)
            asym = mirror_tie.asymmetry(rig, final, None, pairs)
            fit.set_mirror(pairs, 1.0)
            with torch.no_grad():
                pen = np.mean([float(fit.mirror_penalty(test, torch.arange(s, min(s + 32, len(test)), device="cuda"),
                                                        scale)) for s in range(0, len(test), 32)])
            row = dict(seed=seed, weight=weight, primitives=final.num_ellipsoids, pairs=len(pairs),
                       on_plane=int((pairs.source == pairs.target).sum()),
                       test_mean_pct=100 * stats.mean / height, test_p95_pct=100 * stats.p95 / height,
                       bind_asym_max=float(asym.max()), bind_asym_median=float(np.median(asym)),
                       motion_asym=float(pen), steps=int(worker.steps_done), seconds=seconds)
            rows.append(row)
            print(json.dumps(row), flush=True)
            del fits, fit, test, worker
            torch.cuda.empty_cache()
    name = "mirror_tie_ab.json" if fixed is None else f"mirror_tie_ab_fixed{fixed}.json"
    (OUT_ROOT / run / name).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
