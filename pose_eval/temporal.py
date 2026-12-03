"""Step 4: animations at full frame rate, runtime and memory of the models.

* Error over time: mean |union SDF| at 2500 visible skin vertices
  (``SurfaceErrorMeter``, % of body height), every frame at 30 fps.
* Temporal stability: 7 probe points per primitive (centre and the six
  semi-axis tips) in world space; their offset from the rigidly moved base
  is what the pose model adds.  Jitter = mean |second difference| of that
  offset per frame, velocity = mean |first difference|.
* Morph targets are evaluated twice: immediately (no smoothing) and as at
  runtime, with the weights smoothed over time (T = 0.12 s).
* Runtime: mean wall time of one evaluation (Python/NumPy reference
  implementation, CPU) on 200 random poses; multiply-adds per evaluation
  and stored floats counted from the model structure.

    .venv/Scripts/python.exe pose_eval/temporal.py <run>
"""
from __future__ import annotations

import sys
import time

from common import MorphModel, Setup, animation_poses, random_test_poses, write_json

import numpy as np  # noqa: E402

from evaluate import load_models  # noqa: E402
from morph_error import SurfaceErrorMeter  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "tpose200"


def probes(setup, local, pose):
    c, r, q = setup.transform.apply(local, setup.transform.pose_map(pose))
    c, r, q = np.asarray(c, np.float64), np.asarray(r, np.float64), np.asarray(q, np.float64)
    x, y, z, w = q.T
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    axes = R * r[:, None, :]                                     # columns = semi-axis vectors
    tips = np.concatenate([c[:, None], c[:, None] + axes.transpose(0, 2, 1),
                           c[:, None] - axes.transpose(0, 2, 1)], axis=1)
    return tips                                                  # (N, 7, 3)


def structure(name, model, setup) -> dict:
    """Stored floats and multiply-adds of one evaluation."""
    n, bones = setup.base.num_ellipsoids, setup.skeleton.num_bones
    if name == "rigid":
        return {"floats": 0, "macs": 0}
    if name.startswith("morph"):
        keys = len(model.driver._indices)
        # deltas (12 per primitive and key) + key poses (4 per bone and key);
        # per bone: quaternion distance to every key, blend of 6 keys x 12 per primitive.
        return {"floats": keys * (n * 12 + bones * 4), "macs": keys * bones * 4 + n * 6 * 12,
                "keys": keys}
    c = model.curves
    floats = macs = 0
    for i, (joints, active) in enumerate(zip(c.contexts, c._outputs)):
        floats += 2 * 11                                          # clamp bounds
        if not joints or not len(active):
            continue
        hidden = c._hidden[i]
        floats += c._weights[i].size + len(active)
        macs += c._weights[i].size
        if hidden is not None:
            floats += hidden[0].size + hidden[1].size
            macs += hidden[0].size
    return {"floats": int(floats), "macs": int(macs),
            "mean_context_joints": float(np.mean([len(j) for j in c.contexts]))}


def main():
    setup = Setup(RUN)
    models = load_models(setup)
    models["morph_smooth"] = MorphModel(setup.skeleton, setup.library)
    if setup.library_locked() is not None:
        models["morph_locked_smooth"] = MorphModel(setup.skeleton, setup.library_locked())
    meter = SurfaceErrorMeter(setup.rig, setup.base, setup.base_pose)
    result = {"models": {}, "animations": {}}
    for name, model in models.items():
        result["models"][name] = structure(name, model, setup)

    rnd = random_test_poses(setup.skeleton, 200, seed=9301)
    for name, model in models.items():
        if name.endswith("_smooth"):
            continue
        model.evaluate(rnd[0])
        t = time.perf_counter()
        for pose in rnd:
            model.evaluate(pose)
        result["models"][name]["eval_ms"] = 1000 * (time.perf_counter() - t) / len(rnd)
        print(name, result["models"][name], flush=True)

    for clip, fbx in (("fight", "Fight Idle.fbx"), ("dance", "Dancing.fbx")):
        poses, dt = animation_poses(setup.skeleton, fbx)
        for name in models:
            if name.endswith("_smooth"):
                models[name].driver.reset()
        series = {name: [] for name in models}
        offsets = {name: [] for name in models}
        t0 = time.perf_counter()
        for k, pose in enumerate(poses):
            locals_ = {}
            for name, model in models.items():
                locals_[name] = model.evaluate(pose, dt if name.endswith("_smooth") else None)
            errors = meter.measure_many(pose, locals_)
            rigid = probes(setup, locals_["rigid"], pose)
            for name in models:
                series[name].append(errors[name].mean_percent)
                offsets[name].append(probes(setup, locals_[name], pose) - rigid)
        stats = {}
        for name in models:
            off = np.asarray(offsets[name])                       # (T, N, 7, 3)
            v = np.linalg.norm(np.diff(off, axis=0), axis=-1)
            a = np.linalg.norm(off[2:] - 2 * off[1:-1] + off[:-2], axis=-1)
            stats[name] = {"error_mean_pct": float(np.mean(series[name])),
                           "error_max_pct": float(np.max(series[name])),
                           "velocity_mean": float(v.mean()), "jitter_mean": float(a.mean()),
                           "jitter_p99": float(np.percentile(a, 99)),
                           "jitter_max": float(a.max()),
                           "offset_mean": float(np.linalg.norm(off, axis=-1).mean())}
        result["animations"][clip] = {"frames": len(poses), "dt": dt, "stats": stats,
                                      "series": {k: list(map(float, v)) for k, v in series.items()},
                                      "buried": None}
        print(clip, len(poses), "frames", f"{time.perf_counter() - t0:.0f} s", flush=True)
        for name, s in stats.items():
            print(f"  {name:18s} err {s['error_mean_pct']:.4f}%  jitter {s['jitter_mean'] * 1e3:.4f}e-3 "
                  f"p99 {s['jitter_p99'] * 1e3:.4f}e-3", flush=True)
        write_json(setup.dir / "temporal.json", result)
    write_json(setup.dir / "temporal.json", result)


if __name__ == "__main__":
    main()
