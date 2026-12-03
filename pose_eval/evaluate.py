"""Step 3: geometric accuracy of all pose models on all test sets.

Metric (thesis Sec. 6.1): M area-uniform samples on the visible skin of the
skinned mesh and M on the outer surface of the primitive union; Chamfer
(mean of both one-sided means) and RMS, exact point-to-triangle distances,
normalized units (longest bind-pose side = 2).  All models of one pose share
the same skin samples and random numbers.

    .venv/Scripts/python.exe pose_eval/evaluate.py <run> [M] [sets...]
"""
from __future__ import annotations

import csv
import sys
import time

from common import (MorphModel, RigidModel, Setup, animation_poses, composition_metrics,  # noqa: F401
                    extrapolation_poses, pose_target, random_test_poses)

import numpy as np  # noqa: E402

from primitive_set_io import load_primitive_set  # noqa: E402

RUN, M = "final", 40000
SETS = ["bind", "random", "systematic", "extrapolation", "fight", "dance"]
ANIM_STRIDE = 3          # every 3rd frame at 30 fps -> 10 poses per second of animation


class CurveModel:
    def __init__(self, curves):
        self.curves = curves

    def evaluate(self, pose, dt=None):
        return self.curves.evaluate(pose)


def load_models(setup: Setup) -> dict:
    import os
    skip = set(filter(None, os.environ.get("DPC_SKIP_MODELS", "").split(",")))
    models = {"rigid": RigidModel(setup.base)}
    if setup.library is not None and "morph" not in skip:
        models["morph"] = MorphModel(setup.skeleton, setup.library)
    locked = setup.library_locked()
    if locked is not None:
        models["morph_locked"] = MorphModel(setup.skeleton, locked)
    for path in sorted(setup.dir.glob("model_*.json")):
        if path.name in ("model_info.json",):
            continue
        loaded = load_primitive_set(setup.rig, path)
        if loaded.count != setup.base.num_ellipsoids or not np.allclose(
                loaded.base.local_centers, setup.base.local_centers, atol=1e-6):
            raise ValueError(f"{path.name} does not share the base")
        name = path.stem.removeprefix("model_")
        if name not in skip:
            models[name] = CurveModel(loaded.curves)
    return models


def test_sets(setup: Setup, names) -> dict:
    sk = setup.skeleton
    sets = {}
    for name in names:
        if name == "bind":
            sets[name] = [setup.base_pose]
        elif name == "random":
            sets[name] = random_test_poses(sk, 150)
        elif name == "systematic":
            sets[name] = [k.pose for k in setup.library.keys if k.pose is not None]
        elif name == "extrapolation":
            sets[name] = extrapolation_poses(sk, 60)
        elif name in ("fight", "dance"):
            try:
                poses, _dt = animation_poses(sk, "Fight Idle.fbx" if name == "fight" else "Dancing.fbx")
            except ValueError as exc:                    # clip of another character
                print("skipping", name, exc, flush=True)
                continue
            sets[name] = poses[::ANIM_STRIDE]
    return sets


def main():
    global RUN, M, SETS
    RUN = sys.argv[1] if len(sys.argv) > 1 else RUN
    M = int(sys.argv[2]) if len(sys.argv) > 2 else M
    SETS = sys.argv[3:] or SETS
    setup = Setup(RUN)
    models = load_models(setup)
    print("models:", ", ".join(models), "| primitives:", setup.base.num_ellipsoids, flush=True)
    sets = test_sets(setup, SETS)
    path = setup.dir / f"metrics_M{M}.csv"
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            done = {(r["set"], int(r["pose"]), r["model"]) for r in csv.DictReader(f)}
    writer, stream = None, None
    for set_name, poses in sets.items():
        t_set = time.perf_counter()
        for idx, pose in enumerate(poses):
            todo = [m for m in models if (set_name, idx, m) not in done]
            if not todo:
                continue
            seed = 1000003 * (["bind", "random", "systematic", "extrapolation", "fight", "dance"]
                              .index(set_name) + 1) + idx
            target = pose_target(setup, pose, M, np.random.default_rng(seed))
            for name in todo:
                local = models[name].evaluate(pose)
                prims = setup.world_primitives(local, pose)
                row = {"set": set_name, "pose": idx, "model": name, "buried": target.buried_share}
                row.update(composition_metrics(setup, target, prims, M, np.random.default_rng(seed + 7)))
                if writer is None:
                    new = not path.exists()
                    stream = open(path, "a", newline="", encoding="utf-8")
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                writer.writerow(row)
            stream.flush()
            if idx % 10 == 0:
                print(f"{set_name} {idx + 1}/{len(poses)} ({time.perf_counter() - t_set:.0f} s)", flush=True)
        print(f"{set_name}: {len(poses)} poses, {time.perf_counter() - t_set:.0f} s", flush=True)
    if stream:
        stream.close()


if __name__ == "__main__":
    main()
