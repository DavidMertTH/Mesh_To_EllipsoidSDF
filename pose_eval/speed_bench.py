"""Speed of the bone-aware base fit and what it costs in accuracy (base-fit speed-up work, 03.12.2026).

    .venv/Scripts/python.exe pose_eval/speed_bench.py <tag> <body> <N> ['{"advanced": {...}, "shared": {...}}'] [--profile]

Runs one base fit (fit_base_and_keys.py, DPC_BASE_ONLY) of an SMPL-X body into
out/speed/<tag>/<body>_N<N>, then measures the rigidly moved base with the field metric in the bind
pose and in 30 random body poses (same poses and query points as field_eval.py smplx).  Appends one
line to out/speed/results.jsonl.  --profile: cProfile of the optimizer thread -> profile.pstats.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = Path("C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe")
# SPEED_OLD=1 runs the fit from another checkout (e.g. a worktree of an older commit) given
# by SPEED_OLD_ROOT; the run is then moved next to the others.
ORIGINAL = Path(os.environ.get("SPEED_OLD_ROOT", "")).resolve() if os.environ.get("SPEED_OLD_ROOT") else None
OUT = HERE / "out" / "speed"


def fit(tag, body, n, override, profile):
    import bench_smplx as bs
    run = OUT / tag / f"{body}_N{n}"
    run.mkdir(parents=True, exist_ok=True)
    ov = {"shared": {"num_ellipsoids": n, "max_ellipsoids": n}}
    for k, v in override.items():
        ov.setdefault(k, {}).update(v)
    env = dict(os.environ, DPC_BASE_ONLY="1", DPC_MESH=bs.BODIES[body], PYTHONIOENCODING="utf-8",
               DPC_OVERRIDE=json.dumps(ov))
    script = HERE / ({"1": "fit_profiled.py", "k": "fit_kerneltime.py"}.get(str(profile), "fit_base_and_keys.py") if profile else "fit_base_and_keys.py")
    rel = run.relative_to(HERE / "out").as_posix()
    root = ROOT
    if os.environ.get("SPEED_OLD") == "1":        # the code of another checkout
        if ORIGINAL is None or ORIGINAL == ROOT:
            raise SystemExit("SPEED_OLD=1 needs SPEED_OLD_ROOT = another checkout of this repository")
        root = ORIGINAL
        script = ORIGINAL / "pose_eval" / "fit_base_and_keys.py"
    t0 = time.perf_counter()
    with open(run / "stdout.log", "w", encoding="utf-8") as log:
        subprocess.run([str(PY), "-u", str(script), rel], env=env, cwd=root, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    wall = time.perf_counter() - t0
    if root is ORIGINAL:                          # move the run next to the others
        import shutil
        src = ORIGINAL / "pose_eval" / "out" / rel
        for f in src.iterdir():
            if f.name != "stdout.log":
                shutil.copy2(f, run / f.name)
        shutil.rmtree(src)
    return rel, json.loads((run / "fit_timing.json").read_text()), wall


def quality(rel):
    import numpy as np
    import bench_smplx as bs
    from common import Setup
    from field_metric import PrimitiveField, field_metrics, field_target
    from skeleton import Pose
    s = Setup(rel)
    poses = [Pose.t_pose()] + bs.body_poses(s.skeleton, 30)
    out = []
    for k, p in enumerate(poses):
        t = field_target(s, p, 8000, np.random.default_rng(300 + k))
        out.append(field_metrics(t, PrimitiveField(s.world_primitives(s.base, p))))
    pose = out[1:]
    return {"bind_mae": out[0]["mae"], "bind_ne": out[0]["ne"],
            "pose_mae": float(np.mean([m["mae"] for m in pose])), "pose_rms": float(np.mean([m["rms"] for m in pose])),
            "pose_ne": float(np.mean([m["ne"] for m in pose]))}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag, body, n = args[0], args[1], int(args[2])
    override = json.loads(args[3]) if len(args) > 3 else {}
    rel, timing, wall = fit(tag, body, n, override, "1" if "--profile" in sys.argv else ("k" if "--kernels" in sys.argv else None))
    q = quality(rel)
    row = {"tag": tag, "body": body, "n": n, "override": override, **timing, "wall": wall, **q}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"{tag:14s} {body} N={n}: sdf {timing['sdf_seconds']:.1f} s, base {timing['base_seconds']:.1f} s, "
          f"{timing['primitives']} prims | bind MAE {q['bind_mae']:.2f} NE {q['bind_ne']:.1f} | "
          f"poses MAE {q['pose_mae']:.2f} RMS {q['pose_rms']:.2f} NE {q['pose_ne']:.1f}", flush=True)


if __name__ == "__main__":
    main()
