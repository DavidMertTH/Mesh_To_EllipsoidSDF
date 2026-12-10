"""Field metric (pose_eval/field_metric.py) of a DPC in single animation frames, for figure labels.

Writes renders/poses/errors_field.json {"dance_45": {"mae":..,"rms":..,"ne":..,"rigid_mae":..}, ...,
"bind": {..., "foot_mae": ..}}.  Frames are absolute frame numbers of the clips.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/pose_frame_field.py \
        sq300 bind dance_45 dance_150 fight_45 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from common import Setup, animation_poses  # noqa: E402
from field_metric import PrimitiveField, field_metrics, field_target  # noqa: E402
from primitive_set_io import load_primitive_set  # noqa: E402

FBX = {"dance": "Dancing.fbx", "fight": "Fight Idle.fbx"}
FOOT = 7

run, names = sys.argv[1], sys.argv[2:]
s = Setup(run)
curves = load_primitive_set(s.rig, s.dir / "model_njf_direct_s100.json").curves
out = Path(__file__).resolve().parents[1] / "renders" / "poses" / f"errors_field_{run}.json"
errors = json.loads(out.read_text()) if out.exists() else {}
clips = {}
for n in names:
    if n == "bind":
        pose, seed = s.base_pose, 1
    else:
        clip, k = n.split("_")
        if clip not in clips:
            clips[clip], _ = animation_poses(s.skeleton, FBX[clip])
        pose, seed = clips[clip][int(k)], int(k)
    target = field_target(s, pose, 8000, np.random.default_rng(seed))
    m = field_metrics(target, PrimitiveField(s.world_primitives(curves.evaluate(pose), pose)))
    r = field_metrics(target, PrimitiveField(s.world_primitives(s.base, pose)))
    errors[n] = {"mae": m["mae"], "rms": m["rms"], "ne": m["ne"], "rigid_mae": r["mae"],
                 "foot_mae": m.get(f"r{FOOT}_sum", 0) / max(m.get(f"r{FOOT}_n", 1), 1),
                 "rigid_foot_mae": r.get(f"r{FOOT}_sum", 0) / max(r.get(f"r{FOOT}_n", 1), 1)}
    print(n, {k: round(v, 3) for k, v in errors[n].items()}, flush=True)
out.write_text(json.dumps(errors, indent=1), encoding="utf-8")
