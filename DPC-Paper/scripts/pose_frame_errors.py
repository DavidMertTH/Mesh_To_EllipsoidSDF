"""Chamfer distance (mm, 1.80 m character) of a DPC in single animation frames, for figure labels.

Same metric as pose_eval/evaluate.py (visible skin vs. outer union surface, M samples).
Writes renders/poses/errors.json {"dance_45": mm, ...}.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/pose_frame_errors.py \
        sq300 dance_45 dance_150 fight_45 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")

import numpy as np  # noqa: E402

from common import Setup, animation_poses, composition_metrics, pose_target  # noqa: E402
from primitive_set_io import load_primitive_set  # noqa: E402

MM_PER_UNIT = 907.4          # T-Pose rig scaled to 1.80 m (README)
FBX = {"dance": "Dancing.fbx", "fight": "Fight Idle.fbx"}
M = 40000

run, names = sys.argv[1], sys.argv[2:]
s = Setup(run)
curves = load_primitive_set(s.rig, s.dir / "model_njf_direct_s100.json").curves
out = Path(__file__).resolve().parents[1] / "renders" / "poses" / "errors.json"
errors = json.loads(out.read_text()) if out.exists() else {}
clips = {}
for n in names:
    clip, k = n.split("_")
    if clip not in clips:
        clips[clip], _ = animation_poses(s.skeleton, FBX[clip])
    pose = clips[clip][int(k)]
    target = pose_target(s, pose, M, np.random.default_rng(int(k)))
    prims = s.world_primitives(curves.evaluate(pose), pose)
    rigid = s.world_primitives(s.base, pose)
    e = composition_metrics(s, target, prims, M, np.random.default_rng(int(k) + 7))["chamfer"] * MM_PER_UNIT
    r = composition_metrics(s, target, rigid, M, np.random.default_rng(int(k) + 7))["chamfer"] * MM_PER_UNIT
    errors[n] = e
    print(f"{n}: neural JF {e:.2f} mm, rigid {r:.2f} mm", flush=True)
out.write_text(json.dumps(errors, indent=1), encoding="utf-8")
