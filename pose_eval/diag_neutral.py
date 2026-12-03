"""Diagnostic: does the per-pose fit pipeline already degrade the base in the bind pose?

Compares the base fit with the neutral reference (bind pose refitted with the
morph-key pipeline, the start of every key chain) in the bind pose.
"""
import sys
from common import Setup, pose_target, composition_metrics, REGIONS, write_json
import numpy as np
from primitive_set_io import load_primitive_set

s = Setup(sys.argv[1] if len(sys.argv) > 1 else "final")
out = {}
tgt = pose_target(s, s.base_pose, 40000, np.random.default_rng(11))
sets = {"base": s.base}
for tag in ("", "_locked"):
    path = s.dir / f"neutral_reference{tag}.json"
    if path.exists():
        sets["neutral" + tag] = load_primitive_set(s.rig, path).base
for name, local in sets.items():
    r = composition_metrics(s, tgt, s.world_primitives(local, s.base_pose), 40000, np.random.default_rng(12))
    reg = {REGIONS[i]: 0.5 * (r[f"r{i}_sum_m2c"] / max(r[f"r{i}_n_m2c"], 1) + r[f"r{i}_sum_c2m"] / max(r[f"r{i}_n_c2m"], 1))
           for i in range(len(REGIONS))}
    out[name] = {"chamfer": r["chamfer"], "rms": r["rms"], "regions": reg}
    if name != "base":
        size = np.exp(np.mean(np.log(s.base.local_radii), axis=1))
        c0, r0, _ = s.transform.apply(s.base, s.transform.pose_map(s.base_pose))
        c1, r1, _ = s.transform.apply(local, s.transform.pose_map(s.base_pose))
        shift = np.linalg.norm(np.asarray(c1) - np.asarray(c0), axis=1)
        dlr = np.abs(np.log(np.asarray(r1) / np.asarray(r0))).max(axis=1)
        out[name].update(shift_median=float(np.median(shift)), shift_max=float(shift.max()),
                         dlogr_median=float(np.median(dlr)), dlogr_max=float(dlr.max()),
                         moved_over_5pct_height=int((shift > 0.05 * s.height).sum()))
    print(name, {k: (round(v * 1e3, 3) if isinstance(v, float) and k in ("chamfer", "rms") else v)
                 for k, v in out[name].items() if k != "regions"})
    print("   regions [1e-3]:", {k: round(v * 1e3, 2) for k, v in reg.items()})
write_json(s.dir / "diag_neutral.json", out)
