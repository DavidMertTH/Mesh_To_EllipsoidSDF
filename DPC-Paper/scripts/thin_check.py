"""List degenerate (needle- or disk-like) primitives of a base fit, in mm for a 1.80 m character.

    "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/.venv/Scripts/python.exe" scripts/thin_check.py <run> ...
"""
import sys
sys.path.insert(0, "C:/Users/dmertens/AMA#/Mesh_To_EllipsoidSDF/pose_eval")
import numpy as np  # noqa: E402
from common import Setup  # noqa: E402
for run in sys.argv[1:]:
    s = Setup(run)
    mm = 1800.0 / float(np.ptp(s.skinned(s.base_pose)[:, 1]))
    names = [b.name.split(":")[-1] for b in s.skeleton.bones]
    r = np.sort(np.asarray(s.base.local_radii, float), axis=1) * mm
    bad = np.flatnonzero((r[:, 0] < 2.0) | (r[:, 2] / r[:, 0] > 8))
    print(run, len(r), "primitives;", len(bad), "thin:")
    for i in bad:
        print(f"  {i:4d} {names[s.base.bone_assignments[i]]:18s} radii {r[i, 0]:6.2f} {r[i, 1]:6.2f} {r[i, 2]:6.2f} mm")
