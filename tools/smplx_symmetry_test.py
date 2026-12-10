"""SMPL-X rigs are mirror-symmetric (smplx_body.build_rig, symmetric=True default).

    .venv/Scripts/python.exe tools/smplx_symmetry_test.py

The SMPL-X mesh is symmetric, its joint regressor and skin weights are not (up to
2 % of the height off in posed bodies).  For three bodies:

* every joint lies at its twin's mirror position (midline joints on the plane);
* every vertex's 4 skin weights equal its mirror vertex's, left/right bones swapped;
* symmetric preset poses (A-pose, arms down, sit, fist ...) give mirrored meshes;
* ``symmetric=False`` keeps the model's own (asymmetric) values.

Skipped when the SMPL-X model files are missing.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import smplx_body  # noqa: E402

SYMMETRIC_POSES = ("T-Pose", "A-Pose", "Arms down", "Arms forward", "Sit", "Hands relaxed", "Fist")


def mirror_swap(names):
    def other(n):
        return n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")
    return np.array([names.index(other(n)) for n in names])


@unittest.skipUnless(smplx_body.model_available(gender="female") and smplx_body.model_available(gender="male")
                     and smplx_body.model_available(gender="neutral"), "SMPL-X model files missing")
class SmplxSymmetryTest(unittest.TestCase):
    BODIES = (("female", np.random.default_rng(1).normal(0, 1, 10)),
              ("male", np.random.default_rng(2).normal(0, 2, 10)),
              ("neutral", None))

    def measure(self, rig):
        from skinning import deform_mesh
        v = rig.vertices.astype(np.float64)
        height = float(np.ptp(v[:, 1]))
        index, plane, worst = smplx_body.mirror_vertices(v)
        self.assertLess(worst, smplx_body.MIRROR_TOLERANCE)
        names = [b.name for b in rig.skeleton.bones]
        swap = mirror_swap(names)
        joints = np.array([np.linalg.inv(b.inverse_bind_matrix)[:3, 3] for b in rig.skeleton.bones])
        twin = joints[swap].copy()
        twin[:, 0] = 2 * plane - twin[:, 0]
        weights = np.zeros((len(v), len(names)))
        np.put_along_axis(weights, rig.skin_joints.astype(int), rig.skin_weights, axis=1)
        posed = 0.0
        for pose in rig.poses:
            if pose.name not in SYMMETRIC_POSES:
                continue
            p = np.asarray(deform_mesh(rig.vertices, rig.skin_joints, rig.skin_weights,
                                       rig.skeleton.compute_skin_matrices(pose)), np.float64)
            m = p[index].copy()
            m[:, 0] = 2 * plane - m[:, 0]
            posed = max(posed, float(np.linalg.norm(p - m, axis=1).max()) / height)
        return (float(np.linalg.norm(joints - twin, axis=1).max()) / height,
                float(np.abs(weights - weights[index][:, swap]).sum(1).max()), posed)

    def test_symmetric_rig(self):
        for gender, betas in self.BODIES:
            with self.subTest(gender=gender):
                joint, weight, posed = self.measure(smplx_body.build_rig(gender, betas))
                self.assertLess(joint, 1e-6)
                self.assertLess(weight, 1e-6)
                self.assertLess(posed, 5e-5)          # float32 vertices
                print(f"{gender:7s} symmetric: joints {joint:.1e}, weights {weight:.1e}, posed {posed:.1e} of height")

    def test_model_values_kept_on_request(self):
        gender, betas = self.BODIES[0]
        joint, weight, posed = self.measure(smplx_body.build_rig(gender, betas, symmetric=False))
        self.assertGreater(joint, 1e-3)
        self.assertGreater(weight, 0.1)
        self.assertGreater(posed, 1e-3)
        print(f"model values: joints {joint:.1e}, weights {weight:.1e}, posed {posed:.1e} of height")

    def test_preview_joints_match_rig(self):
        gender, betas = self.BODIES[1]
        rig = smplx_body.build_rig(gender, betas)
        preview = smplx_body.preview_body(gender, betas)
        joints = np.array([np.linalg.inv(b.inverse_bind_matrix)[:3, 3] for b in rig.skeleton.bones])
        np.testing.assert_allclose(preview["joints"], joints, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=1)
