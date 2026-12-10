"""Which joints drive a primitive's joint function (morph_function.context_joints)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import morph_function
from bone_ellipsoid_mapper import BoneLocalEllipsoids
from morph_function import context_joints

# 0 hips -> 1 up leg -> 2 leg -> 3 foot;  0 -> 4 spine -> 5 arm
PARENTS = np.array([-1, 0, 1, 2, 0, 4])


def knee_primitive(weights):
    """One primitive on the leg (bone 2) with the given attachment (joint, weight) pairs."""
    joints = np.array([[j for j, _ in weights]], np.int32)
    values = np.array([[w for _, w in weights]], np.float32)
    return BoneLocalEllipsoids(
        local_centers=np.zeros((1, 3), np.float32), local_radii=np.ones((1, 3), np.float32),
        local_rotations=np.array([[0, 0, 0, 1]], np.float32), bone_assignments=np.array([2], np.int32),
        attachment_joints=joints, attachment_weights=values)


class ContextJointsTest(unittest.TestCase):
    def test_leaked_weight_of_a_distant_bone_is_not_an_input(self):
        # SMPL-X: the knee carries ~1e-4 of the shoulder; the knee must not follow the arm.
        base = knee_primitive([(2, 0.70), (1, 0.30), (3, 0.0014), (5, 0.00014)])
        joints = context_joints(base, 0, base.bone_assignments, PARENTS, np.ones(6, bool))
        self.assertEqual(joints, [1, 2, 3])

    def test_parent_and_children_stay_without_attachment_weight(self):
        base = knee_primitive([(2, 1.0), (2, 0.0), (2, 0.0), (2, 0.0)])
        joints = context_joints(base, 0, base.bone_assignments, PARENTS, np.ones(6, bool))
        self.assertEqual(joints, [1, 2, 3])

    def test_a_real_attachment_of_a_distant_bone_stays(self):
        threshold = morph_function.CONTEXT_MIN_ATTACHMENT
        base = knee_primitive([(2, 0.6), (5, threshold), (4, 0.5 * threshold), (3, 0.0)])
        joints = context_joints(base, 0, base.bone_assignments, PARENTS, np.ones(6, bool))
        self.assertEqual(joints, [1, 2, 3, 5])         # spine (3 joints away, weak) is left out

    def test_a_weak_attachment_two_joints_away_stays(self):
        # Grandparents and siblings carry real information (the hips for a knee primitive).
        base = knee_primitive([(2, 0.9), (0, 0.001), (1, 0.099), (3, 0.0)])
        joints = context_joints(base, 0, base.bone_assignments, PARENTS, np.ones(6, bool))
        self.assertEqual(joints, [0, 1, 2, 3])

    def test_resting_joints_are_left_out(self):
        base = knee_primitive([(2, 0.7), (1, 0.3), (3, 0.0), (5, 0.0)])
        varying = np.ones(6, bool)
        varying[1] = False
        joints = context_joints(base, 0, base.bone_assignments, PARENTS, varying)
        self.assertEqual(joints, [2, 3])


if __name__ == "__main__":
    unittest.main()
