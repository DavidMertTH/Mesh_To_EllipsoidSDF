"""Morph poses copy a detail zone's fit when the zone's own joints did not move."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from native_morph import _pose_rotations, rotation_distances  # noqa: E402
from pose_correctives import PoseCorrectiveWorker, _zone_sources  # noqa: E402
from skeleton import Bone, Pose, Skeleton  # noqa: E402
from mesh_settings import rotation_matrix  # noqa: E402


def _arm():
    """shoulder -> elbow -> wrist -> finger, all along +x."""
    bones = [Bone("shoulder", 0)]
    for i, name in enumerate(("elbow", "wrist", "finger"), start=1):
        bone = Bone(name, i, i - 1)
        bone.local_bind_transform[0, 3] = 0.3
        bones.append(bone)
    return Skeleton(bones)


def _bent(skeleton, **degrees):
    locals_ = {}
    for name, angle in degrees.items():
        i = skeleton.bone_index(name)
        m = skeleton.bones[i].local_bind_transform.copy()
        m[:3, :3] = rotation_matrix(0, 0, angle)
        locals_[i] = m
    return Pose("test", locals_)


class ZoneBonesTest(unittest.TestCase):
    def test_only_joints_inside_the_zone_count(self):
        skeleton = _arm()
        # hand zone: vertices skinned by wrist and finger (and a little forearm)
        vertices = np.zeros((4, 3), np.float32)
        joints = np.array([[1, 2], [2, 3], [3, 3], [2, 2]])
        weights = np.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0], [1.0, 0.0]])
        zone = SimpleNamespace(index=0, vertex_indices=np.arange(4))
        zones = SimpleNamespace(zones=[zone], labels=np.array([-1, 0, 0]),
                                zone_indices=lambda: [0])
        base = SimpleNamespace(bone_assignments=np.array([1, 2, 3]),
                               attachment_joints=np.array([[1, 0], [2, 1], [3, 2]]),
                               attachment_weights=np.array([[1.0, 0.0], [0.7, 0.3], [1.0, 0.0]]))
        worker = SimpleNamespace(_base=base)
        rig = SimpleNamespace(skeleton=skeleton, vertices=vertices,
                              skin_joints=joints, skin_weights=weights)
        bones = PoseCorrectiveWorker._zone_relative_bones(worker, zones, rig)
        # elbow (1) only places the zone; wrist (2) and finger (3) shape it
        np.testing.assert_array_equal(bones[0], [2, 3])

    def test_elbow_bend_reuses_the_hand_zone_but_a_wrist_bend_does_not(self):
        skeleton = _arm()
        fitted = [_pose_rotations(skeleton, None),
                  _pose_rotations(skeleton, _bent(skeleton, elbow=40)),
                  _pose_rotations(skeleton, _bent(skeleton, wrist=30))]
        zone_bones = {0: np.array([2, 3]), 1: np.array([], np.int64)}

        def sources(pose):
            raw = rotation_distances(_pose_rotations(skeleton, pose)[None], np.asarray(fitted))
            return _zone_sources(raw, zone_bones)

        # a new elbow angle: the hand is shaped as in the most recent pose
        # with the same wrist and finger -> the elbow pose (index 1)
        self.assertEqual(sources(_bent(skeleton, elbow=90)), {0: 1, 1: 2})
        # same wrist bend as fitted pose 2, other elbow -> reuse pose 2
        self.assertEqual(sources(_bent(skeleton, elbow=60, wrist=30))[0], 2)
        # a wrist angle never fitted -> the zone must be refitted
        self.assertNotIn(0, sources(_bent(skeleton, wrist=10)))


if __name__ == "__main__":
    unittest.main()
