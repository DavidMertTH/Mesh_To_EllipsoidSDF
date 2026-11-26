"""Unit tests for detail_zone_pose (detail zones in the morph-pose fits)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import detail_zone_pose as dzp  # noqa: E402
import detail_zones as dz  # noqa: E402
from skeleton import quat_from_matrix, quat_multiply  # noqa: E402


def _rotation(axis, angle):
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _quat_matrix(q):
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class FrameTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 5
        self.linear = np.stack([_rotation(rng.normal(size=3), rng.uniform(0, 3)) for _ in range(self.n)])
        self.offset = rng.normal(size=(self.n, 3))
        self.prefix = np.array([quat_from_matrix(_rotation(rng.normal(size=3), rng.uniform(0, 3)))
                                for _ in range(self.n)])
        self.local_c = rng.normal(size=(self.n, 3))
        self.local_q = np.array([quat_from_matrix(_rotation(rng.normal(size=3), rng.uniform(0, 3)))
                                 for _ in range(self.n)])
        self.frame = dzp.rigid(_rotation([1, 2, 3], 0.7), np.array([0.3, -0.2, 0.5]))

    def test_frame_parameterization_matches_world_then_frame(self):
        world_c = np.einsum("nij,nj->ni", self.linear, self.local_c) + self.offset
        world_q = np.array([quat_multiply(p, q) for p, q in zip(self.prefix, self.local_q)])
        lin, off, pre = dzp.frame_parameterization(self.linear, self.offset, self.prefix, self.frame)
        frame_c = np.einsum("nij,nj->ni", lin, self.local_c) + off
        frame_q = np.array([quat_multiply(p, q) for p, q in zip(pre, self.local_q)])
        np.testing.assert_allclose(frame_c, dzp.apply(self.frame, world_c), atol=1e-5)
        for fq, wq in zip(frame_q, world_q):
            np.testing.assert_allclose(_quat_matrix(fq), self.frame[:3, :3] @ _quat_matrix(wq), atol=1e-5)
        back_c, back_q = dzp.frame_to_world(self.frame, frame_c, frame_q)
        np.testing.assert_allclose(back_c, world_c, atol=1e-5)
        for bq, wq in zip(back_q, world_q):
            np.testing.assert_allclose(_quat_matrix(bq), _quat_matrix(wq), atol=1e-5)

    def test_fit_from_rig_inverts_the_display_rotation(self):
        from mesh_settings import rotation_matrix
        angles, pivot = (10.0, -25.0, 40.0), np.array([0.1, 0.2, -0.3])
        fit = np.random.default_rng(1).normal(size=(6, 3))
        m = rotation_matrix(*angles)
        rig = (fit - pivot) @ m + pivot              # MainWindow._fitted_parameters_in_rig_space
        np.testing.assert_allclose(dzp.apply(dzp.fit_from_rig(angles, pivot), rig), fit, atol=1e-5)
        np.testing.assert_allclose(dzp.fit_from_rig((0, 0, 0), pivot), np.eye(4))


class CarveTest(unittest.TestCase):
    def test_identity_frame_matches_axis_aligned_carve(self):
        rng = np.random.default_rng(3)
        grid = rng.normal(size=(9, 10, 11)).astype(np.float32) - 0.3
        origin, dx = np.array([-1.0, -1.1, -0.9], np.float32), 0.2
        zone = SimpleNamespace(core_lo=np.full(3, -0.4, np.float32), core_hi=np.full(3, 0.3, np.float32))
        expected = dz.carve_grid(grid, origin, dx, [zone])
        got = dzp.carve_posed_grid(grid, origin, dx, [(zone.core_lo, zone.core_hi, np.eye(4))])
        np.testing.assert_allclose(got, expected, atol=1e-5)

    def test_rotated_box_carves_exactly(self):
        grid = np.full((12, 12, 12), -1.0, np.float32)
        origin, dx = np.full(3, -1.2, np.float32), 0.2
        lo, hi = np.array([-0.2, -0.6, -0.2]), np.array([0.2, 0.6, 0.2])
        frame = dzp.rigid(_rotation([0, 0, 1], np.pi / 2), np.zeros(3))   # box lies along x in world
        out = dzp.carve_posed_grid(grid, origin, dx, [(lo, hi, frame)])
        iz, iy, ix = np.meshgrid(np.arange(12), np.arange(12), np.arange(12), indexing="ij")
        pts = origin + (np.stack([ix, iy, iz], -1).reshape(-1, 3) + 0.5) * dx
        expected = np.maximum(-1.0, -dz.box_sdf(dzp.apply(frame, pts), lo, hi))
        np.testing.assert_allclose(out.reshape(-1), expected, atol=1e-5)
        self.assertGreater(float(out[6, 6, 8]), 0.0)    # (x = 0.5, 0.1, 0.1): inside the rotated box
        self.assertLess(float(out[6, 8, 6]), 0.0)       # (0.1, 0.5, 0.1): outside it


class _Bone:
    def __init__(self, parent):
        self.parent_index = parent


class _Skeleton:
    """root(0) -> arm(1) -> hand(2) -> finger_a(3), finger_b(4); world = rotations about z."""

    def __init__(self):
        self.bones = [_Bone(-1), _Bone(0), _Bone(1), _Bone(2), _Bone(2)]
        self.positions = np.array([[0, 0, 0], [0.2, 0, 0], [0.6, 0, 0], [0.8, 0.05, 0], [0.8, -0.05, 0]])

    def compute_world_transforms(self, pose):
        angle = 0.0 if pose is None else float(pose)
        out = []
        for b, p in enumerate(self.positions):
            m = np.eye(4)
            if b >= 2:                      # the hand and its fingers turn about the wrist
                r = _rotation([0, 0, 1], angle)
                m[:3, :3] = r
                m[:3, 3] = r @ (p - self.positions[2]) + self.positions[2]
            else:
                m[:3, 3] = p
            out.append(m)
        return np.array(out)


class AnchorTest(unittest.TestCase):
    def test_anchor_is_lowest_common_ancestor(self):
        sk = _Skeleton()
        joints = np.array([[3, 0], [4, 0], [3, 0], [2, 0], [1, 0]])
        weights = np.array([[1.0, 0], [1.0, 0], [0.9, 0.1], [1.0, 0], [1.0, 0]])
        self.assertEqual(dzp.anchor_bone(sk, joints, weights, [0, 1, 2]), 2)    # two fingers -> hand
        self.assertEqual(dzp.anchor_bone(sk, joints, weights, [0, 2]), 3)       # one finger
        self.assertEqual(dzp.anchor_bone(sk, joints, weights, [0, 1, 4]), 1)    # finger + arm -> arm

    def test_zone_frame_maps_the_posed_hand_back(self):
        sk = _Skeleton()
        record = dzp.ZoneRecord(zones=[], labels=np.array([0]), dx=0.1, jobs={},
                                fit_from_rig=np.eye(4), vertex_count=1, anchors={0: 2})
        point = np.array([[0.9, 0.02, 0.01]])
        angle = 0.8
        r = _rotation([0, 0, 1], angle)
        posed = (point - sk.positions[2]) @ r.T + sk.positions[2]
        frame = dzp.zone_frame(record, 0, sk, None, angle)
        np.testing.assert_allclose(dzp.apply(frame, posed), point, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
