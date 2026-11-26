"""Motion-consistent bone awareness: drift measure, penalty gradient, joint split."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import bone_motion as bm  # noqa: E402
from ellipsoid import best_device  # noqa: E402
from mesh_settings import rotate_mesh, rotation_matrix  # noqa: E402
from optimization import OptimizationWorker  # noqa: E402
from skinning import deform_mesh  # noqa: E402
from tools.native_pose_ui_test import make_rig  # noqa: E402

DEVICE = best_device()
JOINT = np.array([1.0, 0.0, 0.0])


def _tube(length=2.0, half=0.1, rings=21):
    """Square tube along x from 0 to ``length``, closed at both ends."""
    xs = np.linspace(0.0, length, rings)
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    verts = np.array([[x, y, z] for x in xs for y, z in corners], dtype=np.float32)
    faces = []
    for r in range(rings - 1):
        for k in range(4):
            a, b = r * 4 + k, r * 4 + (k + 1) % 4
            c, d = a + 4, b + 4
            faces += [[a, b, d], [a, d, c]]
    last = (rings - 1) * 4
    faces += [[0, 2, 1], [0, 3, 2], [last, last + 1, last + 2], [last, last + 2, last + 3]]
    return verts, np.asarray(faces, dtype=np.int32)


def _hinge_data(angle_deg=90.0):
    """Bone 0 owns x < 1, bone 1 owns x >= 1; one test pose bends bone 1."""
    verts, faces = _tube()
    joints = np.zeros((len(verts), 4), np.int32)
    weights = np.zeros((len(verts), 4), np.float32)
    joints[:, 0] = (verts[:, 0] >= 1.0 - 1.0e-6).astype(np.int32)
    weights[:, 0] = 1.0
    rot = rotation_matrix(0, 0, angle_deg).astype(np.float64)
    hinge = np.eye(4)
    hinge[:3, :3] = rot
    hinge[:3, 3] = JOINT - rot @ JOINT
    mats = np.stack([np.eye(4), hinge])[None]                 # (1 pose, 2 bones)
    quats = bm._matrices_to_quats(mats[:, :, :3, :3])
    return bm.RigMotionData(
        vertices=verts, faces=faces, skin_joints=joints, skin_weights=weights,
        pose_matrices=mats, pose_quats=quats,
        joint_positions=np.array([[0.0, 0, 0], JOINT]),
        parent_indices=np.array([-1, 0]), joint_mobile=np.array([False, True]))


def _shift_data(shift=0.05, half=0.1):
    """Bone 1 (x >= 1) slides by ``-shift`` along y in the one test pose."""
    verts, faces = _tube(half=half)
    joints = np.zeros((len(verts), 4), np.int32)
    weights = np.zeros((len(verts), 4), np.float32)
    joints[:, 0] = (verts[:, 0] >= 1.0 - 1.0e-6).astype(np.int32)
    weights[:, 0] = 1.0
    slide = np.eye(4)
    slide[1, 3] = -shift
    mats = np.stack([np.eye(4), slide])[None]
    quats = bm._matrices_to_quats(mats[:, :, :3, :3])
    return bm.RigMotionData(
        vertices=verts, faces=faces, skin_joints=joints, skin_weights=weights,
        pose_matrices=mats, pose_quats=quats,
        joint_positions=np.array([[0.0, 0, 0], JOINT]),
        parent_indices=np.array([-1, 0]), joint_mobile=np.array([False, True]))


def _drift(data, centers, radii, rotations, measure=bm.MEASURE_MATERIAL, band=None):
    field = bm.BoneMotionField(data, DEVICE, measure=measure, visible_band=band)
    return field.probe_drift(np.asarray(centers, np.float32), np.asarray(radii, np.float32),
                             np.asarray(rotations, np.float32))


IDENTITY = [[0.0, 0.0, 0.0, 1.0]]


class DriftMeasureTest(unittest.TestCase):
    def test_primitive_inside_one_bone_does_not_drift(self):
        drift = _drift(_hinge_data(), [[1.5, 0, 0]], [[0.4, 0.08, 0.08]], IDENTITY)
        self.assertLess(float(drift.max()), 1.0e-4)

    def test_primitive_across_the_joint_drifts_at_its_far_end(self):
        data = _hinge_data()
        # Centre well inside bone 1, so the mapper vote attaches it to bone 1 only.
        drift = _drift(data, [[1.3, 0, 0]], [[0.9, 0.08, 0.08]], IDENTITY)[0]
        dirs = bm.PROBE_DIRECTIONS
        tip_minus_x = int(np.argmin(dirs[:, 0]))       # the end inside bone 0
        tip_plus_x = int(np.argmax(dirs[:, 0]))
        # The -x tip sits 0.6 behind the pivot but is carried by bone 1 through
        # 90 degrees: |R(p - j) - (p - j)| = 0.6 * sqrt(2).
        self.assertAlmostEqual(float(drift[tip_minus_x]), 0.6 * np.sqrt(2.0), places=3)
        self.assertLess(float(drift[tip_plus_x]), 1.0e-4)

    def test_attachments_follow_the_mapper_vote(self):
        data = _hinge_data()
        joints, weights = bm.attachments_for_centers(data, np.array([[1.6, 0, 0], [0.3, 0, 0]]))
        self.assertEqual(int(joints[0, 0]), 1)
        self.assertEqual(int(joints[1, 0]), 0)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1.0e-6)

    def test_influences_are_padded_to_four(self):
        j, w = bm._four_influences(np.array([[1], [0]]), np.array([[2.0], [0.0]]), 2)
        self.assertEqual(j.shape, (2, 4))
        np.testing.assert_allclose(w[:, 0], [1.0, 1.0])

    def test_rotation_quaternions_round_trip(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            m = rotation_matrix(*rng.uniform(-180, 180, 3)).astype(np.float64)
            q = bm._matrices_to_quats(m[None])[0].astype(np.float64)
            x, y, z, w = q
            back = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            np.testing.assert_allclose(back, m, atol=1.0e-5)


class PenaltyGradientTest(unittest.TestCase):
    def _loss(self, radius_x, *, tape_grad=False, measure=bm.MEASURE_MATERIAL):
        data = _hinge_data()
        field = bm.BoneMotionField(data, DEVICE, measure=measure)
        c = wp.array(np.array([[1.1, 0, 0]], np.float32), dtype=wp.vec3, device=DEVICE, requires_grad=True)
        r = wp.array(np.array([[radius_x, 0.08, 0.08]], np.float32), dtype=wp.vec3,
                     device=DEVICE, requires_grad=True)
        q = wp.array(np.array(IDENTITY, np.float32).reshape(-1), dtype=wp.float32,
                     device=DEVICE, requires_grad=True)
        e = wp.array(np.ones(2, np.float32), dtype=wp.float32, device=DEVICE, requires_grad=True)
        b = wp.array(np.zeros(2, np.float32), dtype=wp.float32, device=DEVICE, requires_grad=True)
        loss = wp.zeros(1, dtype=wp.float32, device=DEVICE, requires_grad=True)
        field.refresh(c, r, q, e, b, 1, force=True)
        tape = wp.Tape()
        with tape:
            field.launch_penalty(c, r, q, e, b, loss, offset=0, count=1,
                                 weight=1.0, tol=0.05, dx=0.1)
        value = float(loss.numpy()[0])
        if not tape_grad:
            return value
        tape.backward(loss)
        return value, r.grad.numpy()[0], c.grad.numpy()[0]

    def test_penalty_shrinks_the_overhang_and_matches_finite_differences(self):
        for measure in bm.MEASURES:
            with self.subTest(measure=measure):
                value, grad_r, grad_c = self._loss(0.8, tape_grad=True, measure=measure)
                self.assertGreater(value, 0.0)
                self.assertGreater(float(grad_r[0]), 0.0)      # shorter = less drift
                self.assertTrue(np.isfinite(grad_c).all())
                h = 1.0e-3
                fd = (self._loss(0.8 + h, measure=measure)
                      - self._loss(0.8 - h, measure=measure)) / (2.0 * h)
                self.assertAlmostEqual(float(grad_r[0]), fd, delta=0.05 * abs(fd) + 1.0e-4)

    def test_no_penalty_within_tolerance(self):
        for measure in bm.MEASURES:
            with self.subTest(measure=measure):
                self.assertEqual(self._loss(0.1, measure=measure), 0.0)


class SurfaceMeasureTest(unittest.TestCase):
    """Shape drift against the posed skin: only what would show counts."""

    def test_buried_overlap_past_the_joint_is_free(self):
        # A thin core rod on bone 1 reaching 0.15 past the joint into a fat
        # tube; bending 45 degrees swings its tip 0.115 but keeps it deep inside.
        hinge = _hinge_data(45.0)
        verts, faces = _tube(half=0.3)
        data = bm.RigMotionData(
            vertices=verts, faces=faces, skin_joints=hinge.skin_joints,
            skin_weights=hinge.skin_weights, pose_matrices=hinge.pose_matrices,
            pose_quats=hinge.pose_quats, joint_positions=hinge.joint_positions,
            parent_indices=hinge.parent_indices, joint_mobile=hinge.joint_mobile)
        args = (data, [[1.35, 0, 0]], [[0.5, 0.05, 0.05]], IDENTITY)
        tip = int(np.argmin(bm.PROBE_DIRECTIONS[:, 0]))
        material = _drift(*args)[0]
        self.assertAlmostEqual(float(material[tip]), 0.15 * np.sqrt(2 - np.sqrt(2)), places=3)
        surface = _drift(*args, measure=bm.MEASURE_SURFACE)
        self.assertLess(float(surface.max()), 1.0e-4)

    def test_poke_out_and_visible_gap_count_buried_sinking_does_not(self):
        # Bone 1 slides 0.05 down in y; the primitive stays on bone 0 and its
        # edge probes at x = 1.024 sit 0.029 under bone 1's skin.
        data = _shift_data()
        dirs = bm.PROBE_DIRECTIONS
        flat = np.abs(dirs[:, 2]) < 1e-6
        up = int(np.flatnonzero((dirs[:, 0] > 0.5) & (dirs[:, 1] > 0.5) & flat)[0])
        down = int(np.flatnonzero((dirs[:, 0] > 0.5) & (dirs[:, 1] < -0.5) & flat)[0])
        side = int(np.flatnonzero((dirs[:, 0] > 0.5) & (np.abs(dirs[:, 1]) < 1e-6)
                                  & (dirs[:, 2] > 0.5))[0])
        drift = _drift(data, [[0.6, 0, 0]], [[0.6, 0.1, 0.1]], IDENTITY,
                       measure=bm.MEASURE_SURFACE, band=0.05)[0]
        depth = 0.1 - 0.1 / np.sqrt(2.0)
        self.assertAlmostEqual(float(drift[up]), 0.05 - depth, places=3)          # pokes out
        visible = 1.0 - depth / 0.05
        self.assertAlmostEqual(float(drift[down]), 0.05 * visible, places=3)      # gap, faded
        self.assertLess(float(drift[side]), 1.0e-4)                               # slides along
        # The same probes of a thin rod 0.079 deep: neither shows.
        rod = ([[0.6, 0, 0]], [[0.6, 0.03, 0.03]], IDENTITY)
        buried = _drift(data, *rod, measure=bm.MEASURE_SURFACE, band=0.05)[0]
        self.assertLess(float(max(buried[up], buried[down], buried[side])), 1.0e-4)
        self.assertAlmostEqual(float(_drift(data, *rod)[0][up]), 0.05, places=3)


class JointSplitTest(unittest.TestCase):
    def test_cut_lands_on_the_joint(self):
        field = bm.BoneMotionField(_hinge_data(), DEVICE)
        axis, s = field.joint_split([1.2, 0, 0], [0.8, 0.08, 0.08], np.eye(3))
        self.assertEqual(axis, 0)
        self.assertAlmostEqual(s, -0.2, places=5)
        self.assertIsNone(field.joint_split([1.6, 0, 0], [0.3, 0.08, 0.08], np.eye(3)))

    def _worker(self, data, *, surface=True, overlap=0.0):
        target = np.full((40, 10, 10), -0.01, dtype=np.float32)
        return OptimizationWorker(
            sdf_target_np=target, origin=np.array([0.0, -0.25, -0.25], np.float32),
            dx=0.05, n=40, num_ellipsoids=1, num_steps=1, local_fit=False,
            superfit=False, bone_aware=True,
            bone_centers_np=np.array([[0.5, 0, 0], [1.5, 0, 0]], np.float32),
            bone_motion_data=data, bone_motion_split_vox=2.0,
            bone_motion_surface=surface, bone_motion_split_overlap=overlap)

    def test_worker_detects_and_splits_the_straddler(self):
        centers = np.array([[1.2, 0, 0], [1.6, 0, 0]], np.float32)
        radii = np.array([[0.8, 0.08, 0.08], [0.3, 0.08, 0.08]], np.float32)
        rots = np.array(IDENTITY * 2, np.float32)
        for surface in (True, False):
            with self.subTest(surface=surface):
                worker = self._worker(_hinge_data(), surface=surface)
                order, cuts = worker._detect_joint_straddling(centers, radii, rots)
                self.assertEqual(list(order), [0])
                axis, s = cuts[0]
                cc, cr, _cq, _ce, _cb = worker._split_primitive_at(
                    centers[0], radii[0], rots[0], None, None, axis, s)
                # Without overlap the children tile [0.4, 2.0] and meet at x = 1.
                lo = np.sort(cc[:, 0] - cr[:, 0])
                hi = np.sort(cc[:, 0] + cr[:, 0])
                np.testing.assert_allclose([lo[0], hi[0], hi[1]], [0.4, 1.0, 2.0], atol=1.0e-5)
                self.assertAlmostEqual(float(lo[1]), 1.0, places=5)
                measure = worker._bone_motion_measure
                before = _drift(worker._bone_motion_data, centers[:1], radii[:1], rots[:1],
                                measure=measure).max()
                after = _drift(worker._bone_motion_data, cc, cr, rots, measure=measure).max()
                # Only the skin blend right at the pivot is left.
                self.assertLess(float(after), 0.2 * float(before))

    def test_split_children_overlap_inside_the_joint(self):
        worker = self._worker(_hinge_data(), overlap=0.5)
        axis, s = 0, -0.2                                 # joint at x = 1
        cc, cr, _cq, _ce, _cb = worker._split_primitive_at(
            np.array([1.2, 0, 0], np.float32), np.array([0.8, 0.08, 0.06], np.float32),
            np.array(IDENTITY[0], np.float32), None, None, axis, s)
        o = 0.5 * np.sqrt(0.08 * 0.06)
        lo = cc[:, 0] - cr[:, 0]
        hi = cc[:, 0] + cr[:, 0]
        np.testing.assert_allclose(lo, [0.4, 1.0 - o], atol=1.0e-5)
        np.testing.assert_allclose(hi, [1.0 + o, 2.0], atol=1.0e-5)
        np.testing.assert_allclose(cr[:, 1:], [[0.08, 0.06]] * 2, atol=1.0e-7)
        # Never past the parent's own end.
        cc, cr, *_ = worker._split_primitive_at(
            np.array([1.2, 0, 0], np.float32), np.array([0.8, 2.0, 2.0], np.float32),
            np.array(IDENTITY[0], np.float32), None, None, axis, s)
        self.assertLessEqual(float((cc[:, 0] + cr[:, 0]).max()), 2.0 + 1.0e-5)
        self.assertGreaterEqual(float((cc[:, 0] - cr[:, 0]).min()), 0.4 - 1.0e-5)

    def test_merge_back_across_the_joint_is_vetoed(self):
        centers = np.array([[0.7, 0, 0], [1.4, 0, 0]], np.float32)
        radii = np.array([[0.3, 0.08, 0.08], [0.4, 0.08, 0.08]], np.float32)
        rots = np.array(IDENTITY * 2, np.float32)
        for surface in (True, False):
            with self.subTest(surface=surface):
                worker = self._worker(_hinge_data(), surface=surface)
                veto = worker._merge_straddles_joint(
                    0, 1, np.array([1.2, 0, 0], np.float32),
                    np.array([0.8, 0.08, 0.08], np.float32),
                    np.array(IDENTITY[0], np.float32), np.ones(2, np.float32),
                    np.zeros(2, np.float32), centers, radii, rots, None, None)
                self.assertTrue(veto)

    def test_disabled_without_rig_data(self):
        worker = self._worker(None)
        order, cuts = worker._detect_joint_straddling(
            np.array([[1.2, 0, 0]], np.float32), np.array([[0.8, 0.08, 0.08]], np.float32),
            np.array(IDENTITY, np.float32))
        self.assertEqual(len(order), 0)
        self.assertIsNone(worker._new_bone_motion_field())


class RigFrameTest(unittest.TestCase):
    def test_fit_frame_matches_the_rotated_posed_mesh(self):
        rig = make_rig()
        pose = rig.poses[1]
        pivot = np.array([0.3, 0.1, -0.2])
        data = bm.build_rig_motion(
            rig.skeleton, rig.vertices, rig.faces, rig.skin_joints, rig.skin_weights, pose,
            frame_rotation=rotation_matrix(10, 20, 30), frame_pivot=pivot, num_poses=3)
        posed = deform_mesh(rig.vertices, rig.skin_joints, rig.skin_weights,
                            rig.skeleton.compute_skin_matrices(pose))
        np.testing.assert_allclose(data.vertices, rotate_mesh(posed, 10, 20, 30, center=pivot),
                                   atol=1.0e-5)
        self.assertEqual(data.num_poses, 3)
        self.assertTrue(data.joint_mobile[1])
        self.assertFalse(data.joint_mobile[0])

    def test_test_poses_respect_joint_limits_and_are_deterministic(self):
        rig = make_rig()
        a = bm.sample_rom_poses(rig.skeleton, 5, seed=4)
        b = bm.sample_rom_poses(rig.skeleton, 5, seed=4)
        for pa, pb in zip(a, b):
            np.testing.assert_array_equal(pa.bone_locals[1], pb.bone_locals[1])
            self.assertNotIn(0, pa.bone_locals)        # root has no limits


class ZoneFrameTest(unittest.TestCase):
    CENTER = np.array([1.2, 0.1, -0.3])
    SCALE = 3.5

    def test_zone_frame_scales_the_drift_and_nothing_else(self):
        data = _hinge_data()
        zone = data.transformed(self.CENTER, self.SCALE)
        centers = np.array([[1.1, 0, 0], [1.5, 0.02, 0]], np.float32)
        radii = np.array([[0.8, 0.08, 0.08], [0.3, 0.06, 0.07]], np.float32)
        rots = np.array(IDENTITY * 2, np.float32)
        for measure in bm.MEASURES:
            with self.subTest(measure=measure):
                world = _drift(data, centers, radii, rots, measure=measure)
                local = _drift(zone, (centers - self.CENTER) * self.SCALE, radii * self.SCALE,
                               rots, measure=measure)
                np.testing.assert_allclose(local, world * self.SCALE, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(zone.joint_positions,
                                   (data.joint_positions - self.CENTER) * self.SCALE, atol=1e-6)

    def test_job_file_round_trip(self):
        import tempfile
        data = _hinge_data().transformed(self.CENTER, self.SCALE)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "job.npz")
            np.savez(path, vertices=np.zeros((1, 3)), **data.to_arrays())
            with np.load(path) as archive:
                back = bm.RigMotionData.from_arrays(archive)
            with np.load(path) as archive:
                self.assertIsNone(bm.RigMotionData.from_arrays(archive, prefix="other_"))
        for name in bm.RigMotionData._ARRAYS:
            np.testing.assert_array_equal(getattr(back, name), getattr(data, name))

    def test_zone_kwargs_keep_physical_tolerances_and_skip_bone_caps(self):
        data = _hinge_data()
        kwargs = {"bone_motion_tol_vox": 1.0, "bone_motion_split_vox": 2.0,
                  "bone_centers_np": np.zeros((2, 3)), "num_ellipsoids": 8}
        # one main-grid voxel = 0.5 zone units, zone grid voxel 0.05 -> ratio 10
        bm.zone_fit_kwargs(kwargs, data, 0.5, 0.05)
        self.assertTrue(kwargs["bone_aware"])
        self.assertIs(kwargs["bone_motion_data"], data)
        self.assertAlmostEqual(kwargs["bone_motion_tol_vox"], 10.0)
        self.assertAlmostEqual(kwargs["bone_motion_split_vox"], 20.0)
        self.assertNotIn("bone_centers_np", kwargs)
        untouched = {"num_ellipsoids": 8}
        self.assertEqual(bm.zone_fit_kwargs(dict(untouched), None, 0.5, 0.05), untouched)

    def test_stage_transforms_the_window_rig_per_zone(self):
        import detail_zone_stage as stage
        from types import SimpleNamespace
        data = _hinge_data()
        job = {"center": self.CENTER, "scale": self.SCALE}
        zone, voxel = stage.zone_bone_motion(SimpleNamespace(_last_bone_motion_data=data),
                                             SimpleNamespace(dx=0.02), job)
        self.assertAlmostEqual(voxel, 0.02 * self.SCALE)
        np.testing.assert_allclose(zone.vertices, (data.vertices - self.CENTER) * self.SCALE, atol=1e-5)
        none, zero = stage.zone_bone_motion(SimpleNamespace(), SimpleNamespace(dx=0.02), job)
        self.assertIsNone(none)
        self.assertEqual(zero, 0.0)

    def test_zone_worker_is_motion_aware_without_bone_caps(self):
        data = _hinge_data()
        kwargs = bm.zone_fit_kwargs({}, data, 1.0, 0.05)
        target = np.full((40, 10, 10), -0.01, dtype=np.float32)
        worker = OptimizationWorker(sdf_target_np=target, origin=np.array([0.0, -0.25, -0.25], np.float32),
                                    dx=0.05, n=40, num_ellipsoids=1, num_steps=1, local_fit=False,
                                    superfit=False, **kwargs)
        self.assertIsNotNone(worker._bone_motion_rig())
        self.assertFalse(worker._bone_aware)          # no per-bone population caps
        self.assertIsNotNone(worker._new_bone_motion_field())


class WeightScheduleTest(unittest.TestCase):
    """``bone_motion_end_factor``: full weight for the layout, then a fade."""

    def worker(self, end, start=0.5, steps=100, weight=2.0):
        w = OptimizationWorker.__new__(OptimizationWorker)
        w._bone_motion_weight, w._num_steps = weight, steps
        w._bone_motion_end_factor, w._bone_motion_fade_start = end, start
        return w

    def test_constant_by_default(self):
        w = self.worker(1.0)
        self.assertEqual({w._bone_motion_weight_at(s) for s in range(0, 100, 7)}, {2.0})

    def test_fades_after_the_start_to_the_end_share(self):
        w = self.worker(0.25, start=0.5, steps=100)
        weights = [w._bone_motion_weight_at(s) for s in range(100)]
        self.assertTrue(all(v == 2.0 for v in weights[:51]))
        span = round(OptimizationWorker.BONE_MOTION_FADE_SPAN * 100)
        self.assertTrue(all(abs(v - 0.5) < 1e-12 for v in weights[50 + span:]))
        self.assertTrue(all(a >= b for a, b in zip(weights, weights[1:])), "monotone")
        self.assertTrue(0.5 < weights[50 + span // 2] < 2.0)

    def test_zero_end_switches_the_term_off_but_keeps_joint_splits(self):
        w = self.worker(0.0, start=0.0, steps=10)
        self.assertEqual(w._bone_motion_weight_at(9), 0.0)
        w._bone_motion_split_vox = 2.0
        w._fit_step = 9
        field = mock.Mock()
        w._bone_motion_refresh(field, None, None, None, None, None, 4)
        field.refresh.assert_not_called()       # faded out: no lookups
        w._fit_step = 0
        w._bone_motion_refresh(field, None, None, None, None, None, 4)
        field.refresh.assert_called_once()

    def test_schedule_settings_reach_the_worker(self):
        import app_settings
        from main_window import MainWindow
        defaults = app_settings.defaults()
        # The app fades the drift term out after the layout; the worker's own
        # default stays a constant weight for direct callers.
        self.assertEqual(defaults["bone_motion_end_factor"], 0.0)
        self.assertEqual(defaults["bone_motion_fade_start"], 0.75)
        self.assertEqual(self.worker(1.0)._bone_motion_end_factor, 1.0)
        forwarded = MainWindow._optimizer_settings({"bone_motion_end_factor": 0.2,
                                                    "bone_motion_fade_start": 0.6})
        self.assertEqual(forwarded, {"bone_motion_end_factor": 0.2, "bone_motion_fade_start": 0.6})


class SettingsTest(unittest.TestCase):
    def test_motion_settings_replace_the_midpoint_penalty(self):
        import app_settings
        from main_window import MainWindow
        defaults = app_settings.defaults()
        self.assertEqual(defaults["bone_motion_weight"], 1.0)
        self.assertEqual(defaults["bone_motion_tol_vox"], 1.0)
        self.assertEqual(defaults["bone_motion_split_vox"], 2.0)
        self.assertEqual(defaults["bone_motion_poses"], 24)
        self.assertTrue(defaults["bone_motion_surface"])
        self.assertEqual(defaults["bone_motion_split_overlap"], 0.5)
        self.assertFalse(any(key.startswith("bone_span") for key in defaults))
        forwarded = MainWindow._optimizer_settings({
            "bone_motion_weight": 2.0, "bone_motion_tol_vox": 0.5,
            "bone_motion_split_vox": 3.0, "bone_motion_poses": 8,
            "bone_motion_surface": False, "bone_motion_split_overlap": 0.25})
        # The pose count builds the rig data in the window, not in the worker.
        self.assertEqual(forwarded, {"bone_motion_weight": 2.0, "bone_motion_tol_vox": 0.5,
                                     "bone_motion_split_vox": 3.0, "bone_motion_surface": False,
                                     "bone_motion_split_overlap": 0.25})


if __name__ == "__main__":
    unittest.main()
