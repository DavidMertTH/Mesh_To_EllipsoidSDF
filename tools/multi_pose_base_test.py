"""Multi-pose base fit prototype (multi_pose_base.py).

    .venv/Scripts/python.exe tools/multi_pose_base_test.py

On the T-Pose rig with the paper's base (pose_eval/out/final; skipped without it, needs CUDA):

* the learnable attachment blend reproduces the runtime pose map at the start;
* baking zero deltas returns the base, learned attachments stay valid top-4 blends;
* a short multi-pose refit lowers the validation error, with and without free attachments;
* maintenance rounds keep the primitive count;
* bind share 1 trains on bind-pose copies only;
* the app presets, twin-aware removal and mirrored attachments (no CUDA needed);
* on a symmetric SMPL-X rig (skipped without the model files) the mirror mode
  keeps every twin an exact mirror image.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "pose_eval" / "out" / "final" / "base_primitive_set.json"
MESH = ROOT / "meshes" / "T-Pose.fbx"


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


@unittest.skipUnless(BASE.exists() and MESH.exists() and _torch() is not None, "needs the T-Pose base and CUDA")
class MultiPoseBaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import multi_pose_base as mpb
        from primitive_set_io import load_primitive_set
        from rig_loader import load_rigged_mesh
        from skeleton import Pose
        cls.torch, cls.mpb = _torch(), mpb
        cls.rig = load_rigged_mesh(MESH)
        cls.base = load_primitive_set(cls.rig, BASE).base
        cls.pose = Pose.t_pose()
        cls.settings = mpb.MultiPoseSettings(poses=12, validation_poses=4, samples_per_kind=1500, steps=150,
                                             stop_window=0, eval_every=25)
        cls.data = mpb.build_data(cls.torch, cls.rig, cls.base, cls.pose, cls.settings, log=None)

    def test_learned_blend_starts_at_the_runtime_pose_map(self):
        torch, mpb = self.torch, self.mpb
        train = self.data[0]
        plain = mpb.MultiPoseBaseFit(torch, self.rig, self.base, self.pose)
        learn = mpb.MultiPoseBaseFit(torch, self.rig, self.base, self.pose, learn_attachments=True)
        learn.attach_data(train)
        idx = torch.arange(len(train), device="cuda")
        with torch.no_grad():
            a, b = plain.posed(train, idx), learn.posed(train, idx)
        # Candidate bones start at weight ATTACH_FLOOR: well below a tenth of a millimetre.
        self.assertLess(float((a[0] - b[0]).norm(dim=-1).max()), 2e-4)
        self.assertLess(float((a[1] - b[1]).abs().max()), 5e-4)

    def test_bake_keeps_base_and_valid_attachments(self):
        torch, mpb = self.torch, self.mpb
        fit = mpb.MultiPoseBaseFit(torch, self.rig, self.base, self.pose, learn_attachments=True)
        baked = fit.baked()
        np.testing.assert_allclose(baked.local_centers, self.base.local_centers, atol=1e-6)
        np.testing.assert_allclose(baked.local_radii, self.base.local_radii, rtol=1e-5)
        np.testing.assert_allclose(np.abs(np.sum(baked.local_rotations * self.base.local_rotations, 1)), 1, atol=1e-5)
        self.assertEqual(baked.attachment_joints.shape, (self.base.num_ellipsoids, mpb.ATTACH_SLOTS))
        np.testing.assert_allclose(baked.attachment_weights.sum(1), 1, atol=1e-5)
        self.assertTrue(np.all(np.diff(baked.attachment_weights, axis=1) <= 1e-7))   # sorted, strongest first
        # The tiny candidate weights are dropped: the blend is the original one.
        strongest = np.take_along_axis(self.base.attachment_joints,
                                       np.argmax(self.base.attachment_weights, 1)[:, None], 1)[:, 0]
        np.testing.assert_array_equal(baked.attachment_joints[:, 0], strongest)

    def test_refit_lowers_the_validation_error(self):
        torch, mpb = self.torch, self.mpb
        for learn in (False, True):
            settings = mpb.MultiPoseSettings(**{**self.settings.__dict__, "learn_attachments": learn})
            base, info = mpb.fit_multi_pose_base(torch, self.rig, self.base, self.pose, settings, data=self.data,
                                                 log=None)
            r = info["rounds"][-1]
            self.assertLess(r["end"], 0.95 * r["start"], f"learn_attachments={learn}")
            self.assertEqual(base.num_ellipsoids, self.base.num_ellipsoids)

    def test_maintenance_keeps_the_count(self):
        torch, mpb = self.torch, self.mpb
        settings = mpb.MultiPoseSettings(**{**self.settings.__dict__, "maintain": 4, "maintain_every": 60,
                                            "maintain_rounds": 2})
        base, info = mpb.fit_multi_pose_base(torch, self.rig, self.base, self.pose, settings, data=self.data,
                                             log=None)
        self.assertEqual(len(info["rounds"]), 3)
        self.assertEqual(base.num_ellipsoids, self.base.num_ellipsoids)

    def test_bind_only_control(self):
        mpb = self.mpb
        settings = mpb.MultiPoseSettings(bind_share=1.0)
        from skeleton import Pose
        poses, binds = mpb._pose_list(self.rig.skeleton, settings, self.pose, 1)
        self.assertEqual(binds, mpb.BIND_ONLY_SETS)
        self.assertTrue(all(p is self.pose for p in poses))
        self.assertIsInstance(poses[0], Pose)


class MirrorHelpersTest(unittest.TestCase):
    def test_presets(self):
        import multi_pose_base as mpb
        self.assertIsNone(mpb.preset("bind"))
        settings = mpb.preset("multi_pose", seed=40)
        self.assertEqual((settings.maintain, settings.maintain_rounds, settings.final_bind_refit), (10, 3, 1500))
        self.assertTrue(settings.learn_attachments)
        self.assertEqual(settings.seed, 40)
        shape = mpb.preset("multi_pose_shape")
        self.assertEqual((shape.bind_share, shape.poses, shape.final_bind_refit), (.75, 100, 0))
        self.assertEqual(settings.planned_steps(), 3 * 1000 + 3000 + 1500)
        with self.assertRaises(ValueError):
            mpb.preset("nonsense")
        from direct_morph_fit import DirectFitSettings
        with self.assertRaises(ValueError):
            DirectFitSettings(base_method="nonsense")

    def test_removal_keeps_twins_together(self):
        import multi_pose_base as mpb
        wins = np.array([5.0, 0.0, 9.0, 1.0, 50.0, 2.0])
        partners = np.array([-1, 3, 2, 1, -1, -1])           # 1 and 3 are twins, 2 is on the plane
        np.testing.assert_array_equal(mpb.choose_removal(wins, partners, 2), [1, 3])
        np.testing.assert_array_equal(mpb.choose_removal(wins, None, 2), [1, 3])
        # Room for one more: the twins do not fit any more, the next single primitive does.
        np.testing.assert_array_equal(mpb.choose_removal(wins, partners, 3), [1, 3, 5])

    def test_attachments_become_mirror_images(self):
        import multi_pose_base as mpb
        from bone_ellipsoid_mapper import BoneLocalEllipsoids
        from mirror_tie import MirrorPairs
        bone_map = np.array([0, 2, 1, 4, 3])                # 0 on the plane, 1<->2, 3<->4
        base = BoneLocalEllipsoids(
            local_centers=np.zeros((3, 3), np.float32), local_radii=np.ones((3, 3), np.float32),
            local_rotations=np.tile([0, 0, 0, 1], (3, 1)).astype(np.float32),
            bone_assignments=np.array([1, 2, 0], np.int32),
            attachment_joints=np.array([[1, 3, 0, 1], [2, 0, 2, 2], [0, 1, 0, 0]], np.int32),
            attachment_weights=np.array([[.6, .4, 0, 0], [.8, .2, 0, 0], [.9, .1, 0, 0]], np.float32),
            primitive_type="superquadric", shape_exponents=np.ones((3, 2), np.float32))
        pairs = MirrorPairs(0, 0.0, np.array([0, 2]), np.array([1, 2]), np.zeros((2, 3), np.int64),
                            np.ones((2, 3)), 3)
        out = mpb.symmetrize_attachments(base, pairs, bone_map)

        def blend(i):
            return {int(j): float(w) for j, w in zip(out.attachment_joints[i], out.attachment_weights[i]) if w > 0}

        left, right, middle = blend(0), blend(1), blend(2)
        self.assertEqual({int(bone_map[j]): w for j, w in left.items()}, right)
        self.assertAlmostEqual(right[2], .7)                  # (0.8 + 0.6) / 2
        self.assertAlmostEqual(right[4], .2)                  # mirror of bone 3
        self.assertAlmostEqual(right[0], .1)
        self.assertEqual(sorted(middle), [0, 1, 2])
        for j, w in {0: .9, 1: .05, 2: .05}.items():
            self.assertAlmostEqual(middle[j], w, places=6)
        np.testing.assert_allclose(out.attachment_weights.sum(1), 1, atol=1e-6)


def _smplx_rig():
    try:
        import smplx_body
        return smplx_body.build_rig("female", [0.0])
    except Exception:  # noqa: BLE001 - model files missing
        return None


@unittest.skipUnless(_torch() is not None, "needs CUDA")
class MirrorModeTest(unittest.TestCase):
    def test_twins_stay_exact_mirror_images(self):
        rig = _smplx_rig()
        if rig is None:
            self.skipTest("no SMPL-X model files")
        import multi_pose_base as mpb
        import mirror_tie
        from primitive_set_io import load_primitive_set
        from skeleton import Pose
        path = ROOT / "primitive_sets" / "smplx_female_mean_joint_functions.json"
        if not path.exists():
            self.skipTest("no saved SMPL-X set")
        base = load_primitive_set(rig, path).base
        plane = mirror_tie.mirror_plane(rig)
        self.assertIsNotNone(plane)
        settings = mpb.MultiPoseSettings(poses=12, validation_poses=4, samples_per_kind=800, steps=40,
                                         stop_window=0, learn_attachments=True, maintain=4, maintain_rounds=1,
                                         maintain_every=30, final_bind_refit=30)
        out, info = mpb.fit_multi_pose_base(_torch(), rig, base, Pose.t_pose(), settings, plane=plane, log=None)
        self.assertTrue(info["mirror"])
        self.assertEqual(out.num_ellipsoids, base.num_ellipsoids)
        pairs = mirror_tie.find_pairs(rig, out, None, plane=plane)
        self.assertGreater(len(pairs), .8 * len(mirror_tie.find_pairs(rig, base, None, plane=plane)))
        self.assertLess(float(mirror_tie.asymmetry(rig, out, None, pairs).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
