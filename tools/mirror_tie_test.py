"""Mirror tie of left/right twins (mirror_tie.py, direct_morph_fit mirror_weight).

    .venv/Scripts/python.exe tools/mirror_tie_test.py

On a symmetric SMPL-X rig (skipped without the model files):

* a mirrored pose skins the bind mesh into the mirror image of the posed mesh;
* ``find_pairs`` finds every twin of a symmetric layout (and the on-plane
  primitives), ``symmetrize`` restores a perturbed layout exactly and keeps
  fixed primitives;
* ``mirror_penalty`` is zero for tied functions and drops with the tie in a
  short direct fit;
* a direct fit with a motion split and the tie keeps the bind layout exactly
  symmetric (the twins drifted apart without it).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mirror_tie  # noqa: E402
import smplx_body  # noqa: E402
from bone_ellipsoid_mapper import BoneLocalEllipsoids  # noqa: E402
from rig_world_transform import RigWorldTransform  # noqa: E402
from skinning import deform_mesh  # noqa: E402

MIDLINE = ("Hips", "Spine2", "Head")
SIDED = ("LeftUpLeg", "LeftLeg", "LeftArm", "LeftForeArm", "LeftHand", "LeftShoulder")


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _random_rotation(rng):
    q = rng.normal(size=4)
    return mirror_tie._quat_matrix(q / np.linalg.norm(q))


def symmetric_layout(rig, seed=0, per_bone=2):
    """A layout of exact twins (x = 0 is the plane): on-plane primitives on the midline
    bones, twins on the left bones and their right mirror bones."""
    rng = np.random.default_rng(seed)
    sk = rig.skeleton
    joints = sk.compute_world_transforms(None)[:, :3, 3]
    bones, centers, rots, radii, exps = [], [], [], [], []
    for name in MIDLINE:
        for _ in range(per_bone):
            b = sk.bone_index(name)
            c = joints[b] + [0.0, rng.uniform(0, .05), rng.uniform(-.02, .02)]
            bones.append(b), centers.append(c), rots.append(_rot_x(rng.uniform(-1, 1)))
            radii.append(rng.uniform(.02, .06, 3)), exps.append(rng.uniform(.4, 1.4, 2))
    D = np.diag([-1.0, 1.0, 1.0])
    for name in SIDED:
        for _ in range(per_bone):
            b, m = sk.bone_index(name), sk.bone_index(name.replace("Left", "Right"))
            c = joints[b] + rng.uniform(-.03, .03, 3) + [.03, 0, 0]
            R, r, e = _random_rotation(rng), rng.uniform(.02, .06, 3), rng.uniform(.4, 1.4, 2)
            bones += [b, m]
            centers += [c, c * [-1, 1, 1]]
            rots += [R, (np.diag([-1.0, 1, 1]) @ R) @ D]
            radii += [r, r]
            exps += [e, e]
    n = len(bones)
    placeholder = BoneLocalEllipsoids(local_centers=np.zeros((n, 3), np.float32),
                                      local_radii=np.ones((n, 3), np.float32),
                                      local_rotations=np.tile([0, 0, 0, 1], (n, 1)).astype(np.float32),
                                      bone_assignments=np.array(bones, np.int32))
    linear, offset, prefix = RigWorldTransform(sk, placeholder).pose_map(None)
    local_c = np.linalg.solve(linear, (np.array(centers) - offset)[..., None])[..., 0]
    q = mirror_tie._q_mul(np.asarray(prefix) * [-1, -1, -1, 1], mirror_tie._matrix_quat(np.array(rots)))
    return BoneLocalEllipsoids(local_centers=local_c.astype(np.float32),
                               local_radii=np.array(radii, np.float32),
                               local_rotations=q.astype(np.float32),
                               bone_assignments=np.array(bones, np.int32), primitive_type="superquadric",
                               shape_exponents=np.array(exps, np.float32))


@unittest.skipUnless(smplx_body.model_available(gender="female"), "SMPL-X model files missing")
class MirrorTieTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = smplx_body.build_rig("female")
        cls.plane = mirror_tie.mirror_plane(cls.rig)
        cls.layout = symmetric_layout(cls.rig)

    def test_plane(self):
        self.assertEqual(self.plane, (0, 0.0))

    def test_defaults(self):
        import app_settings
        import direct_morph_fit as dmf
        self.assertEqual(app_settings.defaults()["direct_fit_mirror"], 1.0, "the app ties twins")
        self.assertEqual(dmf.DirectFitSettings().mirror_weight, 0.0, "scripts keep their old behaviour")
        with self.assertRaises(ValueError):
            dmf.DirectFitSettings(mirror_weight=-1.0)

    def test_mirrored_pose_skins_mirror_mesh(self):
        from direct_morph_fit import training_pose_set
        rig, sk = self.rig, self.rig.skeleton
        poses, index = mirror_tie.mirrored_pose_set(sk, training_pose_set(sk, 7, seed=3), self.plane)
        self.assertEqual(len(poses), 7)
        self.assertEqual(list(index), [0, 4, 5, 6, 1, 2, 3])
        v = np.asarray(rig.vertices, np.float64)
        image = v * [-1, 1, 1]
        vm = np.concatenate([np.linalg.norm(image[i:i + 500, None] - v[None], axis=-1).argmin(1)
                             for i in range(0, len(v), 500)])
        for s in (1, 2):
            a = np.asarray(deform_mesh(rig.vertices, rig.skin_joints, rig.skin_weights,
                                       sk.compute_skin_matrices(poses[s])), np.float64)
            b = np.asarray(deform_mesh(rig.vertices, rig.skin_joints, rig.skin_weights,
                                       sk.compute_skin_matrices(poses[index[s]])), np.float64)
            self.assertLess(np.abs((a * [-1, 1, 1])[vm] - b).max(), 1e-4)

    def test_pairs_and_symmetrize(self):
        rig, layout = self.rig, self.layout
        pairs = mirror_tie.find_pairs(rig, layout, None, plane=self.plane)
        on_plane = len(MIDLINE) * 2
        self.assertEqual(len(pairs), on_plane + len(SIDED) * 2)
        self.assertTrue(np.all(pairs.partners() >= 0))
        self.assertEqual(int((pairs.source == pairs.target).sum()), on_plane)
        self.assertLess(mirror_tie.asymmetry(rig, layout, None, pairs).max(), 1e-4)
        # Perturb, then symmetrize: exact again, and close to the original.
        rng = np.random.default_rng(1)
        noisy = BoneLocalEllipsoids(
            local_centers=layout.local_centers + rng.normal(0, .003, layout.local_centers.shape).astype(np.float32),
            local_radii=layout.local_radii * np.exp(rng.normal(0, .05, layout.local_radii.shape)).astype(np.float32),
            local_rotations=layout.local_rotations + rng.normal(0, .02, (layout.num_ellipsoids, 4)).astype(np.float32),
            bone_assignments=layout.bone_assignments, primitive_type="superquadric",
            shape_exponents=layout.shape_exponents * np.exp(rng.normal(0, .05, (layout.num_ellipsoids, 2))).astype(np.float32))
        noisy.local_rotations /= np.linalg.norm(noisy.local_rotations, axis=1, keepdims=True)
        self.assertGreater(mirror_tie.asymmetry(rig, noisy, None, pairs).max(), .05)
        fixed = [int(pairs.source[-1])]
        sym = mirror_tie.symmetrize(rig, noisy, None, pairs, fixed=fixed)
        self.assertLess(mirror_tie.asymmetry(rig, sym, None, pairs).max(), 1e-4)
        again = mirror_tie.find_pairs(rig, sym, None, plane=self.plane)
        self.assertEqual(len(again), len(pairs))
        c, r, R, _ = mirror_tie._world(rig, sym, None)
        on = pairs.source[pairs.source == pairs.target]
        self.assertLess(np.abs(c[on, 0]).max(), 1e-5, "on-plane primitives sit on the plane")
        np.testing.assert_allclose(sym.local_centers[fixed], noisy.local_centers[fixed], atol=1e-6)
        np.testing.assert_allclose(sym.shape_exponents[fixed], noisy.shape_exponents[fixed], atol=1e-6)
        t = int(pairs.target[-1])
        np.testing.assert_allclose(c[t], c[fixed[0]] * [-1, 1, 1], atol=1e-5)

    def _fit_penalty(self, weight, steps=150):
        import torch
        import direct_morph_fit as dmf
        if not torch.cuda.is_available():
            self.skipTest("CUDA needed")
        rig, layout = self.rig, self.layout
        sk = rig.skeleton
        poses, index = mirror_tie.mirrored_pose_set(sk, dmf.training_pose_set(sk, 21, seed=5), self.plane)
        scale = dmf.default_scale(rig.vertices)
        data = dmf.build_pose_data(torch, rig, layout, None, poses, device="cuda", surface=1500, near=1500,
                                   wide=1500, scale=scale, seed=1, log=None)
        data.mirror = torch.as_tensor(index, device="cuda")
        fit = dmf.DirectFunctionFit(torch, rig, layout, None, hidden=16, device="cuda")
        pairs = mirror_tie.find_pairs(rig, layout, None, plane=self.plane)
        idx = torch.arange(len(data), device="cuda")
        fit.set_mirror(pairs, 1.0)                      # to measure; the fit runs with *weight*
        with torch.no_grad():
            start = float(fit.mirror_penalty(data, idx, scale))
        fit.set_mirror(pairs, weight)
        fit.train(data, scale=scale, steps=steps, batch=6, log=None, eval_every=steps)
        fit.set_mirror(pairs, 1.0)
        with torch.no_grad():
            return start, float(fit.mirror_penalty(data, idx, scale))

    def test_penalty_ties_functions(self):
        start, free = self._fit_penalty(0.0)
        _, tied = self._fit_penalty(1.0)
        self.assertLess(start, 1e-6, "zero deltas on a symmetric layout: nothing to tie")
        self.assertGreater(free, 1e-3)
        self.assertLess(tied, .1 * free)

    def test_worker_split_keeps_bind_symmetric(self):
        import torch
        import direct_morph_fit as dmf
        if not torch.cuda.is_available():
            self.skipTest("CUDA needed")
        rig, layout = self.rig, self.layout
        pairs = mirror_tie.find_pairs(rig, layout, None, plane=self.plane)
        results = {}
        for weight in (0.0, 1.0):
            settings = dmf.DirectFitSettings(poses=20, steps=60, hidden=16, split=8, auto_stop=False,
                                             samples_per_kind=1500, mirror_weight=weight, eval_every=30)
            worker = dmf.DirectFunctionWorker(rigged_mesh=rig, base=layout, base_pose=None, settings=settings)
            worker._run()
            split = worker.base
            self.assertGreater(split.num_ellipsoids, layout.num_ellipsoids)
            found = mirror_tie.find_pairs(rig, split, None, plane=self.plane, tolerance=10.0)
            results[weight] = (worker, mirror_tie.asymmetry(rig, split, None, found).max(), len(found))
        tied_worker, tied, tied_pairs = results[1.0]
        self.assertIsNotNone(tied_worker.mirror_pairs)
        self.assertEqual(len(tied_worker.mirror_pairs), tied_pairs)
        self.assertEqual(2 * tied_pairs - int((tied_worker.mirror_pairs.source == tied_worker.mirror_pairs.target).sum()),
                         tied_worker.base.num_ellipsoids, "every primitive has a twin (or is on the plane)")
        self.assertLess(tied, 1e-3)
        self.assertGreater(results[0.0][1], 10 * max(tied, 1e-6), "without the tie the halves drift")
        self.assertIsNone(results[0.0][0].mirror_pairs)
        self.assertEqual(len(pairs), len(MIDLINE) * 2 + len(SIDED) * 2)


if __name__ == "__main__":
    unittest.main()
