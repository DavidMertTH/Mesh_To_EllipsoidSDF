"""Needle limit: penalty in the optimizer, cap in the seam refit."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import detail_zone_stage as stage  # noqa: E402
import detail_zone_stitch as dzs  # noqa: E402
from ellipsoid import best_device  # noqa: E402
from optimization import OptimizationWorker, _elongation_penalty_kernel  # noqa: E402

DEVICE = best_device()


def _penalty(radii, max_ratio=4.0, weight=1.0, grad=False):
    r = wp.array(np.asarray(radii, np.float32), dtype=wp.vec3, device=DEVICE, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float32, device=DEVICE, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(_elongation_penalty_kernel, dim=len(radii),
                  inputs=[r, loss, len(radii), 0, float(weight), float(np.log(max_ratio))],
                  device=DEVICE)
    value = float(loss.numpy()[0])
    if not grad:
        return value
    tape.backward(loss)
    return value, r.grad.numpy()


class ElongationKernelTest(unittest.TestCase):
    def test_free_below_the_limit_and_quadratic_in_log_above(self):
        self.assertEqual(_penalty([[1.0, 1.0, 3.9]]), 0.0)
        self.assertEqual(_penalty([[0.1, 1.0, 1.0]]), 0.0)          # disks are the flatness term's job
        expected = np.log(8.0 / 4.0) ** 2
        self.assertAlmostEqual(_penalty([[1.0, 0.5, 8.0]], max_ratio=4.0), expected, places=5)
        # scale invariant, order of the axes irrelevant
        self.assertAlmostEqual(_penalty([[80.0, 5.0, 10.0]], max_ratio=4.0), expected, places=5)

    def test_gradient_shortens_the_long_axis_and_widens_the_median(self):
        _value, g = _penalty([[0.5, 1.0, 8.0]], grad=True)
        self.assertGreater(g[0, 2], 0.0)        # descending shrinks the longest axis
        self.assertLess(g[0, 1], 0.0)           # ... and grows the median one
        self.assertEqual(g[0, 0], 0.0)

    def test_worker_option_and_capsule_exemption(self):
        grid = np.full((8, 8, 8), 0.1, np.float32)
        plain = OptimizationWorker(sdf_target_np=grid, origin=np.zeros(3, np.float32), dx=0.1, n=8,
                                   num_ellipsoids=1, elongation_weight=2.0, elongation_max_ratio=5.0)
        self.assertEqual(plain._elong_weight, 2.0)
        self.assertAlmostEqual(plain._elong_log_max, np.log(5.0))
        off = OptimizationWorker(sdf_target_np=grid, origin=np.zeros(3, np.float32), dx=0.1, n=8,
                                 num_ellipsoids=1)
        self.assertEqual(off._elong_weight, 0.0)             # worker default: off (settings turn it on)
        capsule = OptimizationWorker(sdf_target_np=grid, origin=np.zeros(3, np.float32), dx=0.1, n=8,
                                     num_ellipsoids=1, primitive_shape="capsule", elongation_weight=2.0)
        loss = wp.zeros(1, dtype=wp.float32, device=DEVICE)
        radii = wp.array(np.array([[0.1, 0.1, 5.0]], np.float32), dtype=wp.vec3, device=DEVICE)
        capsule._elongation_penalty(radii, loss, offset=0, count=1)
        self.assertEqual(float(loss.numpy()[0]), 0.0)


class SeamCapTest(unittest.TestCase):
    def test_cap_shortens_only_the_longest_axis(self):
        import torch
        log_r = torch.log(torch.tensor([[0.2, 1.0, 3.0], [1.0, 1.0, 2.0]]))
        caps = dzs._elongation_caps(torch, log_r, 4.0, "cpu")
        log_r[0, 2] = float(np.log(9.0))                      # the refit stretches the first one
        dzs._cap_elongation(torch, log_r, caps)
        r = torch.exp(log_r).numpy()
        np.testing.assert_allclose(r[0], [0.2, 1.0, 4.0], rtol=1e-5)
        np.testing.assert_allclose(r[1], [1.0, 1.0, 2.0], rtol=1e-6)

    def test_already_longer_primitives_keep_their_ratio(self):
        import torch
        log_r = torch.log(torch.tensor([[1.0, 1.0, 10.0]]))
        caps = dzs._elongation_caps(torch, log_r, 4.0, "cpu")
        log_r[0, 2] = float(np.log(15.0))                     # the refit tries to stretch it further
        dzs._cap_elongation(torch, log_r, caps)
        self.assertAlmostEqual(float(torch.exp(log_r[0, 2])), 10.0, places=4)

    def test_cap_follows_the_optimizer_settings(self):
        self.assertEqual(stage.elongation_cap({"elongation_weight": 0.0, "elongation_max_ratio": 6.0}), 0.0)
        self.assertEqual(stage.elongation_cap({"elongation_weight": 1.0, "elongation_max_ratio": 6.0}), 6.0)
        self.assertIsNone(dzs._elongation_caps(__import__("torch"), __import__("torch").zeros(1, 3), 0.0, "cpu"))


if __name__ == "__main__":
    unittest.main()
