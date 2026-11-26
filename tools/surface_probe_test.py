"""Samples on the primitives' own surfaces: protrusion loss and its gradient.

Run: python tools/surface_probe_test.py
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp  # noqa: E402

import app_settings  # noqa: E402
import optimization as optimization_module  # noqa: E402
from optimization import OptimizationWorker  # noqa: E402

N = 40
DX = 0.025
ORIGIN = np.full(3, -0.5, dtype=np.float32)


def _sphere_grid(radius=0.3):
    coords = ORIGIN[0] + (np.arange(N, dtype=np.float32) + 0.5) * DX
    z, y, x = np.meshgrid(coords, coords, coords, indexing="ij")
    return (np.sqrt(x * x + y * y + z * z) - radius).astype(np.float32)


def _worker(**kwargs):
    return OptimizationWorker(
        sdf_target_np=_sphere_grid(), origin=ORIGIN, dx=DX, n=N,
        num_ellipsoids=1, num_steps=1, maintenance_every=0, superfit=False,
        local_fit=False, validation_patience=None, **kwargs)


def _penalty(worker, radii, centers=((0.0, 0.0, 0.0),), eps=None):
    device = optimization_module.device
    count = len(centers)
    c = wp.array(np.asarray(centers, np.float32), dtype=wp.vec3, device=device, requires_grad=True)
    r = wp.array(np.asarray(radii, np.float32), dtype=wp.vec3, device=device, requires_grad=True)
    q = wp.array(np.tile([0.0, 0.0, 0.0, 1.0], count).astype(np.float32), device=device,
                 requires_grad=True)
    e = wp.array((np.ones(2 * count) if eps is None else np.asarray(eps)).astype(np.float32),
                 device=device, requires_grad=True)
    b = wp.zeros(2 * count, dtype=wp.float32, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        worker._surface_protrusion_penalty(c, r, q, e, b, loss, offset=0, count=count)
    tape.backward(loss)
    return float(loss.numpy()[0]), r.grad.numpy(), c.grad.numpy()


class SurfaceProbeTest(unittest.TestCase):
    def test_inside_primitive_costs_nothing(self):
        value, grad, _ = _penalty(_worker(surface_probe_weight=1.0), [[0.2, 0.2, 0.2]])
        self.assertEqual(value, 0.0)
        self.assertFalse(np.any(grad))

    def test_needle_tip_outside_is_penalised_and_pulled_in(self):
        value, grad, cgrad = _penalty(_worker(surface_probe_weight=1.0), [[0.1, 0.1, 0.45]])
        self.assertGreater(value, 0.0)
        # shortening the long axis is what helps most; the short axes only
        # matter through the diagonal probes near the tips
        self.assertGreater(grad[0, 2], 0.0)
        self.assertGreater(grad[0, 2], 5.0 * abs(float(grad[0, 0])))
        self.assertAlmostEqual(float(grad[0, 0]), float(grad[0, 1]), places=5)
        # both tips stick out equally: no net push of the centre along the axis
        self.assertAlmostEqual(float(cgrad[0, 2]), 0.0, places=4)

    def test_one_sided_tip_pushes_the_centre_back(self):
        _value, _grad, cgrad = _penalty(_worker(surface_probe_weight=1.0), [[0.1, 0.1, 0.2]],
                                        centers=[(0.0, 0.0, 0.2)])
        self.assertGreater(float(cgrad[0, 2]), 0.0)     # moving +z makes it worse

    def test_weight_zero_and_tolerance_switch_it_off(self):
        self.assertEqual(_penalty(_worker(), [[0.1, 0.1, 0.45]])[0], 0.0)
        # the tip is 0.15 outside = 6 voxels; a 7-voxel tolerance accepts it
        loose = _worker(surface_probe_weight=1.0, surface_probe_tol_vox=7.0)
        self.assertEqual(_penalty(loose, [[0.1, 0.1, 0.45]])[0], 0.0)
        tight = _worker(surface_probe_weight=1.0, surface_probe_tol_vox=0.0)
        mid = _worker(surface_probe_weight=1.0, surface_probe_tol_vox=2.0)
        self.assertGreater(_penalty(tight, [[0.1, 0.1, 0.45]])[0],
                           _penalty(mid, [[0.1, 0.1, 0.45]])[0])

    def test_superquadric_corners_are_probed(self):
        # a near-box superquadric pokes its corners out of the sphere, an
        # ellipsoid of the same radii stays inside
        boxy = _worker(surface_probe_weight=1.0, primitive_shape="superquadric")
        self.assertGreater(_penalty(boxy, [[0.22, 0.22, 0.22]], eps=[0.2, 0.2])[0], 0.0)
        self.assertEqual(_penalty(boxy, [[0.22, 0.22, 0.22]], eps=[1.0, 1.0])[0], 0.0)

    def test_offset_selects_the_trained_range(self):
        worker = _worker(surface_probe_weight=1.0)
        device = optimization_module.device
        c = wp.array(np.zeros((2, 3), np.float32), dtype=wp.vec3, device=device)
        r = wp.array(np.array([[0.1, 0.1, 0.45], [0.2, 0.2, 0.2]], np.float32),
                     dtype=wp.vec3, device=device)
        q = wp.array(np.tile([0.0, 0.0, 0.0, 1.0], 2).astype(np.float32), device=device)
        e = wp.array(np.ones(4, np.float32), device=device)
        b = wp.zeros(4, dtype=wp.float32, device=device)
        loss = wp.zeros(1, dtype=wp.float32, device=device)
        worker._surface_protrusion_penalty(c, r, q, e, b, loss, offset=1, count=1)
        self.assertEqual(float(loss.numpy()[0]), 0.0)      # only the inside one
        worker._surface_protrusion_penalty(c, r, q, e, b, loss, offset=0, count=1)
        self.assertGreater(float(loss.numpy()[0]), 0.0)

    def test_negative_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            _worker(surface_probe_weight=-1.0)

    def test_settings_reach_the_optimizer(self):
        defaults = app_settings.defaults()
        self.assertEqual(defaults["surface_probe_weight"], 0.0)
        self.assertEqual(defaults["surface_probe_tol_vox"], 0.5)
        from main_window import MainWindow
        forwarded = MainWindow._optimizer_settings(
            {"surface_probe_weight": 2.0, "surface_probe_tol_vox": 1.0})
        self.assertEqual(forwarded, {"surface_probe_weight": 2.0, "surface_probe_tol_vox": 1.0})


if __name__ == "__main__":
    unittest.main()
