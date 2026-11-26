"""Pose-fit consistency: frozen primitives, seam-owned zone primitives."""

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
from PySide6 import QtCore  # noqa: E402

import detail_zone_stitch as dzs  # noqa: E402
from optimization import OptimizationWorker  # noqa: E402
from pose_correctives import PoseCorrectiveWorker  # noqa: E402
import tools.detail_zones_test as zone_tests  # noqa: E402

_app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])


def _sphere_grid(n=24, radius=0.3):
    dx = 1.0 / n
    origin = np.full(3, -0.5, np.float32)
    ax = origin[0] + (np.arange(n) + 0.5) * dx
    z, y, x = np.meshgrid(ax, ax, ax, indexing="ij")
    grid = (np.sqrt(x * x + y * y + z * z) - radius).astype(np.float32)
    return grid, origin, dx


class FrozenPrimitivesTest(unittest.TestCase):
    def test_frozen_rows_keep_their_parameters_exactly(self):
        grid, origin, dx = _sphere_grid()
        centers = np.array([[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]], np.float32)
        radii = np.array([[0.15, 0.2, 0.2], [0.15, 0.2, 0.2]], np.float32)
        rotations = np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32)
        worker = OptimizationWorker(
            sdf_target_np=grid, origin=origin, dx=dx, n=grid.shape[0],
            num_ellipsoids=2, max_ellipsoids=2, num_steps=40, report_every=1,
            superfit=False, local_fit=False, maintenance_every=0, sample_budget=512,
            initial_centers=centers, initial_radii=radii, initial_rotations=rotations,
            lr_init=0.02, lr_final=0.02, use_best_validation_result=False,
            frozen_primitives=np.array([True, False]))
        frames = []
        worker.step_visual.connect(
            lambda step, loss, c, r, q, extra: frames.append(
                (np.array(c, np.float32), np.array(r, np.float32), np.array(q, np.float32))),
            QtCore.Qt.DirectConnection)
        worker.run()
        c, r, q = frames[-1]
        np.testing.assert_allclose(c[0], centers[0], atol=1e-6)
        np.testing.assert_allclose(r[0], radii[0], atol=1e-6)
        np.testing.assert_allclose(np.abs(q[0]), np.abs(rotations[0]), atol=1e-6)
        self.assertGreater(float(np.abs(r[1] - radii[1]).max()), 1e-3, "the free row must move")

    def test_mask_must_match_the_population(self):
        grid, origin, dx = _sphere_grid(8)
        with self.assertRaises(ValueError):
            OptimizationWorker(sdf_target_np=grid, origin=origin, dx=dx, n=8, num_ellipsoids=2,
                               frozen_primitives=np.array([True, False, True]))


class SeamOwnedTest(unittest.TestCase):
    def test_same_primitives_as_the_seam_refit_trains(self):
        v, f, sdf, zones = zone_tests.SeamTest._two_rods(None)
        c = np.array([[0.35, 0, 0], [-0.35, 0, 0], [0.85, 0, 0], [-0.85, 0, 0], [0, 2.0, 0]], np.float32)
        r = np.array([[0.15, 0.1, 0.1]] * 2 + [[0.2, 0.1, 0.1]] * 2 + [[0.1, 0.1, 0.1]], np.float32)
        q = np.tile([0.0, 0.0, 0.0, 1.0], (5, 1)).astype(np.float32)
        dx = 0.05
        problems = dzs.prepare((c, r, q, None), zones, v, f, dx, sdf, mirror=False,
                               n_surface=1000, n_volume=500)
        in_zone = np.zeros(len(v), bool)
        for zone in zones:
            in_zone[np.asarray(zone.vertex_indices, np.int64)] = True
        record = SimpleNamespace(zones=zones)
        for problem in problems:
            owned = PoseCorrectiveWorker._seam_owned(
                SimpleNamespace(), record, problem.zone, None, v, in_zone, c, r, dx)
            np.testing.assert_array_equal(np.sort(owned), np.sort(problem.train))
            self.assertGreater(len(owned), 0)


if __name__ == "__main__":
    unittest.main()
