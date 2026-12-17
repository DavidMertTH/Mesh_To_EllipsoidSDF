"""The 'oversized runaway' delete must judge the true size of a primitive.

It used to compare the bounding-box corner (``|r|``, up to √3 times the radius
of a round shape) with 60 % of the grid extent.  With 16 superquadrics the body
ellipsoid of the teapot (largest radius 39 % of the extent, corner 61 %) was
deleted as a runaway in most runs; nothing filled the hole again and the
interior cavity raised Hausdorff-95 from ~2 % to ~15 % of the diagonal.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization import OptimizationWorker  # noqa: E402

N, DX, ORIGIN = 48, 0.05, -1.2          # extent 2.4 → runaway limit 1.44
BODY_R = 1.1


def _sphere_sdf() -> np.ndarray:
    axis = ORIGIN + (np.arange(N, dtype=np.float32) + 0.5) * DX
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    return (np.sqrt(x * x + y * y + z * z) - BODY_R).astype(np.float32)


def _worker() -> OptimizationWorker:
    return OptimizationWorker(
        sdf_target_np=_sphere_sdf(),
        origin=np.full(3, ORIGIN, dtype=np.float32),
        dx=DX,
        n=N,
        num_ellipsoids=3,
        max_ellipsoids=3,
        primitive_shape="superquadric",
        num_steps=2,
        maintenance_every=0,
        local_fit=False,
        symmetry_enabled=False,
    )


class OutsideReachTest(unittest.TestCase):
    def test_reach_is_the_farthest_surface_point(self) -> None:
        worker = _worker()
        r = np.array([0.86, 0.87, 0.57])
        self.assertAlmostEqual(worker._primitive_reach(r, np.ones(2), np.zeros(2)), 0.87, places=5)
        box = worker._primitive_reach(np.ones(3), np.array([0.1, 0.1]), None)
        self.assertGreater(box, 1.6)                       # corner of a near-cube
        self.assertLessEqual(box, np.sqrt(3.0) + 1e-6)
        bent = worker._primitive_reach(np.array([0.2, 0.2, 1.0]), np.ones(2), np.array([0.5, 0.0]))
        self.assertAlmostEqual(bent, np.hypot(1.0, 0.25), places=4)

    def test_large_round_body_is_kept_and_a_runaway_needle_deleted(self) -> None:
        worker = _worker()
        centers = np.zeros((3, 3), np.float32)
        radii = np.array([
            [1.0, 1.0, 0.7],      # body: corner 1.58 > 1.44, true reach 1.0
            [1.6, 0.3, 0.3],      # runaway: reach 1.6
            [0.3, 0.3, 0.3],
        ], np.float32)
        rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (3, 1))
        eps = np.ones((3, 2), np.float32)
        bend = np.zeros((3, 2), np.float32)
        self.assertGreater(worker._primitive_bound_radius(radii[0], bend[0]), 0.6 * N * DX)
        out = worker._detect_outside_ellipsoids(centers, radii, rotations, eps, bend)
        self.assertEqual(out.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
