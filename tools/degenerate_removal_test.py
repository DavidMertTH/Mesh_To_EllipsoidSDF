"""Degenerate-shape deletion must not remove primitives that carry a feature.

With few primitives a whole limb is one needle (and a thin wall one disk), so
an extreme axis ratio alone is no reason to delete.
``_resolve_degenerate_primitives`` keeps such a primitive, shrinks one that
reaches far out of the mesh onto the feature it covers, and still deletes
collapsed slivers, fully covered duplicates and shapes not worth their
protrusion.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization import OptimizationWorker  # noqa: E402

N, DX, ORIGIN = 48, 0.05, -1.2
ROD_HALF, ROD_RADIUS = 0.8, 0.1


def _rod_sdf() -> np.ndarray:
    """Capsule along x (a 'limb'), sampled at voxel centres, indexed [z, y, x]."""
    axis = ORIGIN + (np.arange(N, dtype=np.float32) + 0.5) * DX
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    along = np.clip(x, -ROD_HALF, ROD_HALF)
    return (np.sqrt((x - along) ** 2 + y ** 2 + z ** 2) - ROD_RADIUS).astype(np.float32)


def _worker() -> OptimizationWorker:
    return OptimizationWorker(
        sdf_target_np=_rod_sdf(),
        origin=np.full(3, ORIGIN, dtype=np.float32),
        dx=DX,
        n=N,
        num_ellipsoids=2,
        max_ellipsoids=2,
        primitive_shape="ellipsoid",
        num_steps=2,
        maintenance_every=0,
        local_fit=False,
        symmetry_enabled=False,
    )


def _quats(count: int) -> np.ndarray:
    return np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (count, 1))


def _resolve(worker, centers, radii, candidates):
    return worker._resolve_degenerate_primitives(centers, radii, _quats(len(centers)), candidates)


class DegenerateRemovalTest(unittest.TestCase):
    def test_needle_that_carries_a_limb_is_kept(self) -> None:
        worker = _worker()
        centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.9, 0.0]], np.float32)
        radii = np.array([[0.85, 0.09, 0.09], [0.05, 0.05, 0.05]], np.float32)
        _flat, spiky = worker._degenerate_axis_flags(radii)
        self.assertTrue(spiky[0])                 # the old rule deleted it
        removed, out, n_shrunk = _resolve(worker, centers, radii, [0])
        self.assertEqual(removed.tolist(), [])
        self.assertEqual(n_shrunk, 0)
        np.testing.assert_allclose(out, radii)

    def test_needle_tip_slightly_outside_is_kept(self) -> None:
        worker = _worker()
        centers = np.array([[0.05, 0.0, 0.0], [0.0, 0.9, 0.0]], np.float32)
        radii = np.array([[0.88, 0.09, 0.09], [0.05, 0.05, 0.05]], np.float32)
        removed, _out, n_shrunk = _resolve(worker, centers, radii, [0])
        self.assertEqual((removed.tolist(), n_shrunk), ([], 0))

    def test_collapsed_sliver_is_removed(self) -> None:
        worker = _worker()
        centers = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]], np.float32)
        radii = np.array([[0.85, 0.09, 0.09], [0.3, 0.002, 0.002]], np.float32)
        removed, _out, _n = _resolve(worker, centers, radii, [1])
        self.assertEqual(removed.tolist(), [1])

    def test_sheet_across_a_limb_is_shrunk_onto_it(self) -> None:
        # The only cover of the rod, but twice as wide as the rod on each side.
        worker = _worker()
        centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.9, 0.0]], np.float32)
        radii = np.array([[0.85, 0.45, 0.02], [0.05, 0.05, 0.05]], np.float32)
        removed, out, n_shrunk = _resolve(worker, centers, radii, [0])
        self.assertEqual(removed.tolist(), [])
        self.assertEqual(n_shrunk, 1)
        self.assertLessEqual(float(out[0, 1]), 0.16)      # width back onto the rod
        self.assertGreaterEqual(float(out[0, 0]), 0.55)   # still spans the rod

    def test_disk_reaching_far_out_of_the_mesh_no_longer_does(self) -> None:
        # The disk is the only cover of a short slice of the rod, but most of
        # it sticks far out of the mesh: it is deleted or shrunk onto the rod.
        worker = _worker()
        centers = np.array([[-0.25, 0.0, 0.0], [0.55, 0.0, 0.0]], np.float32)
        radii = np.array([[0.55, 0.09, 0.09], [0.04, 0.6, 0.6]], np.float32)
        flat, _spiky = worker._degenerate_axis_flags(radii)
        self.assertTrue(flat[1])
        removed, out, _n = _resolve(worker, centers, radii, [1])
        self.assertTrue(removed.tolist() == [1] or float(out[1].max()) <= 0.2)

    def test_covered_duplicate_needle_is_removed_but_not_both(self) -> None:
        worker = _worker()
        centers = np.zeros((2, 3), np.float32)
        radii = np.array([[0.85, 0.09, 0.09], [0.80, 0.085, 0.085]], np.float32)
        removed, _out, _n = _resolve(worker, centers, radii, [0, 1])
        self.assertEqual(removed.tolist(), [1])


def _population(shape: str, seed: int, count: int = 40):
    """A random, overlapping population around the rod (worker of *shape*)."""
    worker = OptimizationWorker(
        sdf_target_np=_rod_sdf(), origin=np.full(3, ORIGIN, dtype=np.float32), dx=DX, n=N,
        num_ellipsoids=count, max_ellipsoids=count, primitive_shape=shape, num_steps=2,
        maintenance_every=0, local_fit=False, symmetry_enabled=False)
    rng = np.random.default_rng(seed)
    centers = (rng.uniform(-1.0, 1.0, (count, 3)) * [0.9, 0.25, 0.25]).astype(np.float32)
    radii = rng.uniform(0.02, 0.3, (count, 3)).astype(np.float32)
    q = rng.normal(size=(count, 4))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    eps = rng.uniform(0.3, 1.9, (count, 2)).astype(np.float32)
    bend = np.zeros((count, 2), np.float32)
    return worker, centers, radii, q, eps, bend


class NearFirstEvaluationTest(unittest.TestCase):
    """Skipping primitives whose box cannot contain the points changes no value and no decision."""

    def test_union_values_are_identical(self) -> None:
        for shape in ("ellipsoid", "superquadric"):
            worker, c, r, q, e, b = _population(shape, 3)
            rng = np.random.default_rng(7)
            spread = rng.uniform(-1.1, 1.1, (400, 3)).astype(np.float32)
            local = (c[0] + rng.normal(0, 0.05, (300, 3))).astype(np.float32)   # culling bites here
            for pts in (spread, local):
                np.testing.assert_array_equal(worker._union_sdf_np_near_first(c, r, q, pts, e, b),
                                              worker._union_sdf_np(c, r, q, pts, e, b))
            touching = worker._primitives_touching(c, r, q, b, local)
            self.assertLess(len(touching), len(c), "the test exercises the far path")

    def test_degenerate_decisions_are_identical(self) -> None:
        kinds = set()
        for shape, seed, tight in (("ellipsoid", 11, False), ("superquadric", 12, False),
                                   ("superquadric", 13, True), ("ellipsoid", 14, True)):
            worker, c, r, q, e, b = _population(shape, seed)
            if tight:                         # along the rod: some are kept, some shrunk
                c[:, 1:] *= 0.1
                r = np.random.default_rng(seed).uniform(0.06, 0.16, r.shape).astype(np.float32)
            candidates = np.arange(0, 40, 3)
            new = worker._resolve_degenerate_primitives(c, r, q, candidates, e, b)
            everything = lambda self, centers, *args: np.arange(len(centers), dtype=np.int64)  # noqa: E731
            with mock.patch.object(OptimizationWorker, "_primitives_touching", everything),                     mock.patch.object(OptimizationWorker, "_union_sdf_np_near_first",
                                      lambda self, c, r, q, p, e=None, b=None, aabbs=None: self._union_sdf_np(c, r, q, p, e, b)):
                old = worker._resolve_degenerate_primitives(c, r, q, candidates, e, b)
            np.testing.assert_array_equal(new[0], old[0])
            np.testing.assert_array_equal(new[1], old[1])
            self.assertEqual(new[2], old[2])
            kinds.update({"delete"} if len(new[0]) else set())
            kinds.update({"shrink"} if new[2] else set())
            kinds.update({"keep"} if len(new[0]) + new[2] < len(candidates) else set())
        self.assertEqual(kinds, {"delete", "shrink", "keep"}, "all three decisions are compared")


if __name__ == "__main__":
    unittest.main()
