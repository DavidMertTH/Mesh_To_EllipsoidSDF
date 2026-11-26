"""Faster fit setup must give the same normals and validation strata as before.

Run: python tools/fit_setup_speed_test.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fit_validation  # noqa: E402
from sdf_samples import sdf_grid_normals, sdf_grid_normals_at, sdf_grid_normals_wp  # noqa: E402


def _reference_apportion(capacities, weights, total):
    """The former per-seat scan, kept as the reference."""
    capacities = np.asarray(capacities, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    allocation = np.zeros_like(capacities)
    for _ in range(int(total)):
        active = allocation < capacities
        if not np.any(active):
            break
        scores = np.full(weights.shape, -np.inf, dtype=np.float64)
        scores[active] = weights[active] / (allocation[active] + 1.0)
        if float(np.max(scores)) <= 0.0:
            spare = capacities - allocation
            choice = int(np.argmax(np.where(active, spare, -1)))
        else:
            choice = int(np.argmax(scores))
        allocation[choice] += 1
    return allocation


def _sphere_grid(shape, dx, rng):
    nz, ny, nx = shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    p = np.stack([x, y, z], axis=-1).astype(np.float64) * dx
    centre = np.array([nx, ny, nz], np.float64) * dx * 0.4
    grid = np.linalg.norm(p - centre, axis=-1) - 3.0 * dx
    return (grid + rng.normal(0.0, 0.05 * dx, size=grid.shape)).astype(np.float32)


class GridNormalsTest(unittest.TestCase):
    SHAPES = [(9, 7, 11), (3, 4, 5), (2, 6, 5), (1, 5, 6), (6, 1, 2), (20, 18, 16)]

    def test_normals_at_indices_match_the_full_grid(self):
        rng = np.random.default_rng(0)
        for shape in self.SHAPES:
            grid = _sphere_grid(shape, 0.01, rng)
            full = sdf_grid_normals(grid, 0.01).reshape(-1, 3)
            idx = rng.choice(grid.size, size=min(grid.size, 200), replace=False)
            np.testing.assert_allclose(sdf_grid_normals_at(grid, 0.01, idx), full[idx],
                                       atol=2e-6, err_msg=str(shape))
            # every face / edge voxel too
            np.testing.assert_allclose(sdf_grid_normals_at(grid, 0.01, np.arange(grid.size)), full,
                                       atol=2e-6, err_msg=str(shape))

    def test_flat_regions_give_zero_normals(self):
        grid = np.zeros((4, 4, 4), np.float32)
        self.assertFalse(sdf_grid_normals_at(grid, 0.1, np.arange(64)).any())
        self.assertFalse(sdf_grid_normals_wp(grid, 0.1, device="cpu").numpy().any())

    def test_device_normals_match_numpy(self):
        import warp as wp
        rng = np.random.default_rng(1)
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
        for device in devices:
            for shape in self.SHAPES:
                grid = _sphere_grid(shape, 0.02, rng)
                got = sdf_grid_normals_wp(grid, 0.02, device=device).numpy()
                np.testing.assert_allclose(got, sdf_grid_normals(grid, 0.02).reshape(-1, 3),
                                           atol=2e-6, err_msg=f"{device} {shape}")

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            sdf_grid_normals_at(np.zeros((3, 3), np.float32), 0.1, [0])
        with self.assertRaises(ValueError):
            sdf_grid_normals_wp(np.zeros((3, 3, 3), np.float32), 0.0, device="cpu")


class ApportionTest(unittest.TestCase):
    def test_heap_allocation_matches_the_seat_scan(self):
        rng = np.random.default_rng(2)
        for _ in range(400):
            k = int(rng.integers(1, 6))
            caps = rng.integers(0, 60, size=k)
            weights = rng.choice([0.0, 0.1, 0.25, 0.5, 1.0, rng.random()], size=k)
            total = int(rng.integers(0, 200))
            np.testing.assert_array_equal(
                fit_validation._bounded_apportion(caps, weights, total),
                _reference_apportion(caps, weights, total),
                err_msg=f"{caps} {weights} {total}")

    def test_validation_sample_is_unchanged(self):
        rng = np.random.default_rng(3)
        grid = _sphere_grid((24, 22, 20), 0.01, rng)
        sample = fit_validation.stratified_validation_from_grid(
            grid, np.zeros(3, np.float32), 0.01, sample_count=500, include_normals=True)
        full = sdf_grid_normals(grid, 0.01).reshape(-1, 3)
        np.testing.assert_allclose(sample.normals, full[sample.source_indices], atol=2e-6)
        no_normals = fit_validation.stratified_validation_from_grid(
            grid, np.zeros(3, np.float32), 0.01, sample_count=500, include_normals=False)
        self.assertIsNone(no_normals.normals)
        original = fit_validation._bounded_apportion
        fit_validation._bounded_apportion = _reference_apportion
        try:
            reference = fit_validation.stratified_validation_from_grid(
                grid, np.zeros(3, np.float32), 0.01, sample_count=500)
        finally:
            fit_validation._bounded_apportion = original
        again = fit_validation.stratified_validation_from_grid(
            grid, np.zeros(3, np.float32), 0.01, sample_count=500)
        np.testing.assert_array_equal(again.source_indices, reference.source_indices)
        np.testing.assert_array_equal(again.strata, reference.strata)


if __name__ == "__main__":
    unittest.main()
