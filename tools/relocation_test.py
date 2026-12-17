"""Relocation at the primitive cap.

With few primitives the start can leave a feature without any primitive (both
ears of a 15-SQ bunny) while the body holds the rest.  At the cap no split or
spawn can run, so ``_plan_relocations`` moves the primitive whose loss
contribution is smallest to the worst uncovered cluster, and
``_undo_failed_relocations`` moves it back when the new place did not pay off.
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

N, DX, ORIGIN = 48, 0.05, -1.2
BODY_C, BODY_R = np.array([-0.3, 0.0, 0.0]), 0.6
EAR_C, EAR_R = np.array([0.75, 0.0, 0.0]), 0.22


def _grid_axes():
    axis = ORIGIN + (np.arange(N, dtype=np.float32) + 0.5) * DX
    return np.meshgrid(axis, axis, axis, indexing="ij")          # z, y, x


def _spheres_sdf(spheres) -> np.ndarray:
    z, y, x = _grid_axes()
    out = np.full(x.shape, np.inf, dtype=np.float32)
    for c, r in spheres:
        d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r
        out = np.minimum(out, d.astype(np.float32))
    return out


def _worker(spheres, **kwargs) -> OptimizationWorker:
    worker = OptimizationWorker(
        sdf_target_np=_spheres_sdf(spheres),
        origin=np.full(3, ORIGIN, dtype=np.float32),
        dx=DX,
        n=N,
        num_ellipsoids=3,
        max_ellipsoids=3,
        primitive_shape="ellipsoid",
        num_steps=2,
        maintenance_every=0,
        local_fit=False,
        symmetry_enabled=False,
        relocate_at_cap=True,
        relocate_eval_samples=4096,
        **kwargs,
    )
    worker._thick_ref, worker._thin_weight_eff = 1.0, 0.0
    return worker


def _quats(count: int) -> np.ndarray:
    return np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (count, 1))


def _shape(worker, n):
    return worker._shape_state_np(n, None, None)


class RelocationTest(unittest.TestCase):
    def test_redundant_body_primitive_moves_to_the_uncovered_feature(self) -> None:
        worker = _worker([(BODY_C, BODY_R), (EAR_C, EAR_R)])
        centers = np.array([[-0.3, 0.0, 0.0], [-0.32, 0.02, 0.0], [-0.3, 0.0, 0.05]], np.float32)
        radii = np.array([[0.58, 0.58, 0.58], [0.3, 0.3, 0.3], [0.25, 0.25, 0.25]], np.float32)
        worker._primitive_ids = np.arange(3)
        eps, bend = _shape(worker, 3)
        moves, regions = worker._plan_relocations(
            centers, radii, _quats(3), eps, bend, step=1000)
        self.assertEqual(len(moves), 1)
        self.assertIn(int(moves[0][0]), (1, 2))            # never the body itself
        seed = np.asarray(regions[0]["seed_world"])
        self.assertLess(float(np.linalg.norm(seed - EAR_C)), EAR_R)
        self.assertGreater(regions[0]["severity"],
                           worker._relocate_gain_ratio * regions[0]["relocation_cost"])

    def test_nothing_moves_when_every_feature_is_covered(self) -> None:
        worker = _worker([(BODY_C, BODY_R), (EAR_C, EAR_R)])
        centers = np.array([[-0.3, 0.0, 0.0], [0.75, 0.0, 0.0], [-0.3, 0.0, 0.05]], np.float32)
        radii = np.array([[0.58, 0.58, 0.58], [0.21, 0.21, 0.21], [0.25, 0.25, 0.25]], np.float32)
        worker._primitive_ids = np.arange(3)
        eps, bend = _shape(worker, 3)
        moves, _regions = worker._plan_relocations(
            centers, radii, _quats(3), eps, bend, step=1000)
        self.assertEqual(moves, [])

    def test_young_primitives_stay_and_block_their_cluster(self) -> None:
        worker = _worker([(BODY_C, BODY_R), (EAR_C, EAR_R)])
        centers = np.array([[-0.3, 0.0, 0.0], [-0.32, 0.02, 0.0], [0.7, 0.0, 0.0]], np.float32)
        radii = np.array([[0.58, 0.58, 0.58], [0.3, 0.3, 0.3], [0.05, 0.05, 0.05]], np.float32)
        worker._relocation_births = {0: 0, 1: 0, 2: 900}    # row 2 spawned last round
        worker._primitive_ids = np.arange(3)
        eps, bend = _shape(worker, 3)
        moves, _regions = worker._plan_relocations(
            centers, radii, _quats(3), eps, bend, step=1000)
        self.assertEqual(moves, [])

    def test_reissued_mirror_id_inherits_its_age(self) -> None:
        # The symmetric layout rebuilds a mirror from its source each round;
        # the second row descending from one old row gets a fresh id (12 from
        # 2).  It is the same primitive, not a spawn, so it must not count as
        # young and block its neighbourhood for the whole fit.
        worker = _worker([(BODY_C, BODY_R), (EAR_C, EAR_R)])
        worker._relocation_births = {0: 0, 1: 0, 2: 0}
        worker._primitive_id_parent = {12: 2}
        worker._primitive_ids = np.array([0, 1, 12])
        young = worker._relocation_young_rows(3, step=1500)
        self.assertEqual(young.tolist(), [False, False, False])
        self.assertEqual(worker._relocation_births[12], 0)
        # A genuinely new row (a spawn: no parent) is young.
        worker._primitive_ids = np.array([0, 1, 13])
        young = worker._relocation_young_rows(3, step=1650)
        self.assertEqual(young.tolist(), [False, False, True])

    def test_move_that_did_not_pay_off_is_undone_and_blocked(self) -> None:
        worker = _worker([(BODY_C, BODY_R), (EAR_C, EAR_R)])
        old = (np.array([[-0.3, 0.0, 0.05]], np.float32), np.array([[0.25, 0.25, 0.25]], np.float32),
               _quats(1), *_shape(worker, 1))
        # The spawn (row 2, id 7) shrank to nothing at the ear.
        centers = np.array([[-0.3, 0.0, 0.0], [0.75, 0.0, 0.0], [0.75, 0.0, 0.0]], np.float32)
        radii = np.array([[0.58, 0.58, 0.58], [0.21, 0.21, 0.21], [0.01, 0.01, 0.01]], np.float32)
        worker._primitive_ids = np.array([0, 1, 7])
        worker._relocation_births = {0: 0, 1: 0, 7: 450}
        later = dict(step=600, seed=np.array([-0.3, 0.0, 0.0], np.float32),
                     tabu_radius=0.2, cost=1.0, params=old)          # not due yet
        worker._relocation_pending = [dict(step=300, seed=np.array([0.75, 0.0, 0.0], np.float32),
                                           tabu_radius=0.2, cost=50.0, params=old), later]
        eps, bend = _shape(worker, 3)
        out = worker._undo_failed_relocations(
            centers, radii, _quats(3), eps, bend, np.arange(3), step=600)
        c, r, _q, _e, _b, lineage, n_undone = out
        self.assertEqual(n_undone, 1)
        np.testing.assert_allclose(c[-1], old[0][0])
        np.testing.assert_allclose(r[-1], old[1][0])
        self.assertEqual(len(c), 3)
        self.assertEqual(lineage.tolist(), [0, 1, -1])
        self.assertEqual(len(worker._relocation_tabu), 1)
        self.assertEqual(len(worker._relocation_pending), 1)
        self.assertIs(worker._relocation_pending[0], later)

    def test_move_that_left_a_hole_in_the_body_is_undone(self) -> None:
        worker = _worker([(BODY_C, BODY_R), (EAR_C, EAR_R)])
        # The removed primitive filled the middle of the body ...
        old = (np.array([[-0.3, 0.0, 0.0]], np.float32), np.array([[0.35, 0.35, 0.35]], np.float32),
               _quats(1), *_shape(worker, 1))
        # ... the spawn covers the ear well, but nothing fills the middle now.
        centers = np.array([[-0.65, 0.0, 0.0], [0.0, 0.0, 0.0], [0.75, 0.0, 0.0]], np.float32)
        radii = np.array([[0.25, 0.5, 0.5], [0.2, 0.2, 0.2], [0.21, 0.21, 0.21]], np.float32)
        worker._primitive_ids = np.array([0, 1, 7])
        worker._relocation_births = {0: 0, 1: 0, 7: 450}
        inside = worker._relocation_inside_points()
        worker._relocation_pending = [dict(
            step=300, seed=np.array([0.75, 0.0, 0.0], np.float32), tabu_radius=0.2,
            cost=1.0, inside_cover=np.ones(len(inside), dtype=bool), params=old)]
        eps, bend = _shape(worker, 3)
        out = worker._undo_failed_relocations(
            centers, radii, _quats(3), eps, bend, np.arange(3), step=600)
        c, _r, _q, _e, _b, _lineage, n_undone = out
        self.assertEqual(n_undone, 1)
        np.testing.assert_allclose(c[-1], old[0][0])
        self.assertEqual(worker._relocation_log[-1][-1], False)
        self.assertGreater(worker._relocation_log[-1][-2],
                           worker._relocate_void_tolerance * len(inside))    # hole samples
        # The ear spot stays open; the restored body primitive is pinned.
        self.assertEqual(worker._relocation_tabu, [])
        self.assertEqual(len(worker._relocation_pins), 1)
        eps, bend = _shape(worker, 3)
        moves, _regions = worker._plan_relocations(
            c, _r, _q, eps, bend, step=1000)
        self.assertNotIn(2, [int(r) for m in moves for r in m])

    def test_symmetry_moves_a_mirror_pair_into_both_features(self) -> None:
        ears = [(np.array([0.8, 0.0, 0.0]), EAR_R), (np.array([-0.8, 0.0, 0.0]), EAR_R)]
        worker = _worker([(np.zeros(3), 0.55)] + ears)
        worker._symmetry_enabled, worker._sym_axis, worker._sym_plane = True, 0, 0.0
        worker._sym_n_op, worker._sym_n_so = 1, 2
        centers = np.array([[0.0, 0.0, 0.0],                       # on plane
                            [0.15, 0.0, 0.0], [0.2, 0.1, 0.0],      # source
                            [-0.15, 0.0, 0.0], [-0.2, 0.1, 0.0]],   # mirror
                           np.float32)
        radii = np.array([[0.54, 0.54, 0.54], [0.3, 0.3, 0.3], [0.2, 0.2, 0.2],
                          [0.3, 0.3, 0.3], [0.2, 0.2, 0.2]], np.float32)
        worker._primitive_ids = np.arange(5)
        eps, bend = _shape(worker, 5)
        moves, regions = worker._plan_relocations(
            centers, radii, _quats(5), eps, bend, step=1000)
        self.assertEqual(len(moves), 1)
        rows = sorted(int(r) for r in moves[0])
        self.assertIn(rows, ([1, 3], [2, 4]))                # a whole mirror pair
        seed = np.asarray(regions[0]["seed_world"])
        self.assertLess(min(np.linalg.norm(seed - c) for c, _r in ears), EAR_R)


if __name__ == "__main__":
    unittest.main()
