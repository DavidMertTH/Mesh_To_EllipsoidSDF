"""Main-fit primitives must stay out of detail-zone cores (beyond the free seam band).

Run: python tools/zone_intrusion_test.py
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp  # noqa: E402

import app_settings  # noqa: E402
import detail_zone_pose as dzp  # noqa: E402
import detail_zone_stage as stage  # noqa: E402
import detail_zones as dz  # noqa: E402
import optimization as optimization_module  # noqa: E402
from optimization import OptimizationWorker  # noqa: E402

N = 32
DX = 0.05
ORIGIN = np.full(3, -0.8, dtype=np.float32)
# core box x in [0.3, 0.7]; the "wrist" face is -x at 0.3
LO = np.array([0.3, -0.2, -0.2], np.float32)
HI = np.array([0.7, 0.2, 0.2], np.float32)


def _worker(weight=1.0, allow=0.0, frame=None):
    grid = np.full((N, N, N), -0.1, np.float32)
    cores = [(np.eye(4) if frame is None else frame, LO, HI, np.full(6, allow, np.float32))]
    return OptimizationWorker(
        sdf_target_np=grid, origin=ORIGIN, dx=DX, n=N, num_ellipsoids=1, num_steps=1,
        maintenance_every=0, superfit=False, local_fit=False, validation_patience=None,
        zone_intrusion_weight=weight, zone_cores=cores)


def _penalty(worker, center, radii):
    device = optimization_module.device
    c = wp.array(np.asarray([center], np.float32), dtype=wp.vec3, device=device, requires_grad=True)
    r = wp.array(np.asarray([radii], np.float32), dtype=wp.vec3, device=device, requires_grad=True)
    q = wp.array(np.array([0.0, 0.0, 0.0, 1.0], np.float32), device=device, requires_grad=True)
    e = wp.array(np.ones(2, np.float32), device=device, requires_grad=True)
    b = wp.zeros(2, dtype=wp.float32, device=device, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float32, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        worker._zone_intrusion_penalty(c, r, q, e, b, loss, offset=0, count=1)
    tape.backward(loss)
    return float(loss.numpy()[0]), r.grad.numpy()[0], c.grad.numpy()[0]


class ZoneIntrusionTest(unittest.TestCase):
    def test_forearm_needle_into_the_core_is_penalised_and_pulled_back(self):
        # centred at x = 0.1, long axis x reaching 0.5: 0.2 deep behind the -x face
        value, rgrad, cgrad = _penalty(_worker(), (0.1, 0.0, 0.0), (0.4, 0.05, 0.05))
        self.assertGreater(value, 0.0)
        self.assertGreater(rgrad[0], 0.0)          # shortening the long axis helps
        self.assertGreater(cgrad[0], 0.0)          # moving away from the core helps

    def test_outside_or_within_the_band_costs_nothing(self):
        self.assertEqual(_penalty(_worker(), (0.0, 0.0, 0.0), (0.25, 0.05, 0.05))[0], 0.0)
        self.assertEqual(_penalty(_worker(allow=0.25), (0.1, 0.0, 0.0), (0.4, 0.05, 0.05))[0], 0.0)
        self.assertEqual(_penalty(_worker(weight=0.0), (0.1, 0.0, 0.0), (0.4, 0.05, 0.05))[0], 0.0)

    def test_allowance_is_per_face(self):
        worker = _worker()
        allow = np.zeros(6, np.float32)
        allow[0] = 0.25                                 # free band behind -x, none elsewhere
        worker = OptimizationWorker(
            sdf_target_np=np.full((N, N, N), -0.1, np.float32), origin=ORIGIN, dx=DX, n=N,
            num_ellipsoids=1, num_steps=1, maintenance_every=0, superfit=False, local_fit=False,
            validation_patience=None, zone_intrusion_weight=1.0, zone_cores=[(np.eye(4), LO, HI, allow)])
        # through -x (0.2 deep, band 0.25): free; through +y side (0.1 deep, no band): penalised
        self.assertEqual(_penalty(worker, (0.1, 0.0, 0.0), (0.4, 0.05, 0.05))[0], 0.0)
        self.assertGreater(_penalty(worker, (0.5, 0.4, 0.0), (0.05, 0.3, 0.05))[0], 0.0)

    def test_posed_box_frame(self):
        # the box frame is the world rotated 90 deg about z: world +y maps to box +x
        frame = np.eye(4)
        frame[:3, :3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float64)
        worker = _worker(frame=frame)
        # in world the core now spans y in [0.3, 0.7]
        self.assertGreater(_penalty(worker, (0.0, 0.1, 0.0), (0.05, 0.4, 0.05))[0], 0.0)
        self.assertEqual(_penalty(worker, (0.1, 0.0, 0.0), (0.4, 0.05, 0.05))[0], 0.0)

    def test_negative_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            _worker(weight=-1.0)

    def test_mask_limits_the_boundary_to_the_marked_primitives(self):
        cores = [(np.eye(4), LO, HI, np.zeros(6, np.float32))]
        kwargs = dict(sdf_target_np=np.full((N, N, N), -0.1, np.float32), origin=ORIGIN, dx=DX, n=N,
                      num_ellipsoids=1, num_steps=1, maintenance_every=0, superfit=False,
                      local_fit=False, validation_patience=None, zone_intrusion_weight=1.0,
                      zone_cores=cores)
        marked = OptimizationWorker(zone_intrusion_mask=np.array([True]), **kwargs)
        free = OptimizationWorker(zone_intrusion_mask=np.array([False]), **kwargs)
        needle = ((0.1, 0.0, 0.0), (0.4, 0.05, 0.05))
        self.assertGreater(_penalty(marked, *needle)[0], 0.0)
        self.assertEqual(_penalty(free, *needle)[0], 0.0)


class ZoneCoreWiringTest(unittest.TestCase):
    def _zone(self, index=1):
        return dz.DetailZone(index=index, lo=np.full(3, -1.0), hi=np.full(3, 1.0),
                             core_lo=np.full(3, -0.5), core_hi=np.full(3, 0.5),
                             vertex_indices=np.arange(1), area=1.0, median_diameter=0.1)

    def test_carve_sets_the_face_allowance_and_main_cores_use_it(self):
        zone = self._zone()
        plan = SimpleNamespace(zones=[zone], settings={}, vertices=None, dx=0.1)
        grid = np.full((2, 2, 2), -0.1, np.float32)
        wrist = np.array([[0.5, 0.0, 0.0]], np.float32)          # on the +x face
        stage.carve_global_target(plan, grid, np.full(3, -1.0, np.float32), 0.1, None, joints=wrist)
        allow = plan.face_allowance[1]
        self.assertAlmostEqual(float(allow[3]), 0.0)              # +x: joint, no band
        self.assertAlmostEqual(float(allow[0]), 0.3, places=5)    # -x: 3 voxels
        cores = stage.main_zone_cores(plan)
        self.assertEqual(len(cores), 1)
        np.testing.assert_allclose(cores[0][0], np.eye(4))
        np.testing.assert_allclose(cores[0][3], allow)

    def test_record_keeps_the_allowance_for_the_pose_fits(self):
        zone = self._zone()
        record = dzp.ZoneRecord(zones=[zone], labels=np.array([1]), dx=0.1, jobs={},
                                fit_from_rig=np.eye(4), vertex_count=1,
                                face_allowance={1: np.array([0.3, 0.3, 0.3, 0.0, 0.3, 0.3])})
        frame = np.eye(4)
        frame[:3, 3] = [0.2, 0.0, 0.0]
        cores = record.zone_cores({1: frame})
        np.testing.assert_allclose(cores[0][0], frame)
        np.testing.assert_allclose(cores[0][3], [0.3, 0.3, 0.3, 0.0, 0.3, 0.3])
        # an older record without allowances falls back to the 3-voxel band
        plain = dzp.ZoneRecord(zones=[zone], labels=np.array([1]), dx=0.1, jobs={},
                               fit_from_rig=np.eye(4), vertex_count=1)
        np.testing.assert_allclose(plain.zone_cores({1: np.eye(4)})[0][3], np.full(6, 0.3), atol=1e-6)
        self.assertEqual(record.zone_cores({}), [])

    def test_outside_primitives_are_main_and_non_member_zone_primitives(self):
        # bones: 0 root, 1 forearm (parent 0), 2 hand (parent 1), 3 finger (parent 2)
        skeleton = SimpleNamespace(bones=[SimpleNamespace(parent_index=-1),
                                          SimpleNamespace(parent_index=0),
                                          SimpleNamespace(parent_index=1),
                                          SimpleNamespace(parent_index=2)])
        zone = self._zone(1)
        record = dzp.ZoneRecord(zones=[zone], labels=np.array([-1, -1, 1, 1, 1]), dx=0.1, jobs={},
                                fit_from_rig=np.eye(4), vertex_count=1, anchors={1: 2})
        self.assertEqual(record.member_bones(skeleton, 1), {2, 3})
        bones = np.array([1, 2, 1, 2, 3])           # main forearm, main hand, zone stub, zone hand, finger
        np.testing.assert_array_equal(record.outside_primitives(skeleton, bones),
                                      [True, True, True, False, False])
        np.testing.assert_array_equal(record.outside_primitives(skeleton, bones, 1),
                                      [False, False, True, False, False])
        unanchored = dzp.ZoneRecord(zones=[zone], labels=np.array([-1, 1]), dx=0.1, jobs={},
                                    fit_from_rig=np.eye(4), vertex_count=1)
        np.testing.assert_array_equal(unanchored.outside_primitives(skeleton, np.array([1, 1])),
                                      [True, False])

    def test_setting_reaches_the_optimizer(self):
        self.assertEqual(app_settings.defaults()["zone_intrusion_weight"], 2.0)
        from main_window import MainWindow
        self.assertEqual(MainWindow._optimizer_settings({"zone_intrusion_weight": 2.0}),
                         {"zone_intrusion_weight": 2.0})


class SeamRefitBoundaryTest(unittest.TestCase):
    """The seam refit keeps outside primitives out of the cores as well."""

    def test_torch_probe_points_match_the_fit_probes(self):
        import torch
        import bone_motion as bm
        import detail_zone_stitch as dzs
        from superquadric_geometry import surface_points
        rng = np.random.default_rng(5)
        c = rng.normal(size=(4, 3)).astype(np.float32) * 0.1
        r = rng.uniform(0.02, 0.2, size=(4, 3)).astype(np.float32)
        q = rng.normal(size=(4, 4)); q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
        e = rng.uniform(0.3, 1.8, size=(4, 2)).astype(np.float32)
        dirs = torch.tensor(bm._direction_params(bm.PROBE_DIRECTIONS))
        pts = dzs._probe_points(torch, torch.tensor(c), torch.tensor(np.log(r)), torch.tensor(q),
                                torch.tensor(e), torch.zeros(4, 2), dirs).numpy()
        for i in range(4):
            np.testing.assert_allclose(pts[i], surface_points(c[i], r[i], q[i], e[i], bm.PROBE_DIRECTIONS),
                                       atol=2e-5)

    def _problem(self, dzs, zone, train, centre):
        """Target: a sphere of radius 0.35 around ``centre`` that also fills the core."""
        rng = np.random.default_rng(7 + zone)
        pts = (np.asarray(centre) + rng.uniform(-0.45, 0.45, size=(1500, 3))).astype(np.float32)
        targets = (np.linalg.norm(pts - np.asarray(centre), axis=1) - 0.35).astype(np.float32)
        return dzs.SeamProblem(zone=zone, train=np.array(train), context=np.array([], int),
                               points=pts, targets=targets, window=None)

    def _setup(self):
        import detail_zone_stitch as dzs
        c = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], np.float32)
        r = np.array([[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]], np.float32)
        q = np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32)
        problems = [self._problem(dzs, 0, [0], c[0]), self._problem(dzs, 1, [1], c[1])]
        # cores right next to each primitive (+x side), no free band
        cores = [(np.eye(4), np.array([0.25, -0.5, -0.5]), np.array([1.0, 0.5, 0.5]), np.zeros(6)),
                 (np.eye(4), np.array([3.25, -0.5, -0.5]), np.array([4.0, 0.5, 0.5]), np.zeros(6))]
        return dzs, (c, r, q, None), problems, cores

    def test_refit_stays_out_of_the_core(self):
        import torch
        dzs, params, problems, cores = self._setup()
        free = dzs.solve(params, problems[:1], 0.05, steps=150, device="cpu")
        held = dzs.solve(params, problems[:1], 0.05, steps=150, device="cpu",
                         intrusion=dict(cores=cores, weight=50.0, outside=np.array([True, True])))
        setup = dzs._intrusion_setup(torch, dict(cores=cores, weight=1.0, outside=np.array([True, True])), "cpu")

        def depth(out):
            return float(dzs._intrusion_excess(
                torch, setup, torch.tensor(out[0][:1]), torch.tensor(np.log(out[1][:1])),
                torch.tensor(out[2][:1]), torch.ones(1, 2), torch.zeros(1, 2))[0])
        self.assertGreater(depth(free), 0.0)                 # the sphere target pulls it in
        self.assertLess(depth(held), 0.25 * depth(free))
        # not outside: no boundary
        same = dzs.solve(params, problems[:1], 0.05, steps=150, device="cpu",
                         intrusion=dict(cores=cores, weight=50.0, outside=np.array([False, False])))
        np.testing.assert_allclose(same[1], free[1], atol=1e-6)

    def test_grouped_equals_sequential_with_the_boundary(self):
        dzs, params, problems, cores = self._setup()
        boundary = dict(cores=cores, weight=50.0, outside=np.array([True, True]))
        together = dzs.solve(params, problems, 0.05, steps=60, device="cpu", intrusion=boundary)
        state = params
        for problem in problems:
            state = dzs.solve(state, [problem], 0.05, steps=60, device="cpu", intrusion=boundary)
        # same loss per seam; only the summation order differs (Adam amplifies
        # float noise to ~5e-5 over 60 steps)
        for a, b in zip(together[:3], state[:3]):
            np.testing.assert_allclose(a, b, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
