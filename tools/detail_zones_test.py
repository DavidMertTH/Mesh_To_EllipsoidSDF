"""Unit tests for detail_zones (thin-feature zones fitted at their own resolution).

The synthetic shape is a sphere (radius 0.5) with two thin rods mirrored across
x = 0; distances are analytic, so no GPU is needed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import detail_zones as dz  # noqa: E402
from mesh_io import normalize_mesh_capture  # noqa: E402

ROD_RADIUS = 0.02
ROD_START, ROD_END = 0.45, 0.85


def _rod_sdf(p, sign):
    a = np.array([sign * ROD_START, 0.0, 0.0])
    b = np.array([sign * ROD_END, 0.0, 0.0])
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1) - ROD_RADIUS


def shape_sdf(points):
    p = np.asarray(points, np.float64).reshape(-1, 3)
    sphere = np.linalg.norm(p, axis=1) - 0.5
    return np.minimum(sphere, np.minimum(_rod_sdf(p, 1.0), _rod_sdf(p, -1.0))).astype(np.float32)


def shape_mesh():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    parts = [sphere]
    for sign in (1.0, -1.0):
        rod = trimesh.creation.capsule(height=ROD_END - ROD_START, radius=ROD_RADIUS, count=[16, 16])
        rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        rod.apply_translation([sign * 0.5 * (ROD_START + ROD_END), 0.0, 0.0])
        parts.append(rod)
    mesh = trimesh.util.concatenate(parts)
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int64)


def quat_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class DiameterTest(unittest.TestCase):
    def test_sphere_diameter_is_exact(self):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
        d = dz.exact_vertex_diameters(sphere.vertices, sphere.faces,
                                      lambda p: (np.linalg.norm(p, axis=1) - 0.3).astype(np.float32))
        np.testing.assert_allclose(d, 0.6, rtol=0.08)

    def test_rod_is_thinner_than_body(self):
        v, f = shape_mesh()
        d = dz.exact_vertex_diameters(v, f, shape_sdf)
        on_rod = np.abs(v[:, 0]) > 0.6
        self.assertLess(float(np.median(d[on_rod])), 3 * ROD_RADIUS)
        self.assertGreater(float(np.median(d[np.abs(v[:, 0]) < 0.3])), 0.8)


class ZoneDetectionTest(unittest.TestCase):
    def setUp(self):
        self.v, self.f = shape_mesh()
        self.d = dz.exact_vertex_diameters(self.v, self.f, shape_sdf)
        self.dx = 0.05     # rods (diameter 0.04) are thinner than one voxel

    def test_two_rod_zones_and_no_body_zone(self):
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        self.assertEqual(len(zones), 2)
        for zone in zones:
            self.assertGreater(abs(float(zone.center[0])), 0.5)
            self.assertLess(zone.median_diameter, 3 * ROD_RADIUS)
            self.assertGreater(zone.complexity, 0.0)
            inside = np.all((self.v >= zone.lo) & (self.v <= zone.hi), axis=1)
            self.assertFalse(np.any(inside & (np.linalg.norm(self.v, axis=1) < 0.3)))

    def test_zones_cover_the_thinnest_parts_at_any_grid(self):
        for dx in (0.005, 0.02, 0.05, 0.1):
            zones = dz.detect_detail_zones(self.v, self.f, self.d, dx)
            self.assertEqual(len(zones), 2, f"dx {dx}")
            for zone in zones:
                self.assertGreater(abs(float(zone.center[0])), 0.5)
        # voxel-only detection (relative = 0): a fine grid resolves the rods
        self.assertEqual(dz.detect_detail_zones(self.v, self.f, self.d, dx=0.005, relative=0.0,
                                                min_area_vox=2.0), [])

    def test_thin_limit_is_relative_to_the_mesh(self):
        d = np.array([1.0, 10.0, 10.0, 10.0], np.float32)    # area-weighted median 10
        a = np.array([1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(dz.thin_limit(d, a, 0.1, threshold_vox=1.5, relative=0.25), 2.5)
        self.assertAlmostEqual(dz.thin_limit(d, a, 10.0, threshold_vox=1.5, relative=0.25), 15.0)
        self.assertAlmostEqual(dz.thin_limit(d, a, 0.1, threshold_vox=1.5, relative=0.0), 0.15)

    def test_mirror_pairing(self):
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        dz.pair_mirrored_zones(zones, self.v, self.f, shape_sdf, axis=0, plane=0.0, dx=self.dx)
        self.assertEqual(sum(z.mirror_of is None for z in zones), 1)
        mirror = next(z for z in zones if z.mirror_of is not None)
        self.assertEqual(mirror.mirror_axis, 0)
        self.assertNotEqual(mirror.mirror_of, mirror.index)

    def test_asymmetric_geometry_is_not_paired(self):
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        shifted = lambda p: shape_sdf(np.asarray(p) + np.array([0.0, 0.08, 0.0]))  # noqa: E731
        dz.pair_mirrored_zones(zones, self.v, self.f, shifted, axis=0, plane=0.0, dx=self.dx)
        self.assertTrue(all(z.mirror_of is None for z in zones))

    def test_mirror_pairs_found_without_axis_hint(self):
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        found = dz.find_mirror_pairs(zones, self.v, self.f, shape_sdf, self.dx)
        self.assertIsNotNone(found)
        self.assertEqual(found[0], 0)
        self.assertAlmostEqual(found[1], 0.0, places=5)

    def test_budget_allocation(self):
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        plan = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 120, 200)
        budgets = [z.reserve for z in zones]
        self.assertTrue(all(b >= 8 for b in budgets))
        self.assertEqual(plan.global_max, 200 - sum(budgets))
        self.assertLessEqual(plan.global_num, plan.global_max)
        # (the whole rods are zones: no share cap, so the weight is visible)
        lighter = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 120, 200,
                                           weight=0.5, max_share=0.95)
        heavier = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 120, 200,
                                           weight=2.0, max_share=0.95)
        self.assertGreater(heavier.total_max - heavier.global_max,
                           lighter.total_max - lighter.global_max)
        capped = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 10, 40,
                                          weight=100.0, max_share=0.5)
        self.assertLessEqual(sum(z.reserve for z in zones), 20)
        self.assertGreaterEqual(capped.global_max, 10)

    def test_zones_below_the_useful_minimum_stay_with_the_main_fit(self):
        """A zone whose share is below ``min_useful`` primitives is not fitted; the rest gain its share."""
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        self.assertGreaterEqual(len(zones), 2)
        free = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 150, 200, max_share=0.95)
        shares = {z.index: z.reserve for z in free.zones}
        smallest = min(shares.values())
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        ruled = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 150, 200,
                                         max_share=0.95, min_useful=smallest + 1)
        kept = {z.index: z.reserve for z in ruled.zones}
        self.assertLess(len(kept), len(shares), "the weakest zone is dropped")
        for index, reserve in kept.items():
            self.assertGreaterEqual(reserve, smallest + 1)
            self.assertGreaterEqual(reserve, shares[index], "the kept zones lose nothing")
        self.assertEqual(ruled.global_max, 200 - sum(kept.values()))
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        none = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx, 150, 200,
                                        max_share=0.95, min_useful=10_000)
        self.assertEqual((len(none.zones), none.global_max), (0, 200), "no zone: the main fit has it all")

    def test_budget_is_a_hard_ceiling(self):
        """Main fit + every zone (mirror copies included) never exceed Max."""
        for mirrored in (False, True):
            for total_max in (1, 4, 8, 16, 19, 20, 26, 27, 40, 64, 200):
                zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
                if mirrored:
                    dz.pair_mirrored_zones(zones, self.v, self.f, shape_sdf, axis=0,
                                           plane=0.0, dx=self.dx)
                plan = dz.allocate_detail_zones(zones, self.v, self.f, self.d, self.dx,
                                                total_max, total_max, weight=100.0)
                label = f"max {total_max}, mirrored {mirrored}"
                kept = {z.index: z for z in plan.zones}
                self.assertLessEqual(plan.global_max + sum(z.reserve for z in plan.zones),
                                     total_max, label)
                self.assertGreaterEqual(plan.global_max, min(10, total_max), label)
                self.assertLessEqual(plan.global_num, plan.global_max, label)
                for zone in plan.zones:
                    self.assertGreaterEqual(zone.reserve, 8, label)
                    if zone.mirror_of is not None:     # copies of the source's primitives
                        self.assertIn(zone.mirror_of, kept, label)
                        self.assertEqual(zone.reserve, kept[zone.mirror_of].reserve, label)
                for zone in zones:
                    if zone.index not in kept:
                        self.assertEqual(zone.reserve, 0, label)
        # cap = min(0.6 * Max, Max - 10): 20 affords one rod zone, a mirror pair
        # needs both rods (16) and therefore 27.
        zones = dz.detect_detail_zones(self.v, self.f, self.d, self.dx, min_area_vox=2.0)
        self.assertEqual(len(dz.allocate_detail_zones(
            zones, self.v, self.f, self.d, self.dx, 20, 20, weight=100.0).zones), 1)
        dz.pair_mirrored_zones(zones, self.v, self.f, shape_sdf, axis=0, plane=0.0, dx=self.dx)
        self.assertEqual(len(dz.allocate_detail_zones(
            zones, self.v, self.f, self.d, self.dx, 26, 26, weight=100.0).zones), 0)
        self.assertEqual(len(dz.allocate_detail_zones(
            zones, self.v, self.f, self.d, self.dx, 27, 27, weight=100.0).zones), 2)


class CarveTest(unittest.TestCase):
    def setUp(self):
        self.zone = DummyZone()

    def test_core_becomes_empty_space(self):
        pts = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.9, 0.0, 0.0], [3.0, 0.0, 0.0]], np.float32)
        values = np.full(4, -0.2, np.float32)
        carved, changed = dz.carve_values(pts, values, [self.zone])
        np.testing.assert_allclose(carved[:2], [0.5, 0.1], atol=1e-6)   # distance to the core face
        np.testing.assert_allclose(carved[2:], values[2:])
        self.assertEqual(changed.tolist(), [True, True, False, False])

    def test_grid_matches_point_carve(self):
        rng = np.random.default_rng(3)
        grid = rng.normal(size=(6, 7, 8)).astype(np.float32)
        origin, dx = np.array([-1.0, -1.1, -0.9], np.float32), 0.3
        carved = dz.carve_grid(grid, origin, dx, [self.zone])
        iz, iy, ix = np.meshgrid(np.arange(6), np.arange(7), np.arange(8), indexing="ij")
        pts = origin + (np.stack([ix, iy, iz], -1).reshape(-1, 3) + 0.5) * dx
        expected, _ = dz.carve_values(pts, grid.reshape(-1), [self.zone])
        np.testing.assert_allclose(carved.reshape(-1), expected, atol=1e-6)
        self.assertFalse(np.shares_memory(carved, grid))

    def test_seam_band_frees_only_the_rim_inside_the_mesh(self):
        # core box is [-0.5, 0.5]^3; band 0.2 inside each face
        pts = np.array([[0.45, 0, 0], [0.45, 0, 0], [0.0, 0, 0], [0.6, 0, 0]], np.float32)
        values = np.array([-0.1, 0.01, -0.1, -0.1], np.float32)  # inside, just outside, deep, beyond
        mask = dz.seam_band_mask(pts, values, [self.zone], 0.2)
        self.assertEqual(mask.tolist(), [True, False, False, False])
        self.assertFalse(dz.seam_band_mask(pts, values, [self.zone], 0.0).any())

    def test_seam_band_stops_at_a_joint_on_the_face(self):
        """A wrist on the +x face: no free band behind it; the other faces keep theirs."""
        pts = np.array([[0.45, 0, 0], [0.38, 0, 0], [-0.45, 0, 0], [0, 0.45, 0]], np.float32)
        values = np.full(4, -0.1, np.float32)
        free = dz.seam_band_mask(pts, values, [self.zone], 0.2)
        self.assertEqual(free.tolist(), [True, True, True, True])
        wrist = np.array([[0.49, 0.0, 0.0]], np.float32)            # 1 cm inside the +x face
        cut = dz.seam_band_mask(pts, values, [self.zone], 0.2, joints=wrist)
        self.assertEqual(cut.tolist(), [False, False, True, True])
        # a joint just outside the face counts too
        outside = dz.seam_band_mask(pts, values, [self.zone], 0.2, joints=np.array([[0.55, 0, 0]]))
        self.assertEqual(outside.tolist(), [False, False, True, True])

    def test_seam_band_reaches_up_to_a_joint_inside_the_core(self):
        """A joint 0.1 behind the face: samples between face and joint stay free."""
        pts = np.array([[0.45, 0, 0], [0.35, 0, 0]], np.float32)        # 0.05 and 0.15 deep
        values = np.full(2, -0.1, np.float32)
        mask = dz.seam_band_mask(pts, values, [self.zone], 0.2, joints=np.array([[0.4, 0, 0]]))
        self.assertEqual(mask.tolist(), [True, False])
        limits = dz.joint_face_limits(self.zone, np.array([[0.4, 0, 0]]), 0.2)
        np.testing.assert_allclose(limits, [0.2, 0.2, 0.2, 0.1, 0.2, 0.2], atol=1e-6)

    def test_joints_far_from_the_faces_leave_the_band(self):
        far = np.array([[0.0, 0.0, 0.0],          # deep inside the core (finger joint)
                        [3.0, 0.0, 0.0],          # far outside
                        [0.6, 0.6, 0.0]], np.float32)   # beside the box, past an edge
        np.testing.assert_allclose(dz.joint_face_limits(self.zone, far, 0.2), np.full(6, 0.2))
        np.testing.assert_allclose(dz.joint_face_limits(self.zone, None, 0.2), np.full(6, 0.2))

    def test_core_box_covers_free_ends_but_keeps_the_trim_at_seams(self):
        """A finger tip cut off by the quantile trim is covered again; the wrist side is not."""
        rng = np.random.default_rng(11)
        hand = rng.uniform([0.0, -0.1, -0.1], [1.0, 0.1, 0.1], size=(400, 3)).astype(np.float32)
        tip = np.array([[1.04, 0.0, 0.0], [1.05, 0.01, 0.0]], np.float32)       # longest finger
        wrist = np.array([[-0.03, 0.0, 0.0], [-0.04, 0.02, 0.0]], np.float32)  # thin, but at a seam
        forearm = rng.uniform([-0.6, -0.1, -0.1], [-0.01, 0.1, 0.1], size=(200, 3)).astype(np.float32)
        v = np.concatenate([hand, tip, wrist, forearm])
        idx = np.arange(len(hand) + len(tip) + len(wrist))                   # the zone's vertices
        lo = np.array([0.0, -0.1, -0.1], np.float32)
        hi = np.array([1.0, 0.1, 0.1], np.float32)
        new_lo, new_hi = dz.cover_free_ends(v, idx, lo, hi, margin=0.01)
        self.assertAlmostEqual(float(new_hi[0]), 1.06, places=5)             # tip + margin
        self.assertAlmostEqual(float(new_lo[0]), 0.0)                        # wrist: forearm beyond
        np.testing.assert_allclose(new_lo[1:], lo[1:])
        np.testing.assert_allclose(new_hi[1:], hi[1:])

    def test_free_ends_change_nothing_when_the_box_covers_all(self):
        v = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], np.float32)
        lo, hi = dz.cover_free_ends(v, np.arange(2), np.zeros(3), np.ones(3), margin=0.1)
        np.testing.assert_allclose(lo, np.zeros(3))
        np.testing.assert_allclose(hi, np.ones(3))
        lo, hi = dz.cover_free_ends(v, np.array([], int), np.zeros(3), np.ones(3), margin=0.1)
        np.testing.assert_allclose(hi, np.ones(3))

    def test_inside_any_core(self):
        mask = dz.inside_any_core(np.array([[0, 0, 0], [0.6, 0, 0]]), [self.zone])
        self.assertEqual(mask.tolist(), [True, False])

    def test_pack_round_trip(self):
        rng = np.random.default_rng(4)
        for k in (0, 2, 4):
            c, r, q = rng.normal(size=(5, 3)), rng.normal(size=(5, 3)), rng.normal(size=(5, 4))
            shape = rng.normal(size=(5, k)) if k else None
            out = dz.unpack_params(dz.pack_params(c, r, q, shape))
            np.testing.assert_allclose(out[0], c, rtol=1e-6)
            np.testing.assert_allclose(out[2], q, rtol=1e-6)
            if k:
                np.testing.assert_allclose(out[3], shape, rtol=1e-6)
            else:
                self.assertIsNone(out[3])


class TransformTest(unittest.TestCase):
    def test_submesh_and_normalization_match_mesh_io(self):
        v, f = shape_mesh()
        d = dz.exact_vertex_diameters(v, f, shape_sdf)
        zone = dz.detect_detail_zones(v, f, d, 0.05, min_area_vox=2.0)[0]
        sv, sf = dz.zone_submesh(v, f, zone)
        self.assertGreater(len(sf), 0)
        self.assertTrue(np.all((sv >= zone.lo) & (sv <= zone.hi)))
        self.assertLess(int(sf.max()), len(sv))
        center, scale = dz.normalization(sv)
        _, tf = normalize_mesh_capture(trimesh.Trimesh(sv.copy(), sf.copy(), process=False))
        np.testing.assert_allclose(center, tf.center, atol=1e-6)
        self.assertAlmostEqual(scale, tf.scale, places=5)
        n = dz.zone_grid_resolution(sv, zone.median_diameter, voxels_per_feature=8, n_min=64, n_max=512)
        self.assertGreaterEqual(n, 64)
        self.assertEqual(n % 16, 0)

    def test_from_normalized_round_trip_and_bend_units(self):
        rng = np.random.default_rng(1)
        c = rng.normal(size=(5, 3)).astype(np.float32)
        r = rng.uniform(0.1, 0.5, (5, 3)).astype(np.float32)
        q = rng.normal(size=(5, 4)).astype(np.float32)
        shape = np.column_stack([np.ones((5, 2)), rng.normal(size=(5, 2))]).astype(np.float32)
        center, scale = np.array([1.0, 2.0, 3.0], np.float32), 4.0
        wc, wr, wq, ws = dz.from_normalized((c, r, q, shape), center, scale)
        np.testing.assert_allclose(wc, c / 4 + center, rtol=1e-6)
        np.testing.assert_allclose(wr, r / 4, rtol=1e-6)
        np.testing.assert_allclose(ws[:, 2:], shape[:, 2:] * 4, rtol=1e-6)
        np.testing.assert_allclose(ws[:, :2], 1.0)

    def test_mirror_reflects_surface_points(self):
        rng = np.random.default_rng(2)
        for axis in range(3):
            c = rng.normal(size=(3, 3)).astype(np.float32)
            r = rng.uniform(0.1, 0.5, (3, 3)).astype(np.float32)
            q = rng.normal(size=(3, 4)).astype(np.float32)
            shape = np.column_stack([np.ones((3, 2)), rng.normal(size=(3, 2))]).astype(np.float32)
            mc, mr, mq, ms = dz.mirror_params((c, r, q, shape), axis, 0.25)
            reflect = np.eye(3)
            reflect[axis, axis] = -1
            for i in range(3):
                local = rng.normal(size=(20, 3)) * r[i]
                # bend: x += .5 kx z^2, y += .5 ky z^2
                bent = local.copy()
                bent[:, 0] += 0.5 * shape[i, 2] * local[:, 2] ** 2
                bent[:, 1] += 0.5 * shape[i, 3] * local[:, 2] ** 2
                world = bent @ quat_matrix(q[i]).T + c[i]
                expected = world @ reflect.T
                expected[:, axis] += 0.5
                m_local = local @ reflect.T                 # local frame flips on the same axis
                m_bent = m_local.copy()
                m_bent[:, 0] += 0.5 * ms[i, 2] * m_local[:, 2] ** 2
                m_bent[:, 1] += 0.5 * ms[i, 3] * m_local[:, 2] ** 2
                got = m_bent @ quat_matrix(mq[i]).T + mc[i]
                np.testing.assert_allclose(got, expected, atol=1e-5)
            again = dz.mirror_params((mc, mr, mq, ms), axis, 0.25)
            np.testing.assert_allclose(again[0], c, atol=1e-6)
            np.testing.assert_allclose(again[3], shape, atol=1e-6)

    def test_merge_keeps_unowned_and_pads_shapes(self):
        g = (np.zeros((4, 3)), np.ones((4, 3)), np.tile([0, 0, 0, 1.0], (4, 1)), None)
        keep = ~dz.inside_any_core(np.array([[0, 0, 0], [5, 5, 5], [0.1, 0, 0], [9, 9, 9]]), [DummyZone()])
        z = (np.full((2, 3), 7.0), np.ones((2, 3)), np.tile([0, 0, 0, 1.0], (2, 1)),
             np.array([[0.5, 0.6], [0.7, 0.8]], np.float32))
        c, r, q, s = dz.merge_zone_results(g, keep, [z])
        self.assertEqual(len(c), int(keep.sum()) + 2)
        self.assertEqual(s.shape, (len(c), 2))
        np.testing.assert_allclose(s[:int(keep.sum())], 1.0)
        np.testing.assert_allclose(s[-2:], z[3])


class CoverageTest(unittest.TestCase):
    def test_union_inside_shapes(self):
        identity = np.array([[0, 0, 0, 1.0]])
        sphere = (np.zeros((1, 3)), np.ones((1, 3)), identity, np.ones((1, 2)))
        inside = dz.union_inside(np.array([[0.5, 0.5, 0.5], [0.9, 0.9, 0.0]]), sphere)
        self.assertEqual(inside.tolist(), [True, False])
        boxy = (np.zeros((1, 3)), np.ones((1, 3)), identity, np.full((1, 2), 0.1))
        self.assertTrue(dz.union_inside(np.array([[0.9, 0.9, 0.0]]), boxy)[0])
        bent = (np.zeros((1, 3)), np.array([[0.2, 0.2, 1.0]]), identity,
                np.array([[1.0, 1.0, 1.0, 0.0]]))
        # bend x += 0.5 * kx * z^2 moves the tip at z = 0.8 to x = 0.32
        tip = np.array([[0.32, 0.0, 0.8], [0.0, 0.0, 0.8]])
        self.assertEqual(dz.union_inside(tip, bent).tolist(), [True, False])
        capsule = (np.zeros((1, 3)), np.array([[0.2, 0.2, 1.0]]), identity, None)
        got = dz.union_inside(np.array([[0.1, 0, 1.05], [0.3, 0, 0]]), capsule, capsule=True)
        self.assertEqual(got.tolist(), [True, False])

    def test_missing_rod_is_detected(self):
        v, f = shape_mesh()
        identity = np.array([0, 0, 0, 1.0])
        body = ([0, 0, 0], [0.52, 0.52, 0.52])
        rods = [([s * 0.65, 0, 0], [0.24, 0.03, 0.03]) for s in (1.0, -1.0)]

        def params(parts):
            c = np.array([p[0] for p in parts], np.float32)
            r = np.array([p[1] for p in parts], np.float32)
            return c, r, np.tile(identity, (len(parts), 1)), np.ones((len(parts), 2))
        full = dz.uncovered_fraction(v, f, shape_sdf, params([body] + rods), inset=0.01)
        missing = dz.uncovered_fraction(v, f, shape_sdf, params([body, rods[0]]), inset=0.01)
        self.assertLess(full, 0.02)
        # one rod is ~1.5 % of this test surface (a finger is ~8 % of a hand zone)
        self.assertGreater(missing, full + 0.008)


def _capsule_sdf(p, a, b, radius):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1) - radius


class SeamTest(unittest.TestCase):
    """Overlap pad, closed zone target and the seam refit (detail_zone_stitch)."""

    def test_wide_pad_only_next_to_limb_thick_geometry(self):
        # finger (radius 0.02) continuing a forearm (radius 0.06): limb seam, wide pad
        parts = []
        for radius, x0, x1 in ((0.06, -0.6, 0.2), (0.02, 0.15, 0.7)):
            part = trimesh.creation.capsule(height=x1 - x0, radius=radius, count=[24, 24])
            part.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            part.apply_translation([0.5 * (x0 + x1), 0.0, 0.0])
            parts.append(part)
        mesh = trimesh.util.concatenate(parts)
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.02)
        v, f = v.astype(np.float32), f.astype(np.int64)

        def arm_sdf(points):
            p = np.asarray(points, np.float64).reshape(-1, 3)
            return np.minimum(_capsule_sdf(p, [-0.6, 0, 0], [0.2, 0, 0], 0.06),
                              _capsule_sdf(p, [0.15, 0, 0], [0.7, 0, 0], 0.02)).astype(np.float32)
        d = dz.exact_vertex_diameters(v, f, arm_sdf)
        dx = 0.05
        for pad in (2.0, 4.0, 6.0):
            zones = dz.detect_detail_zones(v, f, d, dx, min_area_vox=2.0,
                                           pad_vox=pad, pad_fraction=0.0)
            dz.narrow_thick_seams(zones, arm_sdf, dx, pad_fraction=0.0)
            zone = zones[0]
            self.assertTrue(zone.limb_seam)
            np.testing.assert_allclose(zone.core_lo - zone.lo, pad * dx, rtol=1e-5)
            np.testing.assert_allclose(zone.hi - zone.core_hi, pad * dx, rtol=1e-5)
        # rods on a big sphere: the wide pad would reach into the sphere, keep it narrow
        # (grid as in detail_zone_app_test: the whole rod is the zone core)
        v, f = shape_mesh()
        d = dz.exact_vertex_diameters(v, f, shape_sdf)
        dx = 1.7 / 64
        zones = dz.detect_detail_zones(v, f, d, dx, threshold_vox=4.0, pad_vox=4.0,
                                       pad_fraction=0.0)
        self.assertEqual(len(zones), 2)
        self.assertLess(float(np.min(np.abs([z.core_lo[0] for z in zones]))), 0.5)
        dz.narrow_thick_seams(zones, shape_sdf, dx, narrow_pad_vox=2.0, pad_fraction=0.0)
        for zone in zones:
            self.assertFalse(zone.limb_seam)
            np.testing.assert_allclose(zone.core_lo - zone.lo, 2.0 * dx, rtol=1e-5)

    def test_closed_target_caps_the_crop_box(self):
        from sdf_samples import SdfSampleSet
        crop_lo = np.array([0.6, -0.1, -0.1], np.float32)
        crop_hi = np.array([0.95, 0.1, 0.1], np.float32)
        origin, dx = np.array([0.3, -0.12, -0.12], np.float32), 0.02
        grid = np.zeros((12, 12, 36), np.float32)
        grid[0, 0, 0] = 1.0e6                       # far voxel the crop grid did not compute
        closed, _ = dz.close_zone_target(grid, origin, dx, None, shape_sdf, crop_lo, crop_hi)
        iz, iy, ix = np.meshgrid(np.arange(12), np.arange(12), np.arange(36), indexing="ij")
        pts = origin + (np.stack([ix, iy, iz], -1).reshape(-1, 3) + 0.5) * dx
        expected = np.maximum(shape_sdf(pts), dz.box_sdf(pts, crop_lo, crop_hi))
        np.testing.assert_allclose(closed.reshape(-1)[1:], expected[1:], atol=1e-5)
        self.assertEqual(float(closed[0, 0, 0]), 1.0e6)
        # samples: inside the rod and inside the crop -> negative; rod beyond the crop -> cap
        points = np.array([[0.7, 0, 0], [0.5, 0, 0], [0.7, 0.0, ROD_RADIUS]], np.float32)
        normals = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1]], np.float32)
        samples = SdfSampleSet(points, np.zeros(3, np.float32), normals=normals, dx=dx)
        _, out = dz.close_zone_target(grid, origin, dx, samples, shape_sdf, crop_lo, crop_hi)
        self.assertLess(out.values[0], 0.0)
        self.assertAlmostEqual(float(out.values[1]), 0.1, places=5)   # distance to the crop face
        self.assertEqual(out.normals[1].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(out.normals[2].tolist(), [0.0, 0.0, 1.0])
        self.assertIn("closed", out.source)

    def _two_rods(self):
        """Two mirrored rods (radius 0.1, x in ±[0.2, 1.0]); zones on the outer ends."""
        parts = []
        for sign in (1.0, -1.0):
            rod = trimesh.creation.capsule(height=0.8, radius=0.1, count=[24, 24])
            rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            rod.apply_translation([sign * 0.6, 0.0, 0.0])
            parts.append(rod)
        mesh = trimesh.util.concatenate(parts)
        # a capsule has no vertices along its cylinder; real meshes are dense
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.03)
        v, f = v.astype(np.float32), f.astype(np.int64)

        def sdf(points):
            p = np.asarray(points, np.float64).reshape(-1, 3)
            return np.minimum(_capsule_sdf(p, [0.2, 0, 0], [1.0, 0, 0], 0.1),
                              _capsule_sdf(p, [-1.0, 0, 0], [-0.2, 0, 0], 0.1)).astype(np.float32)
        zones = []
        for index, sign in enumerate((1.0, -1.0)):
            lo = np.array([0.6, -0.15, -0.15], np.float32)
            hi = np.array([1.15, 0.15, 0.15], np.float32)
            if sign < 0:
                lo, hi = np.array([-hi[0], lo[1], lo[2]]), np.array([-lo[0], hi[1], hi[2]])
            zones.append(dz.DetailZone(
                index=index, lo=lo - 0.1, hi=hi + 0.1, core_lo=lo, core_hi=hi,
                vertex_indices=np.flatnonzero(sign * v[:, 0] > 0.6), area=1.0,
                median_diameter=0.2, mirror_of=0 if index else None,
                mirror_axis=0 if index else None, mirror_plane=0.0))
        return v, f, sdf, zones

    def test_seam_refit_closes_the_gap_and_keeps_mirror_symmetry(self):
        import detail_zone_stitch as dzs
        v, f, sdf, zones = self._two_rods()
        identity = [0.0, 0.0, 0.0, 1.0]
        # main fit ends at |x| = 0.5, zone fit starts at |x| = 0.65: a gap at the seam
        c = np.array([[0.35, 0, 0], [-0.35, 0, 0], [0.85, 0, 0], [-0.85, 0, 0], [0, 2.0, 0]], np.float32)
        r = np.array([[0.15, 0.1, 0.1]] * 2 + [[0.2, 0.1, 0.1]] * 2 + [[0.1, 0.1, 0.1]], np.float32)
        q = np.tile(identity, (5, 1)).astype(np.float32)
        shape = np.ones((5, 2), np.float32)
        dx = 0.05
        gap = np.array([[x, 0.0, 0.0] for x in np.linspace(0.52, 0.63, 12)], np.float32)
        before = dz.union_inside(gap, (c, r, q, shape))
        self.assertFalse(before.any())
        (c2, r2, q2, s2), problems = dzs.stitch_seams(
            (c, r, q, shape), zones, v, f, dx, sdf, steps=300, device="cpu",
            n_surface=4000, n_volume=2000)
        self.assertEqual(len(problems), 1, "mirrored seam is solved once")
        self.assertEqual(len(problems[0].mirrors), 1)
        after = dz.union_inside(gap, (c2, r2, q2, s2))
        self.assertGreater(float(after.mean()), 0.9)
        mirrored = dz.union_inside(gap * np.array([-1, 1, 1], np.float32), (c2, r2, q2, s2))
        self.assertEqual(after.tolist(), mirrored.tolist())
        np.testing.assert_allclose(c2[1], c2[0] * np.array([-1, 1, 1]), atol=1e-6)
        np.testing.assert_allclose(r2[1], r2[0], atol=1e-6)
        # far and zone-core primitives untouched; trust regions respected
        for i in (2, 3, 4):
            np.testing.assert_array_equal(c2[i], c[i])
            np.testing.assert_array_equal(r2[i], r[i])
        self.assertTrue(np.all(np.linalg.norm(c2 - c, axis=1) <= dx * (1 + 1e-4)))
        ratio = r2 / r
        self.assertTrue(np.all((ratio <= 1.5 + 1e-4) & (ratio >= 1 / 1.5 - 1e-4)))
        np.testing.assert_array_equal(s2, shape)

    def test_seam_refit_in_a_rotated_pose(self):
        """Posed mesh + zone frames: same seams, no mirror folding, gap closed."""
        import detail_zone_stitch as dzs
        v, f, sdf, zones = self._two_rods()
        angle = 0.6
        rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        shift = np.array([0.2, -0.1, 0.3])
        posed_v = (v @ rot.T + shift).astype(np.float32)
        frame = np.eye(4)
        frame[:3, :3] = rot.T
        frame[:3, 3] = -rot.T @ shift                       # posed world -> rest (box) frame

        def posed_sdf(points):
            p = np.asarray(points, np.float64).reshape(-1, 3)
            return sdf((p - shift) @ rot)
        c = np.array([[0.35, 0, 0], [-0.35, 0, 0], [0.85, 0, 0], [-0.85, 0, 0]], np.float32) @ rot.T + shift
        r = np.array([[0.15, 0.1, 0.1]] * 2 + [[0.2, 0.1, 0.1]] * 2, np.float32)
        qz = np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)], np.float32)
        q = np.tile(qz, (4, 1))
        params = (c.astype(np.float32), r, q, None)
        problems = dzs.prepare(params, zones, posed_v, f, 0.05, posed_sdf,
                               frames={0: frame, 1: frame}, mirror=False,
                               n_surface=4000, n_volume=2000)
        self.assertEqual(len(problems), 2)
        self.assertTrue(all(not p.mirrors for p in problems))
        c2, r2, q2, _ = dzs.solve(params, problems, 0.05, steps=300, device="cpu")
        gap = np.array([[x, 0.0, 0.0] for x in np.linspace(0.52, 0.63, 12)]) @ rot.T + shift
        self.assertFalse(dz.union_inside(gap, params).any())
        self.assertGreater(float(dz.union_inside(gap, (c2, r2, q2, None)).mean()), 0.9)

    def test_batched_seams_match_solving_them_one_by_one(self):
        """Independent seams share one Adam loop; results equal the sequence."""
        import detail_zone_stitch as dzs
        v, f, sdf, zones = self._two_rods()
        c = np.array([[0.35, 0, 0], [-0.35, 0, 0], [0.85, 0, 0], [-0.85, 0, 0]], np.float32)
        r = np.array([[0.15, 0.1, 0.1]] * 2 + [[0.2, 0.1, 0.1]] * 2, np.float32)
        q = np.tile([0.0, 0.0, 0.0, 1.0], (4, 1)).astype(np.float32)
        params = (c, r, q, None)
        problems = dzs.prepare(params, zones, v, f, 0.05, sdf, mirror=False,
                               n_surface=3000, n_volume=1500)
        self.assertEqual(len(problems), 2)
        self.assertTrue(dzs._can_batch(problems))
        together = dzs.solve(params, problems, 0.05, steps=60, device="cpu")
        one = dzs.solve(params, problems[:1], 0.05, steps=60, device="cpu")
        both = dzs.solve((one[0], one[1], one[2], None), problems[1:], 0.05, steps=60, device="cpu")
        for a, b in zip(together[:3], both[:3]):
            np.testing.assert_allclose(a, b, atol=2e-5)
        self.assertFalse(np.allclose(together[0], c))           # it did move something

    def test_overlapping_seams_fall_back_to_the_sequence(self):
        import detail_zone_stitch as dzs
        shared = dzs.SeamProblem(zone=0, train=np.array([0, 1]), context=np.array([], int),
                                 points=np.zeros((1, 3), np.float32), targets=np.zeros(1, np.float32),
                                 window=None)
        other = dzs.SeamProblem(zone=1, train=np.array([1, 2]), context=np.array([], int),
                                points=np.zeros((1, 3), np.float32), targets=np.zeros(1, np.float32),
                                window=None)
        self.assertFalse(dzs._can_batch([shared, other]))
        reads = dzs.SeamProblem(zone=1, train=np.array([3]), context=np.array([0]),
                                points=np.zeros((1, 3), np.float32), targets=np.zeros(1, np.float32),
                                window=None)
        self.assertFalse(dzs._can_batch([shared, reads]))

    @staticmethod
    def _seam(dzs, zone, train, context=(), mirrors=()):
        return dzs.SeamProblem(zone=zone, train=np.array(train, int), context=np.array(context, int),
                               points=np.zeros((1, 3), np.float32), targets=np.zeros(1, np.float32),
                               window=None, mirrors=list(mirrors))

    def test_conflicting_seams_keep_their_order_in_groups(self):
        """Seams go one group after the last earlier seam they conflict with."""
        import detail_zone_stitch as dzs
        a = self._seam(dzs, 0, [0, 1])
        b = self._seam(dzs, 1, [2], context=[0])        # reads a's primitive
        c = self._seam(dzs, 2, [5])                     # independent
        d = self._seam(dzs, 3, [6], context=[2])        # reads b's primitive
        groups = dzs._seam_groups([a, b, c, d])
        self.assertEqual([[p.zone for p in g] for g in groups], [[0, 2], [1], [3]])
        self.assertEqual(dzs._seam_groups([]), [])
        self.assertEqual([[p.zone for p in g] for g in dzs._seam_groups([a, c])], [[0, 2]])

    def test_mirror_copies_count_as_written(self):
        import detail_zone_stitch as dzs
        source = self._seam(dzs, 0, [0], mirrors=[(np.array([7]), 0, 0.0)])
        reader = self._seam(dzs, 1, [3], context=[7])
        self.assertTrue(dzs._seams_conflict(source, reader))
        self.assertFalse(dzs._can_batch([source, reader]))
        self.assertEqual(len(dzs._seam_groups([source, reader])), 2)

    def test_grouped_seams_match_solving_them_one_by_one(self):
        """Two batched seams plus one that reads the first: same as the sequence."""
        import detail_zone_stitch as dzs
        rng = np.random.default_rng(3)
        c = np.array([[0.0, 0, 0], [0.3, 0, 0], [3.0, 0, 0]], np.float32)
        r = np.full((3, 3), 0.1, np.float32)
        q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)).astype(np.float32)

        def seam(zone, i, context=()):
            pts = (c[i] + rng.uniform(-0.25, 0.25, size=(400, 3))).astype(np.float32)
            targets = (np.linalg.norm(pts - c[i], axis=1) - 0.13).astype(np.float32)
            return dzs.SeamProblem(zone=zone, train=np.array([i]), context=np.array(context, int),
                                   points=pts, targets=targets, window=None)
        first, reads_first, far = seam(0, 0), seam(1, 1, context=[0]), seam(2, 2)
        problems = [first, reads_first, far]
        self.assertEqual([[p.zone for p in g] for g in dzs._seam_groups(problems)], [[0, 2], [1]])
        ticks = []
        grouped = dzs.solve((c, r, q, None), problems, 0.05, steps=50, device="cpu",
                            progress=lambda done, total: ticks.append((done, total)))
        state = (c, r, q, None)
        for problem in problems:
            state = dzs.solve(state, [problem], 0.05, steps=50, device="cpu")
        for a, b in zip(grouped[:3], state[:3]):
            np.testing.assert_allclose(a, b, atol=2e-5)
        self.assertFalse(np.allclose(grouped[1], r))            # radii grew towards 0.13
        self.assertEqual(ticks[-1], (150, 150))
        self.assertEqual([d for d, _ in ticks], sorted(d for d, _ in ticks))

    def test_seam_refit_stops_on_request(self):
        import detail_zone_stitch as dzs
        v, f, sdf, zones = self._two_rods()
        params = (np.array([[0.35, 0, 0], [0.85, 0, 0]], np.float32),
                  np.array([[0.15, 0.1, 0.1], [0.2, 0.1, 0.1]], np.float32),
                  np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32), None)
        problems = dzs.prepare(params, zones[:1], v, f, 0.05, sdf, n_surface=1000, n_volume=500)
        out = dzs.solve(params, problems, 0.05, steps=50, device="cpu", should_stop=lambda: True)
        np.testing.assert_array_equal(out[0], params[0])
        self.assertIsNone(out[3])


class DummyZone(dz.DetailZone):
    def __init__(self):
        super().__init__(index=0, lo=np.full(3, -1.0), hi=np.full(3, 1.0),
                         core_lo=np.full(3, -0.5), core_hi=np.full(3, 0.5),
                         vertex_indices=np.arange(1), area=1.0, median_diameter=0.1)


class ConnectivityTest(unittest.TestCase):
    def test_components(self):
        labels = dz.connected_components(6, np.array([[0, 1], [1, 2], [4, 5]]))
        self.assertEqual(len(set(labels[[0, 1, 2]])), 1)
        self.assertEqual(len(set(labels[[4, 5]])), 1)
        self.assertNotEqual(labels[0], labels[4])
        self.assertNotIn(labels[3], (labels[0], labels[4]))


if __name__ == "__main__":
    unittest.main()
