"""Detail-zone preview: zones listed before the fit, single zones switched off.

Pure part: ``drop_zones`` / ``zone_groups`` and the diameter measure on
coarse meshes.  App part: the rods mesh of ``detail_zone_app_test`` in the
real main window (headless): the preview lists the mirrored rod pair as one
row with its budget, unticking it leaves the rods to the main fit, and the
switch is ignored on another mesh.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

import detail_zones as dz  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _zone(index, lo, hi, mirror_of=None):
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    return dz.DetailZone(index=index, lo=lo - 0.1, hi=hi + 0.1, core_lo=lo, core_hi=hi,
                         vertex_indices=np.arange(3), area=1.0, median_diameter=0.1,
                         mirror_of=mirror_of, mirror_axis=None if mirror_of is None else 0)


class DropZonesTest(unittest.TestCase):
    def setUp(self):
        self.zones = [_zone(0, [0, 0, 0], [1, 1, 1]),            # head (no twin)
                      _zone(1, [2, 0, 0], [3, 1, 1]),            # right hand
                      _zone(2, [-3, 0, 0], [-2, 1, 1], mirror_of=1),
                      _zone(3, [2, -3, 0], [3, -2, 1]),          # right foot
                      _zone(4, [-3, -3, 0], [-2, -2, 1], mirror_of=3)]

    def test_groups_keep_the_source_first(self):
        groups = dz.zone_groups(self.zones)
        self.assertEqual([[z.index for z in g] for g in groups], [[0], [1, 2], [3, 4]])

    def test_a_switched_off_twin_drops_its_pair_and_reindexes(self):
        kept = dz.drop_zones(self.zones, [np.array([-2.5, 0.5, 0.5])])    # the left hand
        self.assertEqual([z.index for z in kept], [0, 1, 2])
        self.assertEqual([z.mirror_of for z in kept], [None, None, 1])
        np.testing.assert_allclose(kept[2].core_lo, [-3, -3, 0])         # the left foot
        self.assertEqual(len(dz.drop_zones(kept, [])), 3)

    def test_core_cutting_through_a_thick_body_is_left_to_the_main_fit(self):
        """A box over a 'face' (thin features, median 0.1) that reaches a ball of radius 1."""
        ball = lambda p: np.linalg.norm(p, axis=1) - 1.0             # noqa: E731
        rod = lambda p: np.linalg.norm(p[:, 1:], axis=1) - 0.05       # noqa: E731
        face = _zone(0, [-0.6, -0.6, 0.4], [0.6, 0.6, 1.1])
        finger = _zone(1, [2.0, -0.05, -0.05], [3.0, 0.05, 0.05])
        dz.core_thickness_ratios([face], ball)
        dz.core_thickness_ratios([finger], rod)
        self.assertGreater(face.core_ratio, 10.0)           # 2 * ~0.6 / 0.1
        self.assertLess(finger.core_ratio, 1.5)             # 2 * 0.05 / 0.1
        keys = dz.thick_core_points([face, finger], 4.0)
        kept = dz.drop_zones([face, finger], keys)
        self.assertEqual(len(kept), 1)
        np.testing.assert_allclose(kept[0].core_lo, [2.0, -0.05, -0.05])
        self.assertEqual(dz.thick_core_points([face, finger], 0.0), [])

    def test_points_outside_every_core_drop_nothing(self):
        self.assertEqual(len(dz.drop_zones(self.zones, [np.array([9.0, 9.0, 9.0])])), 5)


class CoarseDiameterTest(unittest.TestCase):
    def test_coarse_capsule_is_not_measured_as_a_needle(self):
        """8-sided capsules (SMPL-X fingers): the vertex normal leans ~20 deg off the faces.

        Before 2026-12-14 every vertex failed the first inward step and got
        the minimum diameter (0.0003 instead of about 0.09)."""
        from sdf_compute import SdfComputer
        mesh = trimesh.creation.capsule(height=0.6, radius=0.05, count=[8, 8])
        v = np.asarray(mesh.vertices, np.float32)
        f = np.asarray(mesh.faces, np.int64)
        sdf = SdfComputer(winding_sign=True)
        sdf.set_mesh(v, f.astype(np.int32))
        d = dz.exact_vertex_diameters(v, f, lambda p: sdf.query_points(np.ascontiguousarray(p, np.float32)))
        self.assertGreater(float(np.median(d)), 0.07)
        self.assertLess(float(np.median(d)), 0.11)


def _wait(predicate, timeout=240.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not reached")
        APP.processEvents()
        time.sleep(0.01)


class ZonePreviewAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app_settings
        from detail_zone_app_test import _shape_mesh_file
        from main_window import MainWindow
        cls._patches = [
            mock.patch.object(app_settings, "save"),
            mock.patch.object(app_settings, "save_panel"),
            mock.patch.object(MainWindow, "_restore_workspace_state", new=lambda self: False),
            mock.patch.object(MainWindow, "_save_workspace_layout", new=lambda self: None),
        ]
        for patch in cls._patches:
            patch.start()
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        (tmp / "meshes").mkdir()
        cls.mesh_path = _shape_mesh_file(tmp)
        cls.window = MainWindow(mesh_dir=tmp / "meshes")
        w = cls.window
        w._settings = dict(w._settings)
        w._settings.update(detail_zones=True, detail_zone_threshold_vox=4.0,
                           detail_zone_max_grid=160, use_sparse_sdf=True,
                           detail_zone_seams=True, detail_zone_min_primitives=0)
        w._chk_detail_zones.setChecked(True)
        w._spin_num_ellipsoids.setValue(12)
        w._spin_max_ellipsoids.setValue(30)
        w._mesh_sdf_panel.spin_n.setValue(64)
        w._chk_symmetry.setChecked(True)
        w._load_mesh(str(cls.mesh_path))
        _wait(lambda: w._sdf_worker is None and not w._sdf_finalize_active)

    @classmethod
    def tearDownClass(cls):
        cls.window._panel_save_timer.stop()
        cls.window.close()
        for patch in cls._patches:
            patch.stop()
        cls._tmp.cleanup()

    def setUp(self):
        self.window._detail_zone_excluded = []
        self.panel = self.window._zone_preview
        self.panel.button.setChecked(True)

    def tearDown(self):
        self.panel.button.setChecked(False)

    def test_preview_lists_the_mirrored_rods_as_one_fitted_row(self):
        preview = self.panel._preview
        self.assertIsNotNone(preview)
        self.assertEqual(len(preview.groups), 1, preview.message)
        group = preview.groups[0]
        self.assertEqual(len(group.zones), 2)
        self.assertGreater(group.reserve, 0)
        self.assertEqual(self.panel.list.count(), 1)
        self.assertEqual(self.panel.list.item(0).checkState(), QtCore.Qt.Checked)
        viewer = self.window._viewer
        self.assertTrue(viewer._zone_line_items)
        self.assertIsNotNone(viewer._zone_mesh_item)
        self.panel.button.setChecked(False)
        self.assertFalse(viewer._zone_line_items)
        self.assertIsNone(viewer._zone_mesh_item)

    def test_unticked_zone_is_left_to_the_main_fit(self):
        import detail_zone_stage
        from main_window import MainWindow
        w = self.window
        total = MainWindow._primitive_budget(w)
        num, max_count, plan = detail_zone_stage.plan_full_fit(w, *total)
        self.assertIsNotNone(plan)
        self.assertLess(max_count, total[1])

        self.panel.list.item(0).setCheckState(QtCore.Qt.Unchecked)
        APP.processEvents()
        self.assertEqual(len(w._detail_zone_excluded), 2)
        group = self.panel._preview.groups[0]
        self.assertFalse(group.enabled)
        self.assertEqual(group.reserve, 0)
        self.assertTrue(self.panel.reset.isEnabled())
        num, max_count, plan = detail_zone_stage.plan_full_fit(w, *total)
        self.assertIsNone(plan)
        self.assertEqual((num, max_count), total)

        # The switch belongs to this mesh: on another mesh no zone is off.
        w._detail_zone_excluded_mesh = (1, 0.0)
        num, max_count, plan = detail_zone_stage.plan_full_fit(w, *total)
        self.assertIsNotNone(plan)

        self.panel._on_reset()
        self.assertEqual(w._detail_zone_excluded, [])
        self.assertTrue(self.panel._preview.groups[0].enabled)

    def test_starting_a_fit_hides_the_preview(self):
        from main_window import MainWindow
        MainWindow._plan_detail_zones(self.window)
        self.assertFalse(self.panel.active)
        self.assertFalse(self.window._viewer._zone_line_items)

    def test_switching_detail_zones_off_hides_the_panel(self):
        w = self.window
        w._chk_detail_zones.setChecked(False)
        self.assertFalse(self.panel.active)
        self.assertTrue(self.panel.isHidden())
        w._chk_detail_zones.setChecked(True)
        self.assertFalse(self.panel.isHidden())


if __name__ == "__main__":
    unittest.main()
