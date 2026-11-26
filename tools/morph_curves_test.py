"""Captured curve values, selection, and real workspace integration."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PySide6 import QtWidgets

import app_settings
import morph_function
from main_window import MainWindow
from morph_curve_data import build_morph_curve_series, fit_metrics, relative_rotation_degrees
from morph_curve_panel import MorphCurvePanel, PARAMETERS
from morph_function import JointFunctionModel
from native_morph_io import save_native_morph_fit
from skeleton import Pose
from tools.joint_function_preview_test import ANGLES, polynomial_library, target
from tools.native_pose_ui_test import make_rig, make_library


class MorphCurvesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.rig = make_rig()
        self.library = make_library(self.rig)
        self.panel = MorphCurvePanel()

    def tearDown(self):
        self.panel.close()
        self.panel.deleteLater()
        self.app.processEvents()

    def series(self):
        return build_morph_curve_series(self.rig.skeleton, self.library, 1, 0)

    def test_values_are_captured_fit_parameters_relative_to_base(self):
        series = self.series()
        np.testing.assert_allclose(series.angles("z"), [0, 60], atol=1e-5)
        self.assertEqual(series.resolved_axis(), "z")
        np.testing.assert_allclose(series.values("scale"), [[1, 1, 1], [1.4, .8, 1.1]], rtol=1e-6)
        np.testing.assert_allclose(series.values("position_delta"), [[0, 0, 0], [.025, .01, 0]], atol=1e-7)
        np.testing.assert_allclose(series.values("radii")[1], self.library.base.local_radii[0] * [1.4, .8, 1.1], rtol=1e-6)
        np.testing.assert_allclose(series.values("exponents"), [[.8, 1.1], [.88, .99]], rtol=1e-6)
        np.testing.assert_allclose(series.values("rotation")[1], [0, 0, np.degrees(2 * np.arcsin(.1))], atol=1e-5)

    def test_signed_rotation_vectors_match_unity_and_ignore_quaternion_sign(self):
        identity = [0, 0, 0, 1]
        q = np.array([0, 0, np.sin(np.radians(-20) / 2), np.cos(np.radians(-20) / 2)])
        np.testing.assert_allclose(relative_rotation_degrees(identity, q), [0, 0, -20], atol=1e-8)
        np.testing.assert_allclose(relative_rotation_degrees(identity, -q), [0, 0, -20], atol=1e-8)
        for q in ([0, 0, 1, 0], [0, 0, -1, 0]):
            np.testing.assert_allclose(relative_rotation_degrees(identity, q), [0, 0, 180], atol=1e-8)

    def test_joint_angle_uses_captured_base_pose(self):
        self.library.base_pose = self.rig.poses[1]  # -20 degrees
        np.testing.assert_allclose(self.series().angles("z"), [0, 80], atol=1e-5)

    def test_missing_and_invalid_samples_are_skipped_without_inventing_values(self):
        no_pose = copy.deepcopy(self.library.keys[0])
        no_pose.pose = None
        missing = copy.deepcopy(self.library.keys[0])
        missing.delta_centers = np.empty((0, 3))
        invalid = copy.deepcopy(self.library.keys[0])
        invalid.delta_log_radii[0, 0] = np.nan
        self.library.keys.extend([no_pose, missing, invalid])
        series = self.series()
        self.assertEqual(len(series.samples), 2)
        self.assertEqual((series.missing_pose, series.missing_parameters, series.invalid_values), (1, 1, 1))

    def test_equal_angles_keep_distinct_pose_values(self):
        other = copy.deepcopy(self.library.keys[0])
        other.name = "same joint angle with another compound pose"
        other.delta_log_radii[0, 0] = np.log(2)
        self.library.keys.append(other)
        series = self.series()
        np.testing.assert_allclose(series.angles("z"), [0, 60, 60], atol=1e-5)
        np.testing.assert_allclose(series.values("scale")[:, 0], [1, 1.4, 2], rtol=1e-6)

    def test_exponents_are_bounded_and_ellipsoids_remain_one(self):
        self.library.keys[0].delta_log_shape_exponents[0] = [1000, -1000]
        np.testing.assert_allclose(self.series().values("exponents")[1], [2, .1])
        self.library.base.primitive_type = "ellipsoid"
        np.testing.assert_array_equal(self.series().values("exponents"), np.ones((2, 2)))

    def test_plot_and_table_follow_joint_primitive_axis_and_parameter(self):
        self.panel.set_source(self.rig, self.library)
        self.assertEqual(self.panel._joint.currentData(), 1)
        self.assertEqual(self.panel._primitive.currentData(), 0)
        self.assertEqual(self.panel._table.rowCount(), 2)
        self.assertEqual(len(self.panel._curves), 2)
        np.testing.assert_allclose(self.panel._curves[0].getData()[0], [0, 60], atol=1e-5)
        self.panel._parameter.setCurrentIndex(self.panel._parameter.findData("scale"))
        self.assertEqual(len(self.panel._curves), 3)
        np.testing.assert_allclose(self.panel._curves[0].getData()[1], [1, 1.4], rtol=1e-6)
        self.panel._axis.setCurrentIndex(self.panel._axis.findData("x"))
        np.testing.assert_array_equal(self.panel._curves[0].getData()[0], [0, 0])
        self.panel._connect.setChecked(True)
        self.assertIsNotNone(self.panel._curves[0].opts["pen"])

    def test_primitive_filter_can_compare_other_joints(self):
        self.panel.set_source(self.rig, self.library)
        self.panel._joint.setCurrentIndex(self.panel._joint.findData(0))
        self.assertEqual(self.panel._primitive.count(), 0)
        self.assertEqual(self.panel._table.rowCount(), 0)
        self.panel._all_primitives.setChecked(True)
        self.assertEqual(self.panel._primitive.currentData(), 0)
        self.assertEqual(self.panel._table.rowCount(), 2)
        np.testing.assert_array_equal(self.panel._curves[0].getData()[0], [0, 0])

    def test_visible_plot_paints_after_changing_parameters_and_connecting_samples(self):
        self.panel.set_source(self.rig, self.library)
        self.panel.resize(660, 730)
        self.panel.show()
        self.app.processEvents()
        for _label, parameter, _units, _channels in PARAMETERS:
            self.panel._parameter.setCurrentIndex(self.panel._parameter.findData(parameter))
            self.panel._connect.setChecked(True)
            self.panel._table.selectRow(1)
            self.app.processEvents()
            self.assertFalse(self.panel.grab().isNull())

    def test_inspection_does_not_edit_poses_or_fitted_parameters(self):
        expected = copy.deepcopy(self.library)
        native_pose = self.rig.poses[1].bone_locals[1].copy()
        self.panel.set_source(self.rig, self.library)
        for _label, parameter, _units, _channels in PARAMETERS:
            self.panel._parameter.setCurrentIndex(self.panel._parameter.findData(parameter))
            self.panel._table.selectRow(1)
            self.assertIn("sixty degree support", self.panel._detail.text())
            self.assertTrue(self.panel._selection.isVisible())
        np.testing.assert_array_equal(self.library.base.local_centers, expected.base.local_centers)
        np.testing.assert_array_equal(self.library.keys[0].delta_rotations, expected.keys[0].delta_rotations)
        np.testing.assert_array_equal(self.rig.poses[1].bone_locals[1], native_pose)
        self.assertEqual(self.library.to_json(self.rig.skeleton), expected.to_json(self.rig.skeleton))

    def test_replacement_and_unload_clear_stale_curves(self):
        self.panel.set_source(self.rig, self.library)
        replacement = copy.deepcopy(self.library)
        replacement.keys.clear()
        self.panel.set_source(self.rig, replacement)
        self.assertEqual(self.panel._table.rowCount(), 1)
        self.panel.set_source(None, None)
        self.assertEqual(self.panel._table.rowCount(), 0)
        self.assertEqual(self.panel._primitive.count(), 0)
        self.assertFalse(self.panel._parameter.isEnabled())
        self.assertIn("Load a rigged model", self.panel._status.text())

    def test_too_few_keys_explain_the_missing_function(self):
        self.panel.set_source(self.rig, self.library)
        self.assertIsNone(self.panel._check)
        self.assertFalse(self.panel._metrics.isVisibleTo(self.panel))
        self.assertIn("at least 5 fitted pose keys (this fit has 1)", self.panel._function_info.text())
        self.assertEqual(self.panel._table.columnCount(), 2 + 2)

    def test_real_main_window_publishes_completed_library_in_new_dock(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(app_settings, "load", return_value=app_settings.defaults()), \
                mock.patch.object(app_settings, "load_panel", return_value={}), \
                mock.patch.object(app_settings, "save_panel"), \
                mock.patch.object(MainWindow, "_restore_workspace_layout", new=lambda self: False), \
                mock.patch.object(MainWindow, "_save_workspace_layout", new=lambda self: None), \
                mock.patch("main_window.default_morph_fit_path",
                    side_effect=lambda name: Path(tmp) / "auto_morph_fit.json"):
            window = MainWindow(mesh_dir=Path(tmp))
            try:
                window._suppress_pose_sdf_recompute = True
                window._rig_panel.setChecked(True)
                window._rig_panel.set_rigged_mesh(self.rig)
                window._rig_panel.set_bone_local(self.library.base)
                window._pose_corrective_worker = SimpleNamespace(result=self.library)
                window._on_pose_corrective_worker_finished()
                self.assertIs(window._morph_curves._library, self.library)
                self.assertEqual(window._morph_curves._table.rowCount(), 2)
                dock = window._dock_widgets["morph_curves"]
                self.assertEqual(dock.windowTitle(), "Morph Curves")
                self.assertIn(dock, window.tabifiedDockWidgets(window._dock_widgets["dashboard"]))
                action = next(a for a in window._view_menu.actions() if a.text() == "Morph Curves")
                dock.close()
                action.trigger()
                self.assertFalse(dock.isHidden())
                path = Path(tmp) / "morph.json"
                save_native_morph_fit(self.library, self.rig, path)
                with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "JSON")):
                    window._on_load_morph_fit()
                self.assertIs(window._morph_curves._library, window._pose_correctives)
                self.assertIsNot(window._morph_curves._library, self.library)
                self.assertEqual(window._morph_curves._table.rowCount(), 2)
                window._rig_panel.setChecked(False)
                window._set_base_mesh(np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32), np.empty((0, 3), dtype=np.int32))
                self.assertEqual(window._morph_curves._table.rowCount(), 0)
            finally:
                window._panel_save_timer.stop()
                window.close()
                window.deleteLater()
                self.app.processEvents()


class FunctionCurveTest(unittest.TestCase):
    """The fitted joint function, its fit quality and their explanations."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.rig = make_rig()
        self.library = polynomial_library(self.rig)
        self.model = JointFunctionModel(self.rig.skeleton, self.library)
        self.panel = MorphCurvePanel()

    def tearDown(self):
        self.panel.close()
        self.panel.deleteLater()
        self.app.processEvents()

    def show(self, parameter):
        self.panel.set_source(self.rig, self.library, self.model)
        self.panel._parameter.setCurrentIndex(self.panel._parameter.findData(parameter))

    def test_closed_form_held_out_equals_refitting_without_each_sample(self):
        rng = np.random.default_rng(3)
        features, targets = rng.normal(size=(12, 5)), rng.normal(size=(12, 2))
        lam = 1e-2
        with mock.patch.object(morph_function, "_LAMBDAS", np.array([lam])):
            _weights, _error, held_out = morph_function._ridge_loo(features, targets)
        scale = np.sqrt(np.mean(features ** 2) + 1e-12)
        scaled = features / scale
        for k in range(len(features)):
            keep = np.arange(len(features)) != k
            weights = np.linalg.solve(scaled[keep].T @ scaled[keep] + lam * len(features) * np.eye(5),
                                      scaled[keep].T @ targets[keep])
            np.testing.assert_allclose(held_out[k], scaled[k] @ weights, rtol=1e-9, atol=1e-12)

    def test_fit_metrics_score_perfect_mean_and_constant_channels(self):
        targets = np.array([[0., 5.], [1., 5.], [2., 5.], [3., 5.]])
        mean = np.repeat(targets.mean(axis=0, keepdims=True), 4, axis=0)
        perfect = fit_metrics(targets, targets, targets)
        self.assertAlmostEqual(perfect.r2[0], 1.0)
        self.assertTrue(np.isnan(perfect.r2[1]))                     # a constant channel has no R²
        self.assertAlmostEqual(fit_metrics(targets, mean, mean).held_out_r2[0], 0.0)
        shifted = fit_metrics(targets, targets, targets + [[0, 0], [0, 0], [-2, 0], [0, 0]])
        self.assertAlmostEqual(shifted.max_error[0], 2.0)
        self.assertEqual(shifted.worst[0], 2)
        self.assertAlmostEqual(shifted.held_out_rmse[0], 1.0)

    def test_dashed_slice_is_the_joint_function_along_the_hinge(self):
        self.show("scale")
        self.assertEqual(self.panel._series.resolved_axis(), "z")
        slice_x = self.panel._function_items[0]
        theta, values = slice_x.getData()
        inside = (theta > -45) & (theta < 80)
        np.testing.assert_allclose(values[inside], np.exp([target(a) for a in theta[inside]]), atol=3e-3)
        rings_x = self.panel._function_items[1]
        angles, fitted = rings_x.getData()
        np.testing.assert_allclose(angles, sorted((0, *ANGLES)), atol=1e-4)
        np.testing.assert_allclose(fitted, np.exp([target(a) for a in angles]), atol=3e-3)
        self.assertAlmostEqual(fitted[np.argmin(np.abs(angles))], 1.0)          # base pose reproduced exactly

    def test_metrics_report_fit_quality_with_explanations(self):
        self.show("scale")
        cells = self.panel._metric_labels
        self.assertTrue(self.panel._metrics.isVisibleTo(self.panel))
        self.assertGreater(float(cells[0][1].text()), .99)                       # fit R² of X
        self.assertGreater(float(cells[0][2].text()), .95)                       # held-out R² of X
        self.assertEqual(cells[2][1].text(), "–")                                # Z never changes
        self.assertIn("undefined", cells[2][1].toolTip())
        self.assertIn("leave-one-out", cells[0][2].toolTip())
        self.assertIn("hinge", cells[0][4].toolTip())                            # names the worst pose
        headers = [self.panel._metrics.layout().itemAtPosition(0, c).widget() for c in range(1, 5)]
        self.assertTrue(all(h.toolTip() for h in headers))
        self.assertIn("Joint function inputs:", self.panel._function_info.text())
        self.assertEqual(self.panel._table.columnCount(), 2 + 3 + 3)
        self.assertTrue(self.panel._table.horizontalHeaderItem(5).toolTip())

    def test_rotation_metrics_use_degrees_and_selection_lists_function_values(self):
        self.show("rotation")
        self.assertTrue(self.panel._metric_labels[2][3].text().endswith("°"))
        self.panel._table.selectRow(5)                                           # row 3 is the base pose
        self.assertIn("Function at this pose:", self.panel._detail.text())
        self.assertIn("Held-out", self.panel._detail.text())

    def test_unsigned_axis_and_other_joints_explain_missing_or_flat_slices(self):
        self.show("scale")
        self.panel._axis.setCurrentIndex(self.panel._axis.findData("total"))
        self.assertIn("needs a signed axis", self.panel._function_info.text())
        self.assertTrue(self.panel._metrics.isVisibleTo(self.panel))
        self.panel._all_primitives.setChecked(True)
        self.panel._joint.setCurrentIndex(self.panel._joint.findData(0))
        self.panel._axis.setCurrentIndex(self.panel._axis.findData("x"))
        self.assertIn("not an input", self.panel._function_info.text())

    def test_hiding_the_function_removes_its_items_and_metrics(self):
        self.show("scale")
        self.panel._show_function.setChecked(False)
        self.assertEqual(self.panel._function_items, [])
        self.assertFalse(self.panel._metrics.isVisibleTo(self.panel))
        self.assertEqual(self.panel._table.columnCount(), 2 + 3)

    def test_a_model_of_another_library_is_ignored(self):
        self.panel.set_source(self.rig, copy.deepcopy(self.library), self.model)
        self.assertIsNone(self.panel._function)

    def test_main_window_passes_its_joint_function(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(app_settings, "load", return_value=app_settings.defaults()), \
                mock.patch.object(app_settings, "load_panel", return_value={}), \
                mock.patch.object(app_settings, "save_panel"), \
                mock.patch.object(MainWindow, "_restore_workspace_layout", new=lambda self: False), \
                mock.patch.object(MainWindow, "_save_workspace_layout", new=lambda self: None), \
                mock.patch("main_window.default_morph_fit_path",
                    side_effect=lambda name: Path(tmp) / "auto_morph_fit.json"):
            window = MainWindow(mesh_dir=Path(tmp))
            try:
                window._suppress_pose_sdf_recompute = True
                window._rig_panel.setChecked(True)
                window._rig_panel.set_rigged_mesh(self.rig)
                window._rig_panel.set_bone_local(self.library.base)
                window._pose_corrective_worker = SimpleNamespace(result=self.library)
                window._on_pose_corrective_worker_finished()
                MainWindow._sync_morph_curves(window)
                curves = window._morph_curves
                self.assertIsInstance(curves._function, JointFunctionModel)
                self.assertIs(curves._function, MainWindow._joint_function_for(window, self.library))
                self.assertIsNotNone(curves._check)
            finally:
                window._panel_save_timer.stop()
                window.close()
                window.deleteLater()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
