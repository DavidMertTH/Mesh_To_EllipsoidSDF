"""Primitive click selection: ray picking, outline, bone highlight and info panel."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import primitive_gpu
from primitive_view import (
    edge_faces, pick_primitive, pixel_ray, primitive_volume, project_points,
    silhouette_edges, view_projection,
)
from viewer3d import SceneViewer3D, _UNIT_FACES, _UNIT_VERTS

IDENTITY_Q = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)


def instances(centers, radii, eps=None, bend=None, rotations=None):
    centers = np.asarray(centers, np.float32).reshape(-1, 3)
    rotations = np.repeat(IDENTITY_Q, len(centers), 0) if rotations is None else rotations
    return primitive_gpu.instance_data(centers, radii, rotations, None,
                                       default_color=np.ones(4), eps=eps, bend=bend)


class PrimitiveGeometryTest(unittest.TestCase):
    def test_icosphere_edges_have_two_faces(self):
        edges, adjacent = edge_faces(_UNIT_FACES)
        self.assertEqual(len(edges), len(_UNIT_FACES) * 3 // 2)
        self.assertTrue(np.all(adjacent[:, 0] != adjacent[:, 1]))
        with self.assertRaises(ValueError):
            edge_faces(_UNIT_FACES[:-1])          # open mesh

    def test_pixel_ray_passes_through_projected_point(self):
        perspective = QtGui.QMatrix4x4()
        perspective.perspective(60.0, 4.0 / 3.0, 0.1, 100.0)
        look = QtGui.QMatrix4x4()
        look.lookAt(QtGui.QVector3D(2, -3, 1.5), QtGui.QVector3D(0, 0, 0), QtGui.QVector3D(0, 0, 1))
        matrix = np.asarray((perspective * look).data(), np.float64).reshape(4, 4).T
        point = np.array([0.3, -0.2, 0.4])
        pixel, front = project_points(point[None], matrix, 800, 600)
        self.assertTrue(front[0])
        origin, direction = pixel_ray(matrix, *pixel[0], 800, 600)
        offset = point - origin
        miss = offset - direction * float(offset @ direction)
        self.assertLess(float(np.linalg.norm(miss)), 1e-6)

    def test_nearest_hit_wins_and_misses_return_none(self):
        population = instances([[0, 0, 0], [0, 0, 3], [5, 0, 0]], [[1, 1, 1], [0.5, 0.5, 0.5], [1, 1, 1]])
        origin, down = np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0])
        index, distance = pick_primitive(origin, down, population, _UNIT_VERTS, _UNIT_FACES)
        self.assertEqual(index, 1)                # the upper, closer sphere
        self.assertAlmostEqual(distance, 6.5, delta=0.02)
        self.assertIsNone(pick_primitive(np.array([2.5, 0, 10.0]), down, population,
                                         _UNIT_VERTS, _UNIT_FACES))
        self.assertIsNone(pick_primitive(origin, down, population[:0], _UNIT_VERTS, _UNIT_FACES))

    def test_picks_the_drawn_superquadric_bend_and_capsule_surface(self):
        down = np.array([0.0, 0.0, -1.0])
        corner = np.array([0.93, 0.93, 10.0])     # outside the ellipsoid, inside the box
        box = instances([[0, 0, 0]], [[1, 1, 1]], eps=[[0.1, 0.1]])
        sphere = instances([[0, 0, 0]], [[1, 1, 1]])
        self.assertEqual(pick_primitive(corner, down, box, _UNIT_VERTS, _UNIT_FACES)[0], 0)
        self.assertIsNone(pick_primitive(corner, down, sphere, _UNIT_VERTS, _UNIT_FACES))

        # A bent primitive's tip at z = 0.97 is moved by k z^2 / 2 = 0.94 in x.
        bent = instances([[0, 0, 0]], [[0.2, 0.2, 1.0]], bend=[[2.0, 0.0]])
        across = np.array([0.0, -1.0, 0.0])
        tip_ray = np.array([0.94, 5.0, 0.97])
        self.assertEqual(pick_primitive(tip_ray, across, bent, _UNIT_VERTS, _UNIT_FACES)[0], 0)
        self.assertIsNone(pick_primitive(tip_ray, across,
                                         instances([[0, 0, 0]], [[0.2, 0.2, 1.0]]),
                                         _UNIT_VERTS, _UNIT_FACES))

        side = np.array([-1.0, 0.0, 0.0])
        capsule = instances([[0, 0, 0]], [[0.3, 0.3, 1.0]])
        hit = pick_primitive(np.array([5.0, 0.0, 0.9]), side, capsule, _UNIT_VERTS,
                             _UNIT_FACES, capsule=True)
        self.assertEqual(hit[0], 0)
        self.assertAlmostEqual(hit[1], 4.7, delta=0.02)

    def test_volume_formulas(self):
        self.assertAlmostEqual(primitive_volume([1, 2, 3]), 4 / 3 * math.pi * 6, places=6)
        self.assertAlmostEqual(primitive_volume([1, 1, 1], [0.02, 0.02]), 8.0, delta=0.1)
        self.assertAlmostEqual(primitive_volume([0.5, 0.5, 2.0], capsule=True),
                               math.pi * 0.25 * 4 + 4 / 3 * math.pi * 0.125, places=6)

    def test_silhouette_is_a_closed_contour_at_the_rim(self):
        edges, adjacent = edge_faces(_UNIT_FACES)
        population = instances([[0, 0, 0]], [[0.5, 0.5, 0.5]])
        points, _normals = primitive_gpu.surface_reference(_UNIT_VERTS, population)
        ortho = np.eye(4)                          # look down -z, NDC = xy
        pixels, front = project_points(points[0], ortho, 400, 400)
        segments = silhouette_edges(pixels, front, _UNIT_FACES, edges, adjacent)
        self.assertGreater(len(segments), 20)
        rim = np.linalg.norm(segments.reshape(-1, 2) - [200, 200], axis=1)
        np.testing.assert_allclose(rim, 100.0, atol=4.0)
        # Every contour vertex joins exactly two contour edges (closed loop).
        _unique, counts = np.unique(segments.reshape(-1, 2).round(6), axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))


class PrimitiveSelectionUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.viewer = SceneViewer3D()
        self.view = self.viewer.widget
        self.view.resize(800, 600)
        self.view.setCameraPosition(distance=4, elevation=15, azimuth=45)
        self.centers = np.array([[0, 0, 0], [0.9, 0, 0], [-0.9, 0, 0]], np.float32)
        self.radii = np.array([[0.3, 0.25, 0.4], [0.2, 0.2, 0.2], [0.2, 0.3, 0.2]], np.float32)
        self.viewer.show_ellipsoids_fast(self.centers, self.radii, np.repeat(IDENTITY_Q, 3, 0))
        self.viewer.show_bones(np.array([[0, 0, 0.6], [0, 0, 1.2], [0.8, 0, 0.6]], np.float32),
                               np.array([-1, 0, 0]), joint_names=["Spine", "Neck", "Shoulder"])
        self.viewer._on_visibility_changed("joints", False)
        self.requests = []

        def provider(index, count):
            self.requests.append((index, count))
            return {"bone_index": 0, "bone_name": "Spine", "parent_name": None,
                    "attachments": [("Spine", 0.75), ("Neck", 0.25)],
                    "bone_primitive_count": 3, "bone_primitive_rank": index,
                    "local_center": self.centers[index] - [0, 0, 0.6]}

        self.viewer.set_primitive_info_provider(provider)
        self.view.show()
        self.app.processEvents()
        self.selected = []
        self.viewer.connect_primitive_selected(self.selected.append)

    def tearDown(self):
        self.view.close()
        self.view.deleteLater()
        self.app.processEvents()

    def pixel(self, point):
        pixels, _front = project_points(np.asarray(point, float)[None],
                                        view_projection(self.view), 800, 600)
        return QtCore.QPointF(*map(float, pixels[0]))

    def mouse(self, kind, point, button=QtCore.Qt.NoButton, buttons=QtCore.Qt.NoButton):
        event = QtGui.QMouseEvent(kind, point, point, button, buttons, QtCore.Qt.NoModifier)
        self.app.sendEvent(self.view, event)

    def click(self, point):
        self.mouse(QtCore.QEvent.MouseButtonPress, point, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
        self.mouse(QtCore.QEvent.MouseButtonRelease, point, QtCore.Qt.LeftButton)

    def test_click_selects_outlines_and_describes_the_bone(self):
        self.click(self.pixel(self.centers[1]))
        self.assertEqual(self.viewer.selected_primitive(), 1)
        self.assertEqual(self.selected, [1])
        panel = self.viewer._primitive_info
        self.assertTrue(panel.isVisible())
        rows = panel.section_rows()
        self.assertEqual(rows["Bone"]["Bone"], "Spine  (#0)")
        self.assertEqual(rows["Bone"]["Weights"], "Spine 75 %  ·  Neck 25 %")
        self.assertEqual(rows["Bone"]["Primitives"], "2 of 3 on this bone")
        self.assertAlmostEqual(float(rows["Bone"]["Joint distance"]),
                               float(np.linalg.norm(self.centers[1] - [0, 0, 0.6])), places=3)
        self.assertEqual(rows["Geometry"]["Semi-axes"], "0.2, 0.2, 0.2")
        self.assertIn("Sphere #1", panel._title.text())
        self.assertGreater(len(self.viewer._selection.outline_segments()), 20)
        # Bone highlight: joint "Spine" with its two children.
        np.testing.assert_allclose(self.viewer._selection._bone_joint, [0, 0, 0.6])
        self.assertEqual(len(self.viewer._selection._bone_children), 2)
        # Panel clicks never reach the viewport.
        self.assertTrue(panel.testAttribute(QtCore.Qt.WA_NoMousePropagation))

    def test_drag_orbits_without_selecting_and_empty_click_clears(self):
        start = self.pixel(self.centers[0])
        self.mouse(QtCore.QEvent.MouseButtonPress, start, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton)
        self.mouse(QtCore.QEvent.MouseMove, start + QtCore.QPointF(40, 0),
                   buttons=QtCore.Qt.LeftButton)
        self.mouse(QtCore.QEvent.MouseButtonRelease, start, QtCore.Qt.LeftButton)
        self.assertIsNone(self.viewer.selected_primitive())

        self.click(self.pixel(self.centers[0]))
        self.assertEqual(self.viewer.selected_primitive(), 0)
        self.click(QtCore.QPointF(5, 5))
        self.assertIsNone(self.viewer.selected_primitive())
        self.assertFalse(self.viewer._primitive_info.isVisible())
        self.assertEqual(self.selected, [0, -1])

    def test_escape_population_change_and_hiding_clear_the_selection(self):
        self.viewer.select_primitive(2)
        self.app.sendEvent(self.view, QtGui.QKeyEvent(
            QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier))
        self.assertIsNone(self.viewer.selected_primitive())

        # Same count (pose change): kept and re-described.
        self.viewer.select_primitive(2)
        self.requests.clear()
        self.viewer.show_ellipsoids_fast(self.centers + 0.1, self.radii, np.repeat(IDENTITY_Q, 3, 0))
        self.assertEqual(self.viewer.selected_primitive(), 2)
        self.assertEqual(self.requests, [(2, 3)])
        # Other count (live fit densified): the index no longer names it.
        self.viewer.show_ellipsoids_fast(self.centers[:2], self.radii[:2], np.repeat(IDENTITY_Q, 2, 0))
        self.assertIsNone(self.viewer.selected_primitive())

        self.viewer.select_primitive(0)
        self.viewer._on_visibility_changed("ellipsoids", False)
        self.assertIsNone(self.viewer.selected_primitive())
        self.click(self.pixel(self.centers[0]))
        self.assertIsNone(self.viewer.selected_primitive())

    def test_joint_click_wins_over_the_primitive_behind_it(self):
        self.viewer._on_visibility_changed("joints", True)
        joint = self.pixel([0, 0, 0.6])           # Spine joint, in front of primitive 0
        self.click(joint)
        self.assertIsNone(self.viewer.selected_primitive())
        self.assertEqual(self.viewer._joint_overlay.selected, 0)

    def test_without_rig_the_nearest_joint_is_reported(self):
        self.viewer.set_primitive_info_provider(lambda index, count: {"note": "Not assigned"})
        self.viewer.select_primitive(1)
        rows = self.viewer._primitive_info.section_rows()["Bone"]
        self.assertEqual(rows["Bone"], "Not assigned")
        self.assertTrue(rows["Nearest joint"].startswith("Shoulder"))
        self.assertIsNone(self.viewer._selection._bone_joint)


class MainWindowBoneInfoTest(unittest.TestCase):
    def test_provider_reads_the_rig_layout_and_rejects_other_populations(self):
        from types import SimpleNamespace
        from bone_ellipsoid_mapper import BoneLocalEllipsoids
        from main_window import MainWindow
        from skeleton import Bone

        bones = [Bone("Hips", 0), Bone("Spine", 1, parent_index=0), Bone("Head", 2, parent_index=1)]
        layout = BoneLocalEllipsoids(
            local_centers=np.array([[0, 0, 0], [0, 0.1, 0], [0, 0.2, 0]], np.float32),
            local_radii=np.full((3, 3), 0.1, np.float32),
            local_rotations=np.repeat(IDENTITY_Q, 3, 0),
            bone_assignments=np.array([1, 2, 1], np.int32),
            attachment_joints=np.array([[1, 2], [2, 0], [1, 0]], np.int32),
            attachment_weights=np.array([[0.6, 0.4], [1.0, 0.0], [1.0, 0.0]], np.float32))
        panel = SimpleNamespace(is_active=True, bone_local=layout,
                                rigged_mesh=SimpleNamespace(skeleton=SimpleNamespace(bones=bones)))
        owner = SimpleNamespace(_rig_panel=panel)

        info = MainWindow._primitive_bone_info(owner, 2, 3)
        self.assertEqual((info["bone_index"], info["bone_name"], info["parent_name"]), (1, "Spine", "Hips"))
        self.assertEqual((info["bone_primitive_count"], info["bone_primitive_rank"]), (2, 1))
        self.assertEqual(info["attachments"], [("Spine", 1.0)])
        first = MainWindow._primitive_bone_info(owner, 0, 3)["attachments"]
        self.assertEqual([name for name, _w in first], ["Spine", "Head"])
        np.testing.assert_allclose([w for _n, w in first], [0.6, 0.4], atol=1e-6)
        # A live fit / zone preview with another count is not this layout.
        self.assertNotIn("bone_name", MainWindow._primitive_bone_info(owner, 0, 5))
        panel.is_active = False
        self.assertIsNone(MainWindow._primitive_bone_info(owner, 0, 3))


if __name__ == "__main__":
    unittest.main()
