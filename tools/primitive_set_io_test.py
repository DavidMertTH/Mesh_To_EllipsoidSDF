"""Primitive sets: save/open in the app and the Unity placement/curve math.

``unity_reference`` is a line-by-line NumPy translation of
EllipSDFPrimitiveSet.cs (Unity).  The rig is converted into a Unity-like scene
(mirrored, rescaled, with arbitrary bone scales and a moved mesh transform);
the reference must reproduce the app's world-space primitives there.
"""
from __future__ import annotations

import json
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

from bone_ellipsoid_mapper import BoneEllipsoidMapper, BoneLocalEllipsoids
from main_window import MainWindow
from morph_function import JointFunctionModel
from pose_correctives import PoseCorrectiveKey, PoseCorrectiveLibrary
from primitive_set_io import (load_primitive_set, primitive_set_from_json, primitive_set_to_json,
                              save_primitive_set)
from rig_panel import RigModePanel
from skeleton import Bone, Pose, Skeleton, mat4_compose, quat_from_matrix, quat_inverse, quat_multiply
from tools.joint_function_preview_test import hinge_pose, polynomial_library
from tools.native_pose_ui_test import WindowHost, make_rig

MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])


def axis_angle(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    half = np.radians(degrees) * .5
    return np.r_[axis * np.sin(half), np.cos(half)]


def five_bone_rig():
    """Rotated, scaled bind frames; offsets that reveal a mirror."""
    skeleton = Skeleton([
        Bone("rig:Root", 0, -1, mat4_compose([.1, -.2, .05], axis_angle([0, 1, 0], 30), [1.7, 1.7, 1.7])),
        Bone("rig:Upper", 1, 0, mat4_compose([.3, .4, .1], axis_angle([1, .2, .1], 25), [1, 1, 1])),
        Bone("rig:Lower", 2, 1, mat4_compose([.05, .5, -.1], axis_angle([.2, .1, 1], -35), [1, 1, 1])),
        Bone("rig:Hand", 3, 2, mat4_compose([.1, .3, .2], axis_angle([.3, 1, .2], 40), [1, 1, 1])),
        Bone("rig:Side", 4, 0, mat4_compose([-.4, .1, .2], axis_angle([1, 1, 0], 15), [1, 1, 1])),
    ])
    for bone, world in zip(skeleton.bones, skeleton.compute_world_transforms()):
        bone.inverse_bind_matrix = np.linalg.inv(world)
    return SimpleNamespace(skeleton=skeleton, mesh_name="five bones",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        skin_joints=np.zeros((3, 1), np.int32), skin_weights=np.ones((3, 1), np.float32))


def random_pose(skeleton, rng, degrees=40, name="random"):
    locals_ = {}
    for index, bone in enumerate(skeleton.bones):
        if index == 0:
            continue
        local = np.asarray(bone.local_bind_transform, dtype=np.float64).copy()
        delta = mat4_compose([0, 0, 0], axis_angle(rng.normal(size=3), rng.uniform(-degrees, degrees)), [1, 1, 1])
        local[:3, :3] = local[:3, :3] @ delta[:3, :3]
        locals_[index] = local
    return Pose(name, locals_)


def random_library(rig, rng, base_pose=None, keys=40):
    count = 4
    base = BoneLocalEllipsoids(
        local_centers=rng.uniform(-.2, .2, (count, 3)).astype(np.float32),
        local_radii=rng.uniform(.05, .2, (count, 3)).astype(np.float32),
        local_rotations=np.array([axis_angle(rng.normal(size=3), rng.uniform(-90, 90))
                                  for _ in range(count)], np.float32),
        bone_assignments=np.array([1, 2, 3, 4], np.int32),
        attachment_joints=np.array([[1, 2], [2, 1], [3, 2], [4, 0]], np.int32),
        attachment_weights=np.array([[.7, .3], [.6, .4], [1, 0], [.8, .2]], np.float32),
        primitive_type="superquadric",
        shape_exponents=rng.uniform(.5, 1.5, (count, 2)).astype(np.float32))
    library_keys = []
    for k in range(keys):
        library_keys.append(PoseCorrectiveKey(
            f"key {k}",
            delta_centers=rng.normal(0, .02, (count, 3)).astype(np.float32),
            delta_rotations=np.array([axis_angle(rng.normal(size=3), rng.uniform(-20, 20))
                                      for _ in range(count)], np.float32),
            delta_log_radii=rng.normal(0, .15, (count, 3)).astype(np.float32),
            delta_log_shape_exponents=rng.normal(0, .1, (count, 2)).astype(np.float32),
            loss=.01, pose=random_pose(rig.skeleton, rng)))
    return PoseCorrectiveLibrary(base, library_keys, base_pose=base_pose or Pose.t_pose())


# ── quaternion helpers in Unity's semantics (Hamilton, [x, y, z, w]) ─────────

def q_mul(a, b):
    return quat_multiply(a, b)


def q_inv(q):
    return quat_inverse(q)


def q_rot(q, v):
    m = mat4_compose([0, 0, 0], q, [1, 1, 1])[:3, :3]
    return m @ np.asarray(v, dtype=np.float64)


def rotation_of(m):
    """Quaternion.LookRotation(column 2, column 1) of a TRS matrix."""
    forward = m[:3, 2] / np.linalg.norm(m[:3, 2])
    up = m[:3, 1] - forward * np.dot(m[:3, 1], forward)
    up /= np.linalg.norm(up)
    right = np.cross(up, forward)
    return quat_from_matrix(np.column_stack([right, up, forward]))


def angle_deg(a, b):
    return np.degrees(2 * np.arccos(np.clip(abs(np.dot(a, b)), -1, 1)))


def unity_reference(data, bind_mesh, world, mesh_rotation, apply_curves=True, smooth=True):
    """Scalar NumPy translation of EllipSDFPrimitiveSet Bind/Prepare/Apply."""
    bones = data["bones"]
    count_bones = len(bones)
    parents = [b["parent_index"] for b in bones]

    def file_position(j):
        m = bones[j]["bind_world"]
        return np.array([m[3], m[7], m[11]])

    ratios = []
    for j in range(count_bones):
        p = parents[j]
        if p < 0:
            continue
        file_length = np.linalg.norm(file_position(j) - file_position(p))
        mesh_length = np.linalg.norm(bind_mesh[j][:3, 3] - bind_mesh[p][:3, 3])
        if file_length > 1e-6 and mesh_length > 1e-9:
            ratios.append(mesh_length / file_length)
    ratios.sort()
    scale = ratios[len(ratios) // 2]

    def frame_error(mirror):
        total, compared = 0.0, 0
        for j in range(count_bones):
            p = parents[j]
            if p < 0:
                continue
            parent_rotation = rotation_of(bind_mesh[p])
            unity = q_mul(q_inv(parent_rotation), rotation_of(bind_mesh[j]))
            file = np.array(bones[j]["bind_local_rotation"], dtype=np.float64)
            if mirror:
                file = file * [1, -1, -1, 1]
            total += angle_deg(unity, file)
            m = bones[j]["bind_local"]
            file_offset = np.array([m[3], m[7], m[11]])
            unity_offset = q_rot(q_inv(parent_rotation), bind_mesh[j][:3, 3] - bind_mesh[p][:3, 3])
            if mirror:
                file_offset[0] = -file_offset[0]
            cosine = np.dot(unity_offset, file_offset) / np.linalg.norm(unity_offset) / np.linalg.norm(file_offset)
            total += np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            compared += 1
        return total / compared

    mirrored_error, plain_error = frame_error(True), frame_error(False)
    mirror = (mirrored_error < plain_error if abs(mirrored_error - plain_error) > 1
              else data["coordinate_system"] != "unity_world")
    mv = (lambda v: np.array([-v[0], v[1], v[2]])) if mirror else (lambda v: np.asarray(v, float))
    mq = (lambda q: np.asarray(q, float) * [1, -1, -1, 1]) if mirror else (lambda q: np.asarray(q, float))

    bind_rotation = [rotation_of(m) for m in bind_mesh]
    unity_bind_local = [q_mul(q_inv(bind_rotation[p]), bind_rotation[j]) if p >= 0 else bind_rotation[j]
                        for j, p in enumerate(parents)]
    file_scale = []
    for bone in bones:
        m = np.array(bone["bind_world"]).reshape(4, 4)
        file_scale.append(np.mean(np.linalg.norm(m[:3, :3], axis=0)))
    curve_adjust = [q_mul(q_inv(np.array(b["curve_base_rotation"])), np.array(b["bind_local_rotation"]))
                    for b in bones]

    skin = [world[j] @ np.linalg.inv(bind_mesh[j]) for j in range(count_bones)]
    skin_rotation = [q_mul(rotation_of(world[j]), q_inv(bind_rotation[j])) for j in range(count_bones)]
    features = np.zeros((count_bones, 13))
    curves = data["curves"]["functions"] if apply_curves and data.get("curves") else None
    if curves is not None:
        for j in range(count_bones):
            parent = rotation_of(world[parents[j]]) if parents[j] >= 0 else mesh_rotation
            local = q_mul(q_inv(parent), rotation_of(world[j]))
            since = q_mul(q_inv(unity_bind_local[j]), local)
            q = q_mul(curve_adjust[j], mq(since))
            q = -q if q[3] < 0 else q
            x, y, z, w = q
            features[j] = [x, y, z, w - 1, x * x, y * y, z * z, x * y, x * z, y * z, x ** 3, y ** 3, z ** 3]

    out_centers, out_rotations, out_radii, out_exponents = [], [], [], []
    for i, entry in enumerate(sorted(data["ellipsoids"], key=lambda e: e["id"])):
        delta = np.zeros(11)
        if curves is not None:
            curve = curves[i]
            weights = np.array(curve["weights"]).reshape(len(curve["joints"]) * 13, len(curve["outputs"]))
            row = np.concatenate([features[j] for j in curve["joints"]]) if curve["joints"] else np.zeros(0)
            if len(curve["outputs"]):
                delta[curve["outputs"]] = (row @ weights if len(row) else 0) + np.asarray(curve.get("bias") or 0.0)
            delta = np.clip(delta, curve["low"], curve["high"])
            size = curve["size"]
        else:
            size = 0.0
        center = np.array(entry["local_center"]) + delta[:3] * size
        radii = np.exp(np.log(entry["radii"]) + delta[3:6])
        angle = np.linalg.norm(delta[6:9])
        factor = np.sin(angle / 2) / angle if angle > 1e-12 else .5
        rotation = q_mul(np.array(entry["local_rotation"]), np.r_[delta[6:9] * factor, np.cos(angle / 2)])
        exponents = np.exp(np.clip(np.log(entry["shape_exponents"]) + delta[9:11], np.log(.1), np.log(2)))
        bone = [b["name"] for b in bones].index(entry["bone"])
        mesh_center = bind_mesh[bone][:3, 3] + q_rot(bind_rotation[bone], mv(center) * file_scale[bone] * scale)
        mesh_rotation_i = q_mul(bind_rotation[bone], mq(rotation))
        joints = [[b["name"] for b in bones].index(n) for n in entry["attachment_bones"]]
        weights = np.array(entry["attachment_weights"]) / np.sum(entry["attachment_weights"])
        if smooth and len(joints) > 1:
            position = sum(w * (skin[j] @ np.r_[mesh_center, 1])[:3] for j, w in zip(joints, weights))
            reference = skin_rotation[joints[0]]
            acc = sum((w if np.dot(reference, skin_rotation[j]) >= 0 else -w) * skin_rotation[j]
                      for j, w in zip(joints, weights))
            blend = acc / np.linalg.norm(acc)
        else:
            position = (skin[bone] @ np.r_[mesh_center, 1])[:3]
            blend = skin_rotation[bone]
        world_scale = np.mean(np.linalg.norm(skin[bone][:3, :3], axis=0))
        out_centers.append(position)
        out_rotations.append(q_mul(blend, mesh_rotation_i))
        out_radii.append(radii * scale * world_scale)
        out_exponents.append(exponents)
    return (np.array(out_centers), np.array(out_rotations), np.array(out_radii),
            np.array(out_exponents), mirror, scale)


def unity_scene(skeleton, pose, *, mirror, unit, bone_scales, mesh_transform):
    """Unity bind (mesh space) and posed world matrices of a converted rig."""
    def convert(world):
        result = []
        for j, m in enumerate(world):
            rotation = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
            position = m[:3, 3] * unit
            if mirror:
                rotation = MIRROR[:3, :3] @ rotation @ MIRROR[:3, :3]
                position = MIRROR[:3, :3] @ position
            trs = np.eye(4)
            trs[:3, :3] = rotation * bone_scales[j]
            trs[:3, 3] = position
            result.append(trs)
        return result
    bind = convert(skeleton.compute_world_transforms(None))
    posed = [mesh_transform @ m for m in convert(skeleton.compute_world_transforms(pose))]
    return bind, posed


class PrimitiveSetIoTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = make_rig()
        self.library = polynomial_library(self.rig)
        self.model = JointFunctionModel(self.rig.skeleton, self.library)

    def test_round_trip_keeps_primitives_and_curves(self):
        path = save_primitive_set(Path(self.temp.name) / "set.json", self.rig, self.library.base,
                                  base_pose=self.library.base_pose, curves=self.model)
        loaded = load_primitive_set(self.rig, path)
        base = self.library.base
        np.testing.assert_allclose(loaded.base.local_centers, base.local_centers, atol=1e-7)
        np.testing.assert_allclose(loaded.base.local_radii, base.local_radii, rtol=1e-7)
        np.testing.assert_allclose(loaded.base.shape_exponents, base.shape_exponents, rtol=1e-7)
        np.testing.assert_array_equal(loaded.base.bone_assignments, base.bone_assignments)
        self.assertEqual(loaded.library.keys, [])
        for angle in (-55, -20, 0, 33, 70, 88):
            pose = hinge_pose(self.rig, angle)
            np.testing.assert_allclose(loaded.curves.deltas(pose), self.model.deltas(pose), atol=1e-7)
            np.testing.assert_allclose(loaded.curves.evaluate(pose).local_radii,
                                       self.model.evaluate(pose).local_radii, rtol=1e-6)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["format"], "ellipsdf-primitive-set")
        self.assertEqual(len(data["curves"]["functions"]), base.num_ellipsoids)
        self.assertEqual(data["coordinate_system"], "right_hand_y_up")

    def test_custom_base_pose_round_trips(self):
        rng = np.random.default_rng(4)
        rig = five_bone_rig()
        library = random_library(rig, rng, base_pose=random_pose(rig.skeleton, rng, 20, "base"))
        model = JointFunctionModel(rig.skeleton, library)
        loaded = primitive_set_from_json(rig, primitive_set_to_json(
            rig, library.base, base_pose=library.base_pose, curves=model))
        for _ in range(5):
            pose = random_pose(rig.skeleton, rng)
            np.testing.assert_allclose(loaded.curves.deltas(pose), model.deltas(pose), atol=1e-6)

    def test_set_without_curves(self):
        data = primitive_set_to_json(self.rig, self.library.base)
        self.assertIsNone(data["curves"])
        loaded = primitive_set_from_json(self.rig, data)
        self.assertIsNone(loaded.curves)
        np.testing.assert_allclose(loaded.base.local_radii, self.library.base.local_radii)

    def test_reordered_bones_are_remapped_by_name(self):
        rig = five_bone_rig()
        rng = np.random.default_rng(1)
        library = random_library(rig, rng)
        model = JointFunctionModel(rig.skeleton, library)
        data = primitive_set_to_json(rig, library.base, base_pose=library.base_pose, curves=model)
        order = [3, 0, 4, 2, 1]                       # new position -> old index
        new_index = {old: new for new, old in enumerate(order)}
        bones = [dict(data["bones"][old]) for old in order]
        for bone in bones:
            bone["index"] = new_index[bone["index"]]
            bone["parent_index"] = new_index.get(bone["parent_index"], -1)
        data["bones"] = bones
        for entry in data["ellipsoids"]:
            entry["bone_index"] = new_index[entry["bone_index"]]
            entry["attachment_bone_indices"] = [new_index[j] for j in entry["attachment_bone_indices"]]
        for curve in data["curves"]["functions"]:
            curve["joints"] = [new_index[j] for j in curve["joints"]]
        loaded = primitive_set_from_json(rig, data)
        pose = random_pose(rig.skeleton, rng)
        np.testing.assert_allclose(loaded.curves.deltas(pose), model.deltas(pose), atol=1e-6)

    def test_another_skeleton_is_rejected(self):
        data = primitive_set_to_json(self.rig, self.library.base)
        renamed = json.loads(json.dumps(data))
        renamed["bones"][1]["name"] = "other bone"
        with self.assertRaisesRegex(ValueError, "skeleton"):
            primitive_set_from_json(self.rig, renamed)
        moved = json.loads(json.dumps(data))
        moved["bones"][1]["bind_local"][3] += .5
        with self.assertRaisesRegex(ValueError, "Bind pose differs"):
            primitive_set_from_json(self.rig, moved)
        with self.assertRaisesRegex(ValueError, "primitive set"):
            primitive_set_from_json(self.rig, {"format": "ellipsdf-pose-correctives"})

    def test_failed_save_keeps_the_previous_file(self):
        path = Path(self.temp.name) / "set.json"
        path.write_text("previous", encoding="utf-8")
        broken = BoneLocalEllipsoids(
            local_centers=np.zeros((1, 3), np.float32), local_radii=np.full((1, 3), np.nan, np.float32),
            local_rotations=np.array([[0, 0, 0, 1]], np.float32), bone_assignments=np.array([1], np.int32))
        with self.assertRaises(ValueError):
            save_primitive_set(path, self.rig, broken)
        self.assertEqual(path.read_text(encoding="utf-8"), "previous")


class UnityPlacementMathTest(unittest.TestCase):
    """The Unity component's math reproduces the app's posed primitives."""

    def check(self, *, mirror, coordinate_system, smooth=True, base_pose=None, seed=7):
        rng = np.random.default_rng(seed)
        rig = five_bone_rig()
        if base_pose == "random":
            base_pose = random_pose(rig.skeleton, rng, 25, "base")
        library = random_library(rig, rng, base_pose=base_pose)
        model = JointFunctionModel(rig.skeleton, library)
        data = json.loads(json.dumps(primitive_set_to_json(
            rig, library.base, base_pose=library.base_pose, curves=model,
            coordinate_system=coordinate_system)))
        mapper = BoneEllipsoidMapper(rig.skeleton)
        unit = .37
        bone_scales = [.01, 1, 2.5, 1, .8]
        mesh_rotation = axis_angle([.3, 1, -.2], 70)
        mesh_transform = mat4_compose([1.5, -2, .3], mesh_rotation, [1.3, 1.3, 1.3])
        for trial in range(6):
            pose = None if trial == 0 else random_pose(rig.skeleton, rng)
            local = model.evaluate(pose)
            if not smooth:
                local.attachment_joints = local.attachment_weights = None
            centers, radii, rotations = mapper.local_to_world_np(local, pose)
            bind, posed = unity_scene(rig.skeleton, pose, mirror=mirror, unit=unit,
                                      bone_scales=bone_scales, mesh_transform=mesh_transform)
            got = unity_reference(data, bind, posed, mesh_rotation, smooth=smooth)
            self.assertEqual(got[4], mirror)
            self.assertAlmostEqual(got[5], unit, places=5)
            for i in range(len(centers)):
                center = centers[i] * unit
                rotation = rotations[i]
                if mirror:
                    center = MIRROR[:3, :3] @ center
                    rotation = rotation * [1, -1, -1, 1]
                expected_center = (mesh_transform @ np.r_[center, 1])[:3]
                expected_rotation = q_mul(mesh_rotation, rotation)
                np.testing.assert_allclose(got[0][i], expected_center, atol=1e-5)
                self.assertLess(angle_deg(got[1][i], expected_rotation), 1e-3)
                np.testing.assert_allclose(got[2][i], radii[i] * unit * 1.3, rtol=1e-5)
                np.testing.assert_allclose(got[3][i], local.shape_exponents[i], rtol=1e-5)

    def test_right_handed_file_is_mirrored_into_unity(self):
        self.check(mirror=True, coordinate_system="right_hand_y_up")

    def test_unity_space_file_is_not_mirrored(self):
        self.check(mirror=False, coordinate_system="unity_world")

    def test_mirror_is_measured_even_when_the_file_hint_is_wrong(self):
        self.check(mirror=True, coordinate_system="unity_world", seed=11)

    def test_curves_measured_against_a_custom_base_pose(self):
        self.check(mirror=True, coordinate_system="right_hand_y_up", base_pose="random", seed=3)

    def test_rigid_attachment_mode(self):
        self.check(mirror=True, coordinate_system="right_hand_y_up", smooth=False, seed=5)


class PrimitiveSetAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.panel = RigModePanel(pose_dir=Path(self.temp.name))
        self.panel.setChecked(True)
        self.rig = make_rig()
        self.panel.set_rigged_mesh(self.rig)
        self.library = polynomial_library(self.rig)
        self.host = WindowHost(self.panel, self.library)
        self.host._joint_function = None

    def tearDown(self):
        for timer in (self.host._morph_preview_timer, self.host._pose_sdf_timer, self.host._pose_visual_timer):
            timer.stop()
        self.host.deleteLater()
        self.panel.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def save(self, path):
        with mock.patch("main_window.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), "")):
            MainWindow._on_save_primitive_set(self.host)

    def open(self, path):
        with mock.patch("main_window.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            MainWindow._on_open_primitive_set(self.host)

    def test_save_fits_curves_from_the_keys_and_open_restores_them(self):
        path = Path(self.temp.name) / "set.json"
        self.save(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["curves"]["functions"]), 1)
        self.panel.set_morph_model("keys")

        self.panel.set_bone_local(None)
        self.host._pose_correctives = None
        self.open(path)
        library = self.host._pose_correctives
        self.assertIs(self.panel.bone_local, library.base)
        self.assertEqual(library.keys, [])
        self.assertEqual(self.panel.morph_model, "function")
        model = self.host._joint_function[2]
        pose = hinge_pose(self.rig, 40)
        reference = JointFunctionModel(self.rig.skeleton, self.library)
        np.testing.assert_allclose(model.deltas(pose), reference.deltas(pose), atol=1e-7)

        # The opened set drives the live preview and can be saved again without keys.
        self.panel._spin_morph_smoothing.setValue(0)
        self.panel.set_joint_rotation(1, 2, 40)
        self.host._render_pose_morph(self.panel.current_pose)
        expected = reference.evaluate(self.panel.current_pose).local_radii
        np.testing.assert_allclose(self.host.draws[-1][1], expected, rtol=1e-5)
        again = Path(self.temp.name) / "again.json"
        self.save(again)
        self.assertEqual(json.loads(again.read_text(encoding="utf-8"))["curves"]["functions"][0]["weights"],
                         data["curves"]["functions"][0]["weights"])

    def test_save_without_morph_keys_writes_primitives_only(self):
        self.host._pose_correctives = None
        path = Path(self.temp.name) / "plain.json"
        self.save(path)
        self.assertIsNone(json.loads(path.read_text(encoding="utf-8"))["curves"])
        self.open(path)
        self.assertIsNone(self.host._pose_correctives)
        np.testing.assert_allclose(self.panel.bone_local.local_radii, self.library.base.local_radii)

    def test_open_reports_errors_and_keeps_the_current_primitives(self):
        path = Path(self.temp.name) / "broken.json"
        path.write_text("{}", encoding="utf-8")
        base = self.panel.bone_local
        self.open(path)
        self.assertIs(self.panel.bone_local, base)
        self.assertIn("could not be opened", self.host._status.showMessage.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
