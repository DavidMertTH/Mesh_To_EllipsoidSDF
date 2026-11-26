"""Blender add-on math (blender/ellipsdf_primitive_set) against the app's reference.

The T-Pose rig is turned into a synthetic Blender armature: another axis
convention, unit scale and translation, Blender-style bone frames (every bone
rotated differently against the file's frame), other bone order, other
namespace prefixes and an extra bone.  For random poses the add-on's
armature-space primitives must equal the app's world-space primitives
(``JointFunctionModel.evaluate`` + attachment skinning) mapped into that
armature.  A second case stores the same set as a left-handed (Unity) file,
which the binding must detect and mirror.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "blender"))

import numpy as np

from bone_ellipsoid_mapper import BoneEllipsoidMapper
from primitive_set_io import load_primitive_set
from skeleton import Pose, mat4_compose

from ellipsdf_primitive_set import primitive_runtime as rt
from ellipsdf_primitive_set.primitive_set_data import load_primitive_set_file, parse_primitive_set

SETS = ROOT / "primitive_sets"
MESH = ROOT / "meshes" / "T-Pose.fbx"
MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])
FEATURE_SIGN = np.array([1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64)
OUTPUT_SIGN = np.array([-1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
_RIG = None


def rig():
    global _RIG
    if _RIG is None:
        from rig_loader import load_rigged_mesh
        _RIG = load_rigged_mesh(str(MESH), animation_samples=2)
    return _RIG


def random_rotation(rng, degrees):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.uniform(-degrees, degrees))
    return np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)]


def random_pose(skeleton, rng, degrees=40.0):
    locals_ = {}
    for i, bone in enumerate(skeleton.bones):
        rotation = mat4_compose([0, 0, 0], random_rotation(rng, degrees), [1, 1, 1])
        locals_[i] = np.asarray(bone.local_bind_transform, dtype=np.float64) @ rotation
    return Pose(name="random", bone_locals=locals_)


class SyntheticArmature:
    """The app's (right-handed) skeleton seen through ``armature = S @ file`` with Blender bone frames."""

    def __init__(self, skeleton, rng):
        self.skeleton = skeleton
        rotation = rt.matrices_from_quat(rt.quat_normalize(rng.normal(size=4)))
        self.scale = 37.5
        self.similarity = np.eye(4)
        self.similarity[:3, :3] = self.scale * rotation
        self.similarity[:3, 3] = rng.normal(size=3) * 4
        self.bind = np.asarray(skeleton.compute_world_transforms(None), dtype=np.float64)
        mapped = self.similarity @ self.bind
        frames = rt.polar_rotations(mapped)
        self.rest = np.tile(np.eye(4), (skeleton.num_bones, 1, 1))
        for j in range(skeleton.num_bones):
            offset = rt.matrices_from_quat(random_rotation(rng, 180))  # Blender's own bone axes
            self.rest[j, :3, :3] = frames[j] @ offset
            self.rest[j, :3, 3] = mapped[j, :3, 3]
        # Other order, other namespace, one extra bone.
        names = [bone.name.replace("mixamorig1:", "mixamorig:") for bone in skeleton.bones]
        self.order = rng.permutation(skeleton.num_bones)
        self.names = [names[j] for j in self.order] + ["extra_helper"]
        self.rest_out = np.concatenate([self.rest[self.order], np.eye(4)[None]], axis=0)

    def pose_matrices(self, pose):
        world = np.asarray(self.skeleton.compute_world_transforms(pose), dtype=np.float64)
        pose_matrices = self.similarity @ world @ np.linalg.inv(self.bind) @ np.linalg.inv(self.similarity) @ self.rest
        return np.concatenate([pose_matrices[self.order], np.eye(4)[None]], axis=0)

    def reference(self, centers, rotations, radii):
        """App world-space primitives mapped into the armature."""
        points = np.c_[centers, np.ones(len(centers))] @ self.similarity.T
        frame = rt.quat_from_matrices(rt.polar_rotations(self.similarity))
        return points[:, :3], rt.quat_multiply(np.broadcast_to(frame, rotations.shape), rotations), radii * self.scale


def as_unity_file(data):
    """The same set stored left-handed, as the Unity connector would."""
    data = json.loads(json.dumps(data))
    data["coordinate_system"] = "unity_world"
    mirror_q = lambda q: [q[0], -q[1], -q[2], q[3]]
    for bone in data["bones"]:
        for key in ("bind_local", "bind_world") + (("base_local",) if "base_local" in bone else ()):
            m = MIRROR @ np.asarray(bone[key]).reshape(4, 4) @ MIRROR
            bone[key] = m.ravel().tolist()
        bone["bind_local_rotation"] = mirror_q(bone["bind_local_rotation"])
        bone["curve_base_rotation"] = mirror_q(bone["curve_base_rotation"])
    for entry in data["ellipsoids"]:
        entry["local_center"] = [-entry["local_center"][0]] + entry["local_center"][1:]
        entry["local_rotation"] = mirror_q(entry["local_rotation"])
    # Curves fitted in the mirrored convention: q -> (x, -y, -z, w) flips features
    # y, z, xy, xz, y^3, z^3; the outputs centre x and rotation log y, z flip sign.
    curves = data.get("curves")
    for function in (curves or {}).get("functions", []):
        outputs = np.asarray(function["outputs"], dtype=int)
        weights = np.asarray(function["weights"], dtype=np.float64).reshape(-1, len(outputs))
        features = np.tile(FEATURE_SIGN, len(function["joints"]))
        if function.get("hidden_bias") is not None:
            # Neural: the feature signs go into the first layer, the output signs into the last.
            first = np.asarray(function["hidden_weights"], dtype=np.float64).reshape(len(features), -1)
            function["hidden_weights"] = (first * features[:, None]).ravel().tolist()
            weights *= OUTPUT_SIGN[outputs][None, :]
        else:
            weights *= features[:, None] * OUTPUT_SIGN[outputs][None, :]
        function["weights"] = weights.ravel().tolist()
        if function.get("bias") is not None:
            function["bias"] = (np.asarray(function["bias"]) * OUTPUT_SIGN[outputs]).tolist()
        low, high = np.asarray(function["low"]), np.asarray(function["high"])
        flip = OUTPUT_SIGN < 0
        function["low"] = np.where(flip, -high, low).tolist()
        function["high"] = np.where(flip, -low, high).tolist()
    return data


def as_neural_file(data, units=6, seed=11):
    """The set with a random tanh layer in every joint function (model joint_quaternion_mlp)."""
    data = json.loads(json.dumps(data))
    curves = data["curves"]
    curves.update(model="joint_quaternion_mlp", model_version=1, hidden_units=units)
    rng = np.random.default_rng(seed)
    for function in curves["functions"]:
        rows, outputs = len(function["joints"]) * 13, len(function["outputs"])
        if not rows:
            continue
        function["hidden_weights"] = rng.normal(0, 1.0, rows * units).tolist()
        function["hidden_bias"] = rng.normal(0, .5, units).tolist()
        function["weights"] = rng.normal(0, .03, units * outputs).tolist()
    return data


def angle_errors(a, b):
    dots = np.abs(np.sum(rt.quat_normalize(a) * rt.quat_normalize(b), axis=-1))
    return np.degrees(2 * np.arccos(np.clip(dots, -1, 1)))


class BlenderRuntimeTest(unittest.TestCase):
    def check_set(self, name, mirrored, convert=None):
        rigged = rig()
        skeleton = rigged.skeleton
        raw = json.loads((SETS / name).read_text(encoding="utf-8"))
        if convert is None:
            app_set = load_primitive_set(rigged, SETS / name)
        else:
            raw = convert(raw)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / name
                path.write_text(json.dumps(raw), encoding="utf-8")
                app_set = load_primitive_set(rigged, path)
        data = parse_primitive_set(as_unity_file(raw) if mirrored else raw)
        rng = np.random.default_rng(7 if mirrored else 3)
        armature = SyntheticArmature(skeleton, rng)
        binding = rt.Binding(data, armature.names, armature.rest_out)
        self.assertEqual(binding.report.mapped, skeleton.num_bones)
        self.assertEqual(binding.mirrored, mirrored)
        self.assertEqual(binding.report.mirror_source, "measured")
        self.assertAlmostEqual(binding.scale, armature.scale, places=6)
        self.assertLess(binding.report.relative_residual, 1e-9)

        mapper = BoneEllipsoidMapper(skeleton)
        size = float(np.ptp(armature.rest[:, :3, 3], axis=0).max())
        poses = [None] + [random_pose(skeleton, rng) for _ in range(4)]
        for k, pose in enumerate(poses):
            matrices = armature.pose_matrices(pose)
            with self.subTest(set=name, pose=k, mirrored=mirrored):
                # Curve outputs in the file convention.
                if app_set.curves is not None:
                    expected = app_set.curves.deltas(pose) * (OUTPUT_SIGN if mirrored else 1.0)
                    np.testing.assert_allclose(binding.deltas(matrices), expected, atol=2e-6, rtol=1e-5)
                for curves in (True, False):
                    local = app_set.curves.evaluate(pose) if (curves and app_set.curves) else app_set.base
                    centers, radii, rotations = mapper.local_to_world_np(local, pose)
                    ref_c, ref_q, ref_r = armature.reference(np.asarray(centers, np.float64),
                                                             np.asarray(rotations, np.float64),
                                                             np.asarray(radii, np.float64))
                    got_c, got_q, got_r, got_e = binding.evaluate(matrices, apply_curves=curves)
                    self.assertLess(np.abs(got_c - ref_c).max() / size, 2e-6)
                    self.assertLess(angle_errors(got_q, ref_q).max(), 0.05)
                    np.testing.assert_allclose(got_r, ref_r, rtol=2e-5)
                    np.testing.assert_allclose(got_e, np.asarray(local.shape_exponents, np.float64),
                                               rtol=2e-5)
        return app_set

    def test_joint_functions_right_handed(self):
        self.check_set("T-Pose_joint_functions.json", mirrored=False)

    def test_joint_functions_unity_file(self):
        self.check_set("T-Pose_joint_functions.json", mirrored=True)

    def test_custom_base_pose(self):
        self.check_set("T-Pose_direct_fit_prototype.json", mirrored=False)

    def test_neural_joint_functions(self):
        """Model joint_quaternion_mlp: the app and the add-on evaluate the same tanh layer."""
        data = parse_primitive_set(as_neural_file(json.loads(
            (SETS / "T-Pose_joint_functions.json").read_text(encoding="utf-8"))))
        self.assertIn("neural curves", data.summary())
        for mirrored in (False, True):
            app_set = self.check_set("T-Pose_joint_functions.json", mirrored=mirrored, convert=as_neural_file)
            self.assertEqual(app_set.curves.hidden_units, 6)

    def test_version_1_curves(self):
        self.check_set("T-Pose_primitive_set.json", mirrored=False)

    @unittest.skipUnless(os.environ.get("ELLIPSDF_BLENDER_CHECK"),
                         "set ELLIPSDF_BLENDER_CHECK to the --out file of blender_primitive_set_check.py")
    def test_blender_objects_match_app(self):
        """Objects written by Blender for Dancing.fbx frames = the app's primitives for those poses."""
        record = np.load(os.environ["ELLIPSDF_BLENDER_CHECK"])
        self.assertFalse(bool(record["mirrored"]))
        skeleton = rig().skeleton
        app_set = load_primitive_set(rig(), SETS / "T-Pose_joint_functions.json")
        mapper = BoneEllipsoidMapper(skeleton)
        similarity = record["similarity"]
        scale = float(np.cbrt(np.linalg.det(similarity[:3, :3])))
        frame = rt.quat_from_matrices(rt.polar_rotations(similarity))
        height = float(record["height"])
        parents = [bone.parent_index for bone in skeleton.bones]
        for k, world in enumerate(record["file_pose"]):
            locals_ = {j: (np.linalg.inv(world[p]) @ world[j] if p >= 0 else world[j])
                       for j, p in enumerate(parents)}
            pose = Pose(name=f"frame {record['frames'][k]}", bone_locals=locals_)
            for label, curves in (("on", True), ("off", False)):
                with self.subTest(frame=int(record["frames"][k]), curves=label):
                    local = app_set.curves.evaluate(pose) if curves else app_set.base
                    centers, radii, rotations = mapper.local_to_world_np(local, pose)
                    rotations = np.asarray(rotations, np.float64)
                    expected_c = np.c_[centers, np.ones(len(centers))] @ similarity.T
                    expected_q = rt.quat_multiply(np.broadcast_to(frame, rotations.shape), rotations)
                    got = record[label][k]                  # centre 3, rotation wxyz 4, radii 3, exponents 2
                    got_q = got[:, [4, 5, 6, 3]]
                    self.assertLess(np.abs(got[:, :3] - expected_c[:, :3]).max() / height, 1e-5)
                    self.assertLess(angle_errors(got_q, expected_q).max(), 0.05)
                    np.testing.assert_allclose(got[:, 7:10], np.asarray(radii) * scale, rtol=1e-4)
                    np.testing.assert_allclose(got[:, 10:12], local.shape_exponents, rtol=1e-4)

    def test_rejects_other_files(self):
        with self.assertRaises(ValueError):
            parse_primitive_set({"format": "something else"})
        data = load_primitive_set_file(SETS / "T-Pose_primitive_set.json")
        with self.assertRaises(rt.BindingError):
            rt.Binding(data, ["a", "b"], np.tile(np.eye(4), (2, 1, 1)))


if __name__ == "__main__":
    unittest.main()
