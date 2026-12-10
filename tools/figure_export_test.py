"""``.ellipsdf`` figure files: export contract and the Blender add-on's reader.

A small three-bone rig (scaled root, like Mixamo's Hips) with a looping motion
is written by ``figure_export``.  The file must

* stay a valid primitive set (the app, Unity and Blender open it as one),
* hold the mesh, the four strongest skin influences and the bind skeleton,
* hold the motion baked like the app plays it (``AnimationTrack.pose_at``),
  looping (last frame == first);

and the add-on's ``figure_data`` (no ``bpy``) must turn it into Blender pose
bases that skin the mesh exactly like the app does.  The Blender side itself is
checked by ``tools/blender_figure_check.py``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "blender"))

import numpy as np

import figure_export as fe
from animation_preview import AnimationTrack
from bone_ellipsoid_mapper import BoneLocalEllipsoids
from ellipsdf_primitive_set import figure_data as fd
from mesh_settings import rotation_matrix
from morph_function import JointFunctionModel
from primitive_set_io import (UNITY_LIVE_MESH_NAME, load_primitive_set, primitive_set_from_json)
from rig_loader import RiggedMesh
from skeleton import Bone, Pose, Skeleton
from skinning import deform_mesh
from tools.joint_function_preview_test import make_rig as hinge_rig, polynomial_library


def chain_rig() -> RiggedMesh:
    """Root (scaled 0.5, moved) → upper → lower along +X; a vertex with six influences."""
    root, upper, lower = Bone("root", 0), Bone("upper", 1, parent_index=0), Bone("lower", 2, parent_index=1)
    root.local_bind_transform[:3, :3] = 0.5 * rotation_matrix(0, 15, 0)
    root.local_bind_transform[:3, 3] = [0.1, 1.0, -0.2]
    upper.local_bind_transform[:3, 3] = [0.6, 0.0, 0.0]
    lower.local_bind_transform[:3, :3] = rotation_matrix(0, 0, 10)
    lower.local_bind_transform[:3, 3] = [0.8, 0.0, 0.0]
    skeleton = Skeleton([root, upper, lower])
    for bone, world in zip(skeleton.bones, skeleton.compute_world_transforms(None)):
        bone.inverse_bind_matrix = np.linalg.inv(world)
    xs = np.linspace(0.0, 1.0, 9)
    vertices = np.concatenate([np.c_[xs + 0.1, np.full(9, 0.95), np.full(9, -0.25)],
                               np.c_[xs + 0.1, np.full(9, 1.05), np.full(9, -0.15)]]).astype(np.float32)
    faces = np.array([[i, i + 1, i + 9] for i in range(8)] + [[i + 1, i + 10, i + 9] for i in range(8)],
                     np.int32)
    joints = np.tile(np.array([0, 1, 2, 0, 1, 2], np.int32), (len(vertices), 1))
    upper_share = np.clip(1.2 - 1.6 * np.r_[xs, xs], 0.05, 0.9)
    weights = np.zeros((len(vertices), 6), np.float32)
    weights[:, 1] = upper_share
    weights[:, 2] = 1.0 - upper_share
    weights[4] = [0.04, 0.3, 0.11, 0.25, 0.2, 0.1]     # six influences: the four strongest stay
    return RiggedMesh(vertices, faces, skeleton, weights, joints, [Pose.t_pose()], "chain arm")


def chain_motion(rig: RiggedMesh) -> AnimationTrack:
    bent = {}
    for index, (angles, move) in {0: ((0, 25, 0), [0.15, 1.1, -0.2]),
                                  1: ((0, 0, 70), None),
                                  2: ((20, -40, 0), None)}.items():
        local = rig.skeleton.bones[index].local_bind_transform.copy()
        scale = np.linalg.norm(local[:3, 0])
        local[:3, :3] = scale * rotation_matrix(*angles) @ (local[:3, :3] / scale)
        if move is not None:
            local[:3, 3] = move
        bent[index] = local
    return AnimationTrack("bend and back", [Pose.t_pose(), Pose("bent", bent), Pose.t_pose()],
                          keys_per_second=2.0, ease=True)


def primitives() -> BoneLocalEllipsoids:
    return BoneLocalEllipsoids(
        local_centers=np.array([[0.3, 0, 0], [0.4, 0, 0]], np.float32),
        local_radii=np.array([[0.3, 0.06, 0.06], [0.4, 0.05, 0.05]], np.float32),
        local_rotations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32),
        bone_assignments=np.array([1, 2], np.int32),
        attachment_joints=np.array([[1], [2]], np.int32),
        attachment_weights=np.ones((2, 1), np.float32),
        primitive_type="superquadric",
        shape_exponents=np.array([[0.8, 1.1], [1.0, 1.0]], np.float32))


def lbs(positions, joints, weights, skin):
    homogeneous = np.c_[positions, np.ones(len(positions))]
    out = np.zeros((len(positions), 3))
    for k in range(joints.shape[1]):
        out += weights[:, k:k + 1] * np.einsum("vij,vj->vi", skin[joints[:, k]], homogeneous)[:, :3]
    return out


def blender_pose_world(figure, bases):
    """Blender's pose evaluation: parent pose @ rest-relative @ matrix_basis, unscaled rest."""
    rest_local = fd.relative(figure.parents, fd.rest_matrices(figure))
    return fd.world_matrices(figure.parents, rest_local @ bases)


class FigureExportTest(unittest.TestCase):
    def setUp(self):
        self.rig = chain_rig()
        self.track = chain_motion(self.rig)
        self.data = fe.figure_bundle_to_json(self.rig, primitives(), base_pose=Pose.t_pose(),
                                             track=self.track)
        self.figure = fd.parse_figure(self.data)
        self.height = float(np.ptp(self.rig.vertices, axis=0).max())

    def test_bundle_stays_a_primitive_set_and_reopens_from_disk(self):
        rig, library = hinge_rig(), None
        library = polynomial_library(rig)
        curves = JointFunctionModel(rig.skeleton, library)
        with tempfile.TemporaryDirectory() as tmp:
            path = fe.save_figure_bundle(Path(tmp) / "hinge.ellipsdf", rig, library.base,
                                         base_pose=library.base_pose, curves=curves)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["format"], "ellipsdf-primitive-set")
            self.assertEqual(data["figure"]["format"], fe.FIGURE_FORMAT)
            self.assertTrue(data["curves"])
            reopened = load_primitive_set(rig, path)
            self.assertIsNotNone(reopened.curves)
            np.testing.assert_allclose(reopened.base.local_centers, library.base.local_centers, atol=1e-6)
            self.assertIn("joint functions", fe.describe(data))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["hinge.ellipsdf"])
        primitive_set_from_json(self.rig, self.data)            # the figure key is ignored

    def test_mesh_skeleton_and_top_four_influences(self):
        mesh = self.data["figure"]["mesh"]
        positions = fe.decode_array(mesh["positions"], np.float32, (-1, 3))
        np.testing.assert_array_equal(positions, self.rig.vertices)
        np.testing.assert_array_equal(fe.decode_array(mesh["triangles"], np.uint32, (-1, 3)), self.rig.faces)
        joints = fe.decode_array(mesh["joints"], np.uint16, (-1, 4))
        weights = fe.decode_array(mesh["weights"], np.float32, (-1, 4))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(joints[4], [1, 0, 1, 2])
        np.testing.assert_allclose(weights[4], np.array([0.3, 0.25, 0.2, 0.11]) / 0.86, atol=1e-6)
        self.assertEqual(self.figure.names, ["root", "upper", "lower"])
        np.testing.assert_array_equal(self.figure.parents, [-1, 0, 1])
        bind = fd.world_matrices(self.figure.parents, fd.compose(
            *(np.reshape(self.data["figure"][key], (3, -1)) for key in
              ("bind_translations", "bind_rotations", "bind_scales"))))
        np.testing.assert_allclose(bind, self.rig.skeleton.compute_world_transforms(None), atol=1e-6)
        np.testing.assert_allclose(self.figure.inverse_binds @ bind, np.broadcast_to(np.eye(4), bind.shape),
                                   atol=1e-6)

    def test_motion_is_baked_like_the_app_plays_it_and_loops(self):
        animation = self.data["figure"]["animation"]
        figure = self.figure
        self.assertEqual(animation["name"], "bend and back")
        self.assertTrue(animation["loop"])
        self.assertEqual(figure.frame_count, 31)                  # 1 s at 30 fps, plus the loop frame
        self.assertAlmostEqual((figure.frame_count - 1) / figure.fps, self.track.duration, places=9)
        for array in (figure.motion_t, figure.motion_r, figure.motion_s):
            np.testing.assert_allclose(array[-1], array[0], atol=1e-7)
        dots = np.sum(figure.motion_r[1:] * figure.motion_r[:-1], axis=-1)
        self.assertTrue((dots > 0).all(), "quaternion signs jump between frames")
        world = fd.world_matrices(figure.parents, fd.compose(figure.motion_t, figure.motion_r, figure.motion_s))
        for frame in (0, 4, 11, 15, 22, 29):
            pose = self.track.pose_at(self.rig.skeleton, frame / figure.fps)
            np.testing.assert_allclose(world[frame], self.rig.skeleton.compute_world_transforms(pose),
                                       atol=2e-6, err_msg=f"frame {frame}")

    def test_reader_skins_like_the_app(self):
        figure = self.figure
        world = fd.world_matrices(figure.parents, fd.compose(figure.motion_t, figure.motion_r, figure.motion_s))
        for frame in range(0, figure.frame_count, 5):
            app = deform_mesh(figure.positions.astype(np.float32), figure.joints.astype(np.int32),
                              figure.weights.astype(np.float32),
                              world[frame] @ figure.inverse_binds, device="cpu")
            np.testing.assert_allclose(fd.skinned_positions(figure, frame), app, atol=1e-5 * self.height)

    def test_blender_pose_bases_reproduce_the_app_skinning(self):
        figure = self.figure
        bases = fd.pose_bases(figure)
        rest = fd.rest_matrices(figure)
        np.testing.assert_allclose(np.linalg.norm(rest[:, :3, :3], axis=-2), 1.0, atol=1e-9)
        pose_world = blender_pose_world(figure, bases)
        for frame in range(figure.frame_count):
            blender = lbs(figure.positions, figure.joints, figure.weights,
                          pose_world[frame] @ np.linalg.inv(rest))
            np.testing.assert_allclose(blender, fd.skinned_positions(figure, frame),
                                       atol=1e-5 * self.height, err_msg=f"frame {frame}")
        # The f-curve channels Blender stores rebuild the same bases.
        location, rotation, scale = fd.basis_channels(bases)
        xyzw = np.concatenate([rotation[..., 1:], rotation[..., :1]], axis=-1)
        np.testing.assert_allclose(fd.compose(location, xyzw, scale), bases, atol=1e-6)
        self.assertTrue((np.sum(rotation[1:] * rotation[:-1], axis=-1) > 0).all())
        np.testing.assert_allclose(bases[0], np.broadcast_to(np.eye(4), bases[0].shape), atol=1e-6)

    def test_without_motion_one_bind_frame(self):
        data = fe.figure_to_json(self.rig, None)
        self.assertEqual(data["animation"]["frame_count"], 1)
        self.assertFalse(data["animation"]["loop"])
        self.assertEqual(data["animation"]["name"], "Bind pose")
        self.assertIn("no motion", fe.describe({"figure": data}))

    def test_rejects_unusable_rigs(self):
        broken = chain_rig()
        broken.faces = broken.faces.copy()
        broken.faces[0, 0] = len(broken.vertices)
        with self.assertRaisesRegex(ValueError, "missing vertices"):
            fe.figure_to_json(broken)
        live = chain_rig()
        live.mesh_name = UNITY_LIVE_MESH_NAME
        with self.assertRaisesRegex(ValueError, "Unity"):
            fe.figure_bundle_to_json(live, primitives())
        data = json.loads(json.dumps(self.data))
        data["figure"]["version"] = fe.FIGURE_VERSION + 1
        with self.assertRaises(fd.FigureError):
            fd.parse_figure(data)
        data = json.loads(json.dumps(self.data))
        data["figure"]["mesh"]["weights"] = data["figure"]["mesh"]["weights"][:-8]
        with self.assertRaises(fd.FigureError):
            fd.parse_figure(data)
        self.assertIsNone(fd.parse_figure({"format": "ellipsdf-primitive-set"}))


if __name__ == "__main__":
    unittest.main()
