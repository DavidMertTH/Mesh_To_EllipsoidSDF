"""Direct joint-function fit: torch geometry, export layout, bind-pose contract and app wiring."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PySide6 import QtCore, QtWidgets

import app_settings
import direct_fit_kernels as kernels
import direct_morph_fit as dmf
import primitive_set_io
from bone_ellipsoid_mapper import BoneLocalEllipsoids
from sdf_compute import SdfComputer
from pose_correctives import PoseCorrectiveLibrary
from skinning import deform_mesh
from main_window import MainWindow
from morph_error import pair_signed_distance
from rig_panel import RigModePanel
from rig_world_transform import RigWorldTransform
from skeleton import Pose
from joint_pose import JointPoseEdits
from tools.native_pose_ui_test import WindowHost, make_library, make_rig

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def hinge(rig, angle):
    edit = JointPoseEdits(rig.skeleton, Pose.t_pose())
    edit.set_axis(1, 2, angle)
    return edit.apply()


class DirectMorphFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = make_rig()
        cls.library = make_library(cls.rig)
        cls.poses = [Pose.t_pose()] + [hinge(cls.rig, a) for a in (-50, -20, 15, 40, 70, 85)]
        cls.data = dmf.build_pose_data(torch, cls.rig, cls.library.base, cls.library.base_pose, cls.poses,
                                       device=DEVICE, surface=300, near=300, wide=300, scale=.01, log=None)

    def fit(self):
        return dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose,
                                     optimize_centers=True, device=DEVICE)

    def test_signed_distance_matches_the_error_meter(self):
        rng = np.random.default_rng(0)
        p, r, e = rng.normal(0, 1, (2000, 3)), rng.uniform(.2, 2, (2000, 3)), rng.uniform(.1, 2, (2000, 2))
        got = dmf.sq_signed_distance(torch, torch.tensor(p), torch.tensor(r), torch.tensor(e), floor=1e-7)
        np.testing.assert_allclose(got.numpy(), pair_signed_distance(p, r, e), atol=1e-12)
        points = torch.tensor(p, dtype=torch.float32, requires_grad=True)
        dmf.sq_signed_distance(torch, points, torch.tensor(r, dtype=torch.float32),
                               torch.tensor(e, dtype=torch.float32)).sum().backward()
        self.assertTrue(torch.isfinite(points.grad).all())

    def test_exported_model_evaluates_like_the_training_forward(self):
        fit = self.fit()
        with torch.no_grad():
            fit.W.normal_(0, .05)
            fit.bias.normal_(0, .02)
        model = fit.to_model(self.data)
        transform = RigWorldTransform(self.rig.skeleton, self.library.base)
        with torch.no_grad():
            centers, rotations, log_r, log_e, _ = fit.posed(self.data, torch.arange(len(self.poses), device=DEVICE))
        for s, pose in enumerate(self.poses):
            local = model.evaluate(pose)
            c, r, q = transform.apply(local, transform.pose_map(pose))
            np.testing.assert_allclose(centers[s].cpu().numpy(), c, atol=1e-5)
            np.testing.assert_allclose(np.exp(log_r[s].cpu().numpy()), r, rtol=1e-5)
            mine = rotations[s].cpu().numpy()
            sign = np.sign(np.sum(mine * q, axis=1, keepdims=True))
            np.testing.assert_allclose(mine * sign, q, atol=1e-5)
            np.testing.assert_allclose(np.exp(log_e[s].cpu().numpy()), local.shape_exponents, rtol=1e-5)

    def test_candidates_keep_the_union_minimum(self):
        fit = self.fit()
        fit.refresh_candidates(self.data, k=1)
        with torch.no_grad():
            idx = torch.arange(len(self.poses), device=DEVICE)
            c, q, log_r, log_e, _ = fit.posed(self.data, idx)
            full, _ = dmf.union_distance(torch, self.data.points, c, q, log_r.exp(), log_e.exp())
            some, _ = dmf.union_distance(torch, self.data.points, c, q, log_r.exp(), log_e.exp(),
                                         self.data.candidates.long())
        torch.testing.assert_close(full, some)

    def test_training_lowers_the_error_and_keeps_the_bind_pose(self):
        fit = self.fit()
        fit.refresh_candidates(self.data)
        before = fit.validation(self.data, .01)
        after = fit.train(self.data, validation=self.data, scale=.01, steps=60, batch=4, lr=1e-2,
                          refresh_every=0, eval_every=20, log=None)
        self.assertLess(after, before)
        model = fit.to_model(self.data)
        bind = model.evaluate(self.library.base_pose)
        base = self.library.base
        np.testing.assert_allclose(bind.local_radii, base.local_radii, rtol=1e-6)
        np.testing.assert_allclose(bind.local_centers, base.local_centers, atol=1e-7)
        np.testing.assert_allclose(bind.shape_exponents, base.shape_exponents, rtol=1e-6)
        self.assertGreater(float(np.abs(model.deltas(self.poses[-1])).max()), 0)

    def test_stop_request_cancels_training(self):
        fit = self.fit()
        fit.refresh_candidates(self.data)
        with self.assertRaises(dmf.DirectFitCanceled):
            fit.train(self.data, scale=.01, steps=50, batch=2, should_stop=lambda: True, log=None)

    def test_validation_stats_measure_the_surface_error(self):
        fit = self.fit()
        fit.refresh_candidates(self.data)
        self.assertEqual(self.data.surface, 300)
        stats = fit.validation_stats(self.data, .01, batch=3)
        np.testing.assert_allclose(stats.loss, fit.validation(self.data, .01), rtol=1e-5)  # float32 batches
        with torch.no_grad():
            c, q, log_r, log_e, _ = fit.posed(self.data, torch.arange(len(self.poses), device=DEVICE))
            union, _ = dmf.union_distance(torch, self.data.points, c, q, log_r.exp(), log_e.exp())
        surface = union[:, :300].abs().cpu().numpy().astype(np.float64)
        np.testing.assert_allclose(stats.surface, surface.mean(axis=1), rtol=1e-5)
        self.assertAlmostEqual(stats.p95, float(np.percentile(surface, 95)), places=6)
        self.assertAlmostEqual(stats.mean, float(surface.mean()), places=6)

    def test_training_reports_progress_and_every_validation(self):
        fit = self.fit()
        fit.refresh_candidates(self.data)
        reports, validations = [], []
        best = fit.train(self.data, validation=self.data, scale=.01, steps=40, batch=4, lr=1e-2,
                         refresh_every=0, eval_every=15, log=None,
                         progress=lambda step, total, report: reports.append((step, total, report)),
                         evaluated=lambda step, stats, improved: validations.append((step, stats, improved)))
        self.assertEqual([step for step, _, _ in validations], [15, 30, 40])
        self.assertEqual([step for step, _, _ in reports], list(range(1, 41)))
        losses = [stats.loss for _, stats, _ in validations]
        self.assertEqual([improved for _, _, improved in validations],
                         [loss < min(losses[:i], default=np.inf) for i, loss in enumerate(losses)])
        self.assertAlmostEqual(best, min(losses))
        for step, total, report in reports:
            self.assertEqual(total, 40)
            self.assertTrue(np.isfinite(report.loss) and report.surface >= 0)
            seen = [stats.loss for s, stats, _ in validations if s <= step]
            self.assertEqual(report.best, min(seen, default=np.inf))

    def test_report_text_compares_with_no_morph(self):
        start = dmf.ValidationStats(1.0, np.array([.02, .02, .01]), .05)
        latest = dmf.ValidationStats(.5, np.array([.01, .01, .02]), .03)
        report = dmf.DirectFitReport(1200, 3000, start, latest, height=2.0, train_surface=.01, rate=40.0)
        self.assertEqual(report.better, 2)
        self.assertAlmostEqual(report.change, -20.0)
        self.assertAlmostEqual(report.remaining, 45.0)
        text = report.text()
        for part in ("step 1,200/3,000", "validation 0.667 % of height", "no morph 0.833 %", "−20 %",
                     "p95 1.500 %", "2/3 poses better", "40 steps/s", "~45 s left"):
            self.assertIn(part, text)
        self.assertIn("training poses 0.500 %", report.live_text())
        self.assertEqual(report.short_text(), "Joint functions · step 1,200/3,000 · −20 % vs. no morph")
        first = dmf.DirectFitReport(0, 3000, start, start, height=2.0, validated=True)
        self.assertIn("no morph 0.833 % of height on 3 validation poses", first.text())
        self.assertEqual(dmf._duration(185), "3 min 05 s")
        plateau = dmf.DirectFitReport(1850, 2050, start, latest, height=2.0, plateau=1750)
        self.assertIn("step 1,850/2,050 (plateau at 1,750, finishing)", plateau.short_text())

    def test_auto_stop_finishes_with_a_short_tail(self):
        """Once the best validation loss stalls, the fit runs ``stop_tail`` more steps and ends."""
        fit = self.fit()
        fit.refresh_candidates(self.data)
        reports, validations = [], []
        fit.train(self.data, validation=self.data, scale=.01, steps=400, batch=4, lr=1e-2,
                  refresh_every=0, eval_every=10, log=None, stop_window=20, stop_gain=.999, stop_tail=15,
                  progress=lambda step, total, report: reports.append((step, total)),
                  evaluated=lambda step, stats, improved: validations.append(step))
        # The first validation with one at least 20 steps before it (step 10) is step 30.
        self.assertEqual(fit.plateau_step, 30)
        self.assertEqual(fit.planned_steps, 45)
        self.assertEqual(validations, [10, 20, 30, 40, 45])
        self.assertEqual(reports[-1], (45, 45))
        self.assertTrue(all(total == 400 for step, total in reports if step < 30))
        rates = fit.learning_rates
        self.assertEqual(len(rates), 45)
        self.assertEqual(set(rates[:30]), {1e-2}, "constant until the plateau")
        self.assertTrue(np.all(np.diff(rates[30:]) < 0) and rates[-1] < 2e-3, "then a decay to the floor")

        late = self.fit()
        late.refresh_candidates(self.data)
        late.train(self.data, validation=self.data, scale=.01, steps=40, batch=4, lr=1e-2, refresh_every=0,
                   eval_every=10, log=None, stop_window=1000, stop_tail=10)
        self.assertIsNone(late.plateau_step)
        self.assertEqual(set(late.learning_rates[:30]), {1e-2})
        self.assertTrue(np.all(np.diff(late.learning_rates[30:]) < 0), "no plateau: decay over the last steps")
        never = self.fit()
        never.refresh_candidates(self.data)
        never.train(self.data, validation=self.data, scale=.01, steps=40, batch=4, lr=1e-2,
                    refresh_every=0, eval_every=10, log=None, stop_window=20, stop_gain=0.0)
        self.assertEqual((never.plateau_step, never.planned_steps), (None, 40), "the best loss never rises")

    def test_neural_functions_export_exactly_and_keep_the_bind_pose(self):
        fit = dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose,
                                    hidden=5, init_seed=3, device=DEVICE)
        pad = torch.repeat_interleave(fit._context_mask, 13, dim=1) == 0
        self.assertEqual(float(fit.W1.detach()[pad].abs().sum()), 0.0, "padding rows start at zero")
        with torch.no_grad():
            fit.W.normal_(0, .05)
            seen = fit.deltas(self.data.features).cpu().numpy()
        model = fit.to_model(self.data)
        self.assertEqual(model.hidden_units, 5)
        self.assertIn("neural, 5 hidden units", model.summary())
        for s, pose in enumerate(self.poses):
            np.testing.assert_allclose(model.deltas(pose), np.clip(seen[s], model._low, model._high), atol=2e-6)
        np.testing.assert_allclose(model.deltas(self.library.base_pose), 0, atol=1e-9)
        logs = np.stack([model.rotation_logs(pose) for pose in self.poses])
        index = int(np.argmax([len(c) for c in model.contexts]))
        np.testing.assert_allclose(model.primitive_deltas(index, logs),
                                   np.stack([model.deltas(pose)[index] for pose in self.poses]), atol=1e-12)

        with tempfile.TemporaryDirectory() as folder:
            path = primitive_set_io.save_primitive_set(Path(folder) / "neural.json", self.rig, self.library.base,
                                                       base_pose=self.library.base_pose, curves=model)
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            opened = primitive_set_io.load_primitive_set(self.rig, path)
        self.assertEqual((raw["curves"]["model"], raw["curves"]["hidden_units"]), ("joint_quaternion_mlp", 5))
        self.assertEqual(raw["curves"]["coefficient_count"], model.coefficient_count)
        self.assertEqual(opened.curves.hidden_units, 5)
        for pose in self.poses:
            np.testing.assert_allclose(opened.curves.deltas(pose), model.deltas(pose), atol=1e-7)

    def test_old_readers_refuse_neural_sets(self):
        """A reader without the tanh layer must not evaluate only the output layer."""
        fit = dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose,
                                    hidden=3, device=DEVICE)
        data = primitive_set_io.primitive_set_to_json(self.rig, self.library.base, base_pose=self.library.base_pose,
                                                      curves=fit.to_model(self.data))
        data["curves"]["model_version"] = 2
        with self.assertRaisesRegex(ValueError, "update the app"):
            primitive_set_io.primitive_set_from_json(self.rig, data)
        polynomial = primitive_set_io.primitive_set_to_json(self.rig, self.library.base,
                                                            base_pose=self.library.base_pose,
                                                            curves=self.fit().to_model(self.data))
        self.assertEqual(polynomial["curves"]["model"], "joint_quaternion_polynomial", "unchanged for polynomials")

    def test_neural_training_lowers_the_error(self):
        fit = dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose,
                                    hidden=8, device=DEVICE)
        fit.refresh_candidates(self.data)
        before = fit.validation(self.data, .01)
        after = fit.train(self.data, validation=self.data, scale=.01, steps=60, batch=4, lr=1e-2,
                          refresh_every=0, eval_every=20, log=None)
        self.assertLess(after, before)
        self.assertEqual(len(fit.parameters()), 3)
        np.testing.assert_allclose(fit.to_model(self.data).deltas(self.library.base_pose), 0, atol=1e-9)

    def test_motion_penalty_measures_size_scaled_surface_motion(self):
        fit = self.fit()
        n, scale = self.library.base.num_ellipsoids, .01
        d = torch.zeros((2, n, dmf.OUTPUTS), device=DEVICE)
        self.assertEqual(float(fit.motion_penalty(d, scale)), 0.0)
        size = float(fit._size[0])
        d[0, 0, 6] = .2                     # rotation: moves the surface by ~ size * 0.2
        d[1, 0, 9] = .5                     # exponent: a third as far per unit
        want = (size / scale) ** 2 * (.2 ** 2 + dmf.MOTION_EXPONENT_FACTOR ** 2 * .5 ** 2) / (2 * n)
        self.assertAlmostEqual(float(fit.motion_penalty(d, scale)) / want, 1.0, places=5)
        # The same delta costs a primitive twice the size four times as much.
        fit._size = fit._size * 2
        self.assertAlmostEqual(float(fit.motion_penalty(d, scale)) / want, 4.0, places=5)

    def test_motion_penalty_calms_the_functions(self):
        def trained(motion):
            fit = dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose,
                                        hidden=8, init_seed=3, device=DEVICE, fast=False)
            fit.refresh_candidates(self.data)
            before = fit.validation(self.data, .01)
            after = fit.train(self.data, validation=self.data, scale=.01, steps=60, batch=4, lr=1e-2,
                              refresh_every=0, eval_every=20, log=None, motion=motion)
            idx = torch.arange(len(self.poses), device=DEVICE)
            with torch.no_grad():
                *_, d = fit.geometry(self.data, idx, .01, with_deltas=True)
                return before, after, float(fit.motion_penalty(d, .01))

        before, free_loss, free_motion = trained(0.0)
        _, calm_loss, calm_motion = trained(1.0)
        self.assertLess(free_loss, before)
        self.assertLess(calm_loss, before)
        self.assertLess(calm_motion, .5 * free_motion)

    def test_exponent_trust_bounds_the_pose_deltas_and_the_export(self):
        fit = dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose, device=DEVICE,
                                    exponent_trust=1.25)
        with torch.no_grad():
            fit.W.normal_(0, 5.0)
        idx = torch.arange(len(self.poses), device=DEVICE)
        with torch.no_grad():
            d = fit.deltas(self.data.features[idx])
        bound = float(np.log(1.25))
        self.assertLessEqual(float(d[..., 9:11].abs().max()), bound + 1e-6)
        self.assertGreater(float(d[..., 9:11].abs().max()), .5 * bound, "the random weights reach the bound")
        model = fit.to_model(self.data)
        for pose in self.poses:
            ratio = model.evaluate(pose).shape_exponents / self.library.base.shape_exponents
            self.assertTrue(np.all(ratio <= 1.25 + 1e-4) and np.all(ratio >= 1 / 1.25 - 1e-4))
        free = dmf.DirectFunctionFit(torch, self.rig, self.library.base, self.library.base_pose, device=DEVICE)
        self.assertEqual(free.log_exponent_trust, 0.0)
        self.assertEqual(dmf.DirectFitSettings().exponent_trust, 0.0)
        with self.assertRaises(ValueError):
            dmf.DirectFitSettings(exponent_trust=-1.0)

    def test_tip_samples_catch_an_end_outside_the_skin(self):
        base = self.library.base
        long = BoneLocalEllipsoids(local_centers=base.local_centers, local_radii=base.local_radii * [4, 1, 1],
                                   local_rotations=base.local_rotations, bone_assignments=base.bone_assignments,
                                   attachment_joints=base.attachment_joints,
                                   attachment_weights=base.attachment_weights, primitive_type=base.primitive_type,
                                   shape_exponents=base.shape_exponents)
        data = dmf.build_pose_data(torch, self.rig, long, self.library.base_pose, self.poses[:3], device=DEVICE,
                                   surface=200, near=200, wide=200, scale=.01, log=None, keep_vertices=True)
        self.assertEqual(tuple(data.vertices.shape), (3, len(self.rig.vertices), 3))
        fit = dmf.DirectFunctionFit(torch, self.rig, long, self.library.base_pose, device=DEVICE)
        with self.assertRaises(ValueError):
            fit.mine_tips(self.data, .01)                     # no skinned meshes kept
        tips = fit.mine_tips(data, .01, slots=8, tolerance=1.0)
        self.assertEqual(tuple(tips.points.shape), (3, 8, 3))
        valid = tips.weight > 0
        self.assertTrue(bool(valid.any()), "the 0.6 m end pokes out of the skin")
        self.assertTrue(bool((tips.targets[valid] > .01).all()))
        idx = torch.arange(3, device=DEVICE)
        with torch.no_grad():
            c, q, log_r, log_e, _ = fit.posed(data, idx)
            union, _ = dmf.union_distance(torch, tips.points, c, q, log_r.exp(), log_e.exp())
            # Each probe sits at its primitive-local coordinates, its skin anchor lies |SDF| below it.
            prim = tips.prim
            R = dmf.quat_matrix(torch, torch.gather(q, 1, prim[..., None].expand(-1, -1, 4)))
            r = torch.gather(log_r.exp(), 1, prim[..., None].expand(-1, -1, 3))
            x = torch.einsum("smij,smj->smi", R, tips.local * r) + torch.gather(c, 1, prim[..., None].expand(-1, -1, 3))
            below = tips.anchor + tips.targets[..., None] * tips.normal
        self.assertTrue(bool((union[valid] < 1e-4).all()), "mined points lie in or on the primitive")
        self.assertLess(float((x - tips.points)[valid].abs().max()), 1e-4)
        self.assertLess(float((below - tips.points)[valid].abs().max()), 1e-4)
        fit.refresh_candidates(data)

        def tip_part():
            with torch.no_grad():
                fit.tip_weight = 0.0
                plain, _, _ = fit.geometry(data, idx, .01)
                fit.tip_weight = 1.0
                with_tips, _, _ = fit.geometry(data, idx, .01)
            return float(with_tips - plain)

        before_flight = tip_part()
        self.assertGreater(before_flight, 0.0)
        # Shrinking and flying away from the skin must not pay off: the probes move with the
        # primitive (fixed world points let a primitive escape the sample band, SMPL-X 2026-12-14).
        k = int(torch.argmax(tips.targets[0] * tips.weight[0]))
        i, n = int(tips.prim[0, k]), tips.normal[0, k]
        data.offset[:, i] += 3.0 * float(log_r[0, i].exp().max()) * n
        fit._base_logr[i] += float(np.log(.3))
        self.assertGreater(tip_part(), before_flight)
        # A second round rewrites the same tensors (a captured step keeps reading them).
        before = tips.points.data_ptr()
        self.assertIs(fit.mine_tips(data, .01, slots=8), tips)
        self.assertEqual(tips.points.data_ptr(), before)
        self.assertEqual(tips.rounds, 2)
        # Remapping for another primitive set keeps the meshes, not the tips.
        remapped = dmf.remap_pose_data(data, self.rig, long)
        self.assertIs(remapped.vertices, data.vertices)
        self.assertIsNone(remapped.tips)

    def test_settings_check_form_and_auto_stop(self):
        self.assertEqual(dmf.DirectFitSettings().motion, 0.0)
        with self.assertRaises(ValueError):
            dmf.DirectFitSettings(motion=-1.0)
        self.assertTrue(dmf.DirectFitSettings().auto_stop)
        with self.assertRaises(ValueError):
            dmf.DirectFitSettings(hidden=-1)
        with self.assertRaises(ValueError):
            dmf.DirectFitSettings(stop_gain=1.0)

    def test_buried_skin_is_detected(self):
        """Skin of one sphere inside another (like an LBS fold) is buried; the rest is visible."""
        from sdf_compute import SdfComputer

        def sphere(center, radius, rings=40, segments=80):
            theta = np.linspace(0, np.pi, rings + 1)[1:-1]
            phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
            t, p = np.meshgrid(theta, phi, indexing="ij")
            ring = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3)
            verts = np.vstack([[0, 1, 0], ring, [0, -1, 0]]) * radius + center
            faces, last = [], len(verts) - 1
            row = lambda r, s: 1 + r * segments + s % segments  # noqa: E731
            for s in range(segments):
                faces.append([0, row(0, s + 1), row(0, s)])
                faces.append([last, row(rings - 2, s), row(rings - 2, s + 1)])
                for r in range(rings - 2):
                    a, b, c, d = row(r, s), row(r, s + 1), row(r + 1, s), row(r + 1, s + 1)
                    faces += [[a, b, d], [a, d, c]]
            # A random turn keeps the sign rays from grazing the regular grid's edges.
            turn = np.linalg.qr(np.random.default_rng(int(radius * 10)).normal(size=(3, 3)))[0]
            return (verts - center) @ turn.T + center, np.asarray(faces)

        va, fa = sphere(np.zeros(3), 1.0)
        vb, fb = sphere(np.array([1.2, 0, 0]), .8)
        verts = np.vstack([va, vb]).astype(np.float32)
        faces = np.vstack([fa, fb + len(va)]).astype(np.int32)
        computer = SdfComputer(device=DEVICE, winding_sign=True)
        computer.set_mesh(verts, faces)
        # Inside both spheres (the overlap of a fold) is inside.
        self.assertLess(float(computer.query_points(np.array([[.7, 0, 0]], np.float32))[0]), 0)
        rng = np.random.default_rng(0)
        normals = rng.normal(size=(4000, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        points = normals * .999                   # on sphere A, just inside its faceted surface
        inside_b = np.linalg.norm(points - [1.2, 0, 0], axis=1)
        clear = np.abs(inside_b - .8) > .05       # away from where the spheres cross
        visible = dmf.visible_skin(computer, points, normals, .01)
        np.testing.assert_array_equal(visible[clear], (inside_b >= .8)[clear])
        self.assertGreater(int(np.sum(~visible[clear])), 100, "the test has buried points")

    def test_buried_samples_leave_the_loss_and_the_errors(self):
        self.assertEqual(tuple(self.data.keep.shape), tuple(self.data.points.shape[:2]))
        fit = self.fit()
        with torch.no_grad():
            fit.W.normal_(0, .05)
        fit.refresh_candidates(self.data)
        idx = torch.arange(len(self.poses), device=DEVICE)
        masked = dmf.PoseData(self.data.features, self.data.linear, self.data.offset, self.data.prefix,
                              self.data.points, self.data.targets, self.data.candidates, surface=300,
                              keep=torch.ones_like(self.data.targets))
        masked.keep[:, 150:300] = 0                # half of the skin and everything after it
        masked.keep[:, 450:] = 0
        kept = dmf.PoseData(self.data.features, self.data.linear, self.data.offset, self.data.prefix,
                            torch.cat([self.data.points[:, :150], self.data.points[:, 300:450]], 1),
                            torch.cat([self.data.targets[:, :150], self.data.targets[:, 300:450]], 1),
                            torch.cat([self.data.candidates[:, :150], self.data.candidates[:, 300:450]], 1),
                            surface=150)
        with torch.no_grad():
            got, _, _ = fit.geometry(masked, idx, .01)
            want, _, _ = fit.geometry(kept, idx, .01)
        torch.testing.assert_close(got, want)
        stats, reference = fit.validation_stats(masked, .01), fit.validation_stats(kept, .01)
        np.testing.assert_allclose(stats.surface, reference.surface, rtol=1e-6)
        self.assertAlmostEqual(stats.p95, reference.p95, places=7)


def several_primitives(count=6, seed=4):
    """Random superquadrics on both bones of ``make_rig`` (the library there has only one)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(count, 4))
    bones = rng.integers(0, 2, count)
    return BoneLocalEllipsoids(
        local_centers=np.c_[rng.uniform(-.1, .4, count), rng.normal(0, .03, (count, 2))].astype(np.float32),
        local_radii=rng.uniform(.03, .12, (count, 3)).astype(np.float32),
        local_rotations=(q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
        bone_assignments=bones.astype(np.int32),
        attachment_joints=bones[:, None].astype(np.int32),
        attachment_weights=np.ones((count, 1), np.float32),
        primitive_type="superquadric",
        shape_exponents=rng.uniform(.4, 1.6, (count, 2)).astype(np.float32))


@unittest.skipUnless(DEVICE == "cuda", "the fast path needs CUDA")
class DirectFitFastPathTest(unittest.TestCase):
    """GPU fast path: fused Warp kernels, winner-only union, CUDA graph and batched sampling."""

    @classmethod
    def setUpClass(cls):
        cls.rig = make_rig()
        cls.base = several_primitives()
        cls.poses = [Pose.t_pose()] + [hinge(cls.rig, a) for a in (-50, -20, 15, 40, 70, 85)]
        cls.data = dmf.build_pose_data(torch, cls.rig, cls.base, Pose.t_pose(), cls.poses, device=DEVICE,
                                       surface=300, near=300, wide=300, scale=.01, log=None)

    def fit(self, **kw):
        return dmf.DirectFunctionFit(torch, self.rig, self.base, Pose.t_pose(), hidden=4, init_seed=1,
                                     device=DEVICE, **kw)

    def test_kernels_match_the_torch_distance(self):
        g = torch.Generator().manual_seed(0)
        B, P, N, K = 2, 700, 9, 4
        centers = (torch.randn(B, N, 3, generator=g) * .3).to(DEVICE).requires_grad_(True)
        rotations = torch.randn(B, N, 4, generator=g).to(DEVICE).requires_grad_(True)
        radii = (torch.rand(B, N, 3, generator=g) * .4 + .05).to(DEVICE).requires_grad_(True)
        exponents = (torch.rand(B, N, 2, generator=g) * 1.8 + .15).to(DEVICE).requires_grad_(True)
        points = (torch.randn(B, P, 3, generator=g) * .5).to(DEVICE)
        prims = (centers, rotations, radii, exponents)
        packed = dmf.pack_primitives(torch, *prims)
        with torch.no_grad():
            want = dmf.packed_distance(torch, points[:, :, None], packed[:, None])
            matrix = kernels.distance_matrix(torch, points, packed)
            full, _ = dmf.union_distance(torch, points, *prims)
        torch.testing.assert_close(matrix, want, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(want.min(-1).values, full, atol=1e-6, rtol=1e-5)  # == the einsum form

        candidates = torch.stack([torch.randperm(N, generator=g)[:K] for _ in range(B * P)]).reshape(B, P, K)
        candidates = candidates.to(DEVICE)
        local = torch.gather(want, 2, candidates)
        winner = kernels.candidate_argmin(torch, points, packed, candidates.to(torch.int16)).long()
        expected = torch.gather(candidates, 2, local.argmin(-1, keepdim=True))[..., 0]
        top2 = local.topk(2, dim=-1, largest=False).values
        clear = (top2[..., 1] - top2[..., 0]) > 1e-3        # no near-ties between the two evaluations
        self.assertGreater(int(clear.sum()), B * P // 2)
        torch.testing.assert_close(winner[clear], expected[clear])

        def grads(fn):
            for t in prims:
                t.grad = None
            value, _ = fn(torch, points, *prims, candidates)
            (value * torch.linspace(-1, 2, P, device=DEVICE)).sum().backward()
            return value.detach(), [t.grad.clone() for t in prims]

        v0, g0 = grads(lambda *a: dmf.union_distance(*a[:-1], a[-1]))
        v1, g1 = grads(lambda *a: dmf.winner_union_distance(*a[:-1], a[-1].to(torch.int16)))
        torch.testing.assert_close(v1, v0, atol=1e-6, rtol=1e-5)
        for a, b in zip(g1, g0):
            # Sums of ~700 float32 terms of both signs: compare as a whole, not per entry.
            self.assertLess(float((a - b).norm() / b.norm()), 1e-4)

    def test_fast_fit_equals_the_plain_fit(self):
        plain, fast = self.fit(fast=False), self.fit()
        self.assertEqual((plain.fast, fast.fast), (False, True))
        with torch.no_grad():
            plain.W.normal_(0, .05)
            fast.W.copy_(plain.W)
        torch.testing.assert_close(fast.W1, plain.W1)
        plain.refresh_candidates(self.data, k=4)
        want = self.data.candidates.long().sort(-1).values
        fast.refresh_candidates(self.data, k=4)
        self.assertEqual(self.data.candidates.dtype, torch.int16)
        torch.testing.assert_close(self.data.candidates.long().sort(-1).values, want)
        idx = torch.arange(len(self.poses), device=DEVICE)
        results = []
        for fit in (plain, fast):
            for p in fit.parameters():
                p.grad = None
            geometry, union, log_r = fit.geometry(self.data, idx, .01)
            (geometry + fit.regularizer(log_r)).backward()
            results.append((geometry.detach(), union.detach(), [p.grad.clone() for p in fit.parameters()]))
        torch.testing.assert_close(results[1][0], results[0][0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(results[1][1], results[0][1], atol=1e-6, rtol=1e-5)
        for a, b in zip(results[1][2], results[0][2]):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
        a, b = fast.validation_stats(self.data, .01), plain.validation_stats(self.data, .01, batch=7)
        self.assertAlmostEqual(a.loss, b.loss, places=5)
        np.testing.assert_allclose(a.surface, b.surface, rtol=1e-5)

    def test_refresh_keeps_the_tensor_a_captured_step_reads(self):
        fit = self.fit()
        fit.refresh_candidates(self.data)
        pointer = self.data.candidates.data_ptr()
        with torch.no_grad():
            fit.W.normal_(0, .1)
        fit.refresh_candidates(self.data)
        self.assertEqual(self.data.candidates.data_ptr(), pointer)

    def test_hidden_weights_spare_visible_primitives(self):
        base = several_primitives()
        # One more primitive deep inside primitive 0: it never defines the surface.
        inner = BoneLocalEllipsoids(
            local_centers=np.r_[base.local_centers, base.local_centers[:1]],
            local_radii=np.r_[base.local_radii, base.local_radii[:1] * .3],
            local_rotations=np.r_[base.local_rotations, base.local_rotations[:1]],
            bone_assignments=np.r_[base.bone_assignments, base.bone_assignments[:1]],
            attachment_joints=np.r_[base.attachment_joints, base.attachment_joints[:1]],
            attachment_weights=np.r_[base.attachment_weights, base.attachment_weights[:1]],
            primitive_type="superquadric",
            shape_exponents=np.r_[base.shape_exponents, base.shape_exponents[:1]])
        data = dmf.build_pose_data(torch, self.rig, inner, Pose.t_pose(), self.poses, device=DEVICE,
                                   surface=300, near=300, wide=300, scale=.01, log=None)
        fit = dmf.DirectFunctionFit(torch, self.rig, inner, Pose.t_pose(), hidden=4, device=DEVICE)
        fit.refresh_candidates(data)
        weights = fit.hidden_weights(data).cpu().numpy()
        self.assertEqual(weights.shape, (inner.num_ellipsoids,))
        self.assertTrue(np.all((weights >= 0) & (weights <= 1)))
        self.assertAlmostEqual(float(weights[-1]), 1.0, places=6)
        winners = np.bincount(data.candidates[:, :data.surface, 0].long().reshape(-1).cpu().numpy(),
                              minlength=inner.num_ellipsoids)
        self.assertLess(float(weights[int(np.argmax(winners))]), 1.0)
        # Training with motion_hidden installs the weights; without it the penalty is uniform.
        fit.train(data, scale=.01, steps=4, batch=3, refresh_every=0, eval_every=4, log=None,
                  motion=1e-3, motion_hidden=True)
        np.testing.assert_allclose(fit.motion_scale.cpu().numpy(), weights, atol=1e-6)
        fit.train(data, scale=.01, steps=4, batch=3, refresh_every=0, eval_every=4, log=None, motion=1e-3)
        np.testing.assert_allclose(fit.motion_scale.cpu().numpy(), 1.0)

    def test_graph_replays_match_eager_steps(self):
        for motion in (0.0, 1e-3):          # the motion penalty must not break the capture
            with self.subTest(motion=motion):
                fits = []
                for graph in (False, True):
                    fit = self.fit()
                    fit.cuda_graph = graph
                    fit.refresh_candidates(self.data)
                    fit.train(self.data, scale=.01, steps=14, batch=3, lr=1e-2, refresh_every=5, eval_every=4,
                              log=None, motion=motion)
                    fits.append(fit)
                eager, graphed = fits
                self.assertEqual((eager.graph_replays, graphed.graph_replays), (0, 14 - dmf.GRAPH_WARMUP))
                self.assertTrue(graphed.cuda_graph, "the capture worked")
                np.testing.assert_allclose([h[1] for h in graphed.history], [h[1] for h in eager.history],
                                           rtol=1e-4)
                for a, b in zip(graphed.parameters(), eager.parameters()):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_batch_schedule_draws_one_choice_per_step(self):
        schedule = dmf._BatchSchedule(torch, np.random.default_rng(5), 7, 3, DEVICE)
        schedule.BLOCK = 4                            # crosses block boundaries
        rows = [schedule.next().cpu().numpy() for _ in range(10)]
        gen = np.random.default_rng(5)
        np.testing.assert_array_equal(rows, [gen.choice(7, size=3, replace=False) for _ in range(10)])

    def test_sampling_orients_flipped_faces_and_matches_the_mesh_sdf(self):
        # Ray parity: the winding number follows a flipped face (its jump turns with
        # the face), so only the parity sign makes the flip visible.
        rig = make_rig()
        computer = SdfComputer(device=DEVICE, winding_sign=False)
        computer.set_mesh(rig.vertices, rig.faces)
        before, unsure = dmf.outward_face_signs(computer, rig.vertices, rig.faces)
        self.assertFalse(unsure.any())
        rig.faces[0] = rig.faces[0][::-1].copy()
        computer.set_mesh(rig.vertices, rig.faces)
        after, unsure = dmf.outward_face_signs(computer, rig.vertices, rig.faces)
        np.testing.assert_array_equal(after, before * [-1, 1, 1, 1])
        self.assertFalse(unsure.any())
        data = dmf.build_pose_data(torch, rig, self.base, Pose.t_pose(), self.poses, device=DEVICE,
                                   surface=300, near=300, wide=300, scale=.01, log=None, winding_sign=False)
        # An inward normal would put the visibility probe inside: the convex mesh has no buried skin.
        self.assertEqual(float(data.keep.min()), 1.0)
        self.assertLess(float(data.targets[:, :300].abs().max()), 1e-5, "surface samples lie on the mesh")
        for s in (0, 4):
            verts = deform_mesh(rig.vertices, rig.skin_joints, rig.skin_weights,
                                rig.skeleton.compute_skin_matrices(self.poses[s]))
            computer.set_mesh(np.asarray(verts, np.float32), rig.faces)
            np.testing.assert_allclose(data.targets[s].cpu().numpy(),
                                       computer.query_points(data.points[s].cpu().numpy()), atol=1e-6)
        plain = dmf.build_pose_data(torch, rig, self.base, Pose.t_pose(), self.poses, device=DEVICE,
                                    surface=300, near=300, wide=300, scale=.01, log=None, fast=False)
        self.assertEqual(tuple(plain.points.shape), tuple(data.points.shape))
        torch.testing.assert_close(data.features, plain.features)
        torch.testing.assert_close(data.linear, plain.linear)


def box_mesh(lo, hi, first=0):
    """Closed box with outward winding: (vertices, faces offset by *first*)."""
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float32)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)
    return v, f + first


class ThinSamplingTest(unittest.TestCase):
    """Thickness-adaptive samples: face thickness, more samples on thin parts, offsets at their scale."""

    @classmethod
    def setUpClass(cls):
        bar_v, bar_f = box_mesh([0, 0, 0], [1, .1, .1])
        cube_v, cube_f = box_mesh([2, 0, 0], [3, 1, 1], first=8)
        cls.vertices, cls.faces = np.r_[bar_v, cube_v], np.r_[bar_f, cube_f]
        cls.bar = np.arange(len(cls.faces)) < 12

    def test_face_thickness_is_the_feature_diameter(self):
        t = dmf.face_thickness(self.vertices, self.faces, device=DEVICE)
        long_sides = np.zeros(len(self.faces), bool)
        long_sides[4:12] = True                                      # faces 0-3: the end caps (x = 0 and 1)
        # Cone rays run up to 1 / cos(THICKNESS_CONE) longer through a slab, or leave
        # early through a side wall near an edge.
        slab = 1 / np.cos(dmf.THICKNESS_CONE)
        self.assertTrue(np.all((t[long_sides] > .05) & (t[long_sides] < .1 * slab * 1.05)), t[long_sides])
        self.assertTrue(np.all(t[~self.bar] > .5), t[~self.bar])
        # An end cap of the bar sees the side walls through its cone, not the bar's length.
        self.assertTrue(np.all(t[:4] < .3), t[:4])

    def test_thin_parts_get_more_samples_and_narrow_offsets(self):
        thin = dmf.ThinSampling.from_mesh(self.vertices, self.faces, power=1.0, near=.1, wide=.5, device=DEVICE)
        rng = np.random.default_rng(0)
        _, _, face = dmf._surface_samples_weighted(self.vertices, self.faces, 20000, rng, thin.factor)
        tri = self.vertices[self.faces].astype(np.float64)
        area = .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        area_share = area[self.bar].sum() / area.sum()
        self.assertGreater(np.isin(face, np.flatnonzero(self.bar)).mean(), 3 * area_share)
        caps = thin.caps()
        self.assertTrue(np.isinf(caps[0]).all())
        np.testing.assert_allclose(caps[2], .5 * thin.thickness)
        off = dmf.ThinSampling.from_mesh(self.vertices, self.faces, power=0.0, device=DEVICE)
        np.testing.assert_array_equal(off.factor, 1)
        self.assertTrue(np.isinf(off.caps()).all())

    def test_both_samplers_narrow_the_offsets(self):
        rig = make_rig()
        base = make_library(rig).base
        poses = [Pose.t_pose(), hinge(rig, 40)]
        thin = dmf.ThinSampling.from_mesh(rig.vertices, rig.faces, power=1.0, near=.05, wide=.05, device=DEVICE)
        cap = float(.05 * thin.thickness.max())
        for fast in (True, False):
            wide = dmf.build_pose_data(torch, rig, base, Pose.t_pose(), poses, device=DEVICE, surface=200, near=200,
                                       wide=2000, scale=.05, log=None, fast=fast)
            narrow = dmf.build_pose_data(torch, rig, base, Pose.t_pose(), poses, device=DEVICE, surface=200,
                                         near=200, wide=2000, scale=.05, log=None, fast=fast, thin=thin)
            spread = float(narrow.targets[:, 400:].abs().max())
            self.assertLess(spread, 5 * cap, f"fast={fast}")
            self.assertGreater(float(wide.targets[:, 400:].abs().max()), 2 * spread, f"fast={fast}")
            self.assertLess(float(narrow.targets[:, :200].abs().max()), 1e-5, "surface samples lie on the mesh")

    def test_worker_settings_switch_thin_sampling(self):
        self.assertFalse(dmf.DirectFitSettings().thin)
        self.assertTrue(dmf.DirectFitSettings(thin_wide=.5).thin)
        with self.assertRaises(ValueError):
            dmf.DirectFitSettings(thin_power=3)


class MotionSplitTest(unittest.TestCase):
    """Motion-aware split: choose the primitives, halve them, refit the bind pose, remap the samples."""

    @classmethod
    def setUpClass(cls):
        cls.rig = make_rig()
        cls.base = several_primitives()

    def test_split_halves_along_the_longest_axis(self):
        base = self.base
        split = dmf.split_primitives(base, [3, 1])
        self.assertEqual(split.num_ellipsoids, base.num_ellipsoids + 2)
        keep = [0, 2, 4, 5]
        np.testing.assert_array_equal(split.local_centers[keep], base.local_centers[keep])
        np.testing.assert_array_equal(split.local_radii[keep], base.local_radii[keep])
        for i, j in ((1, 6), (3, 7)):                 # the first half replaces, the second is appended
            r = base.local_radii[i]
            axis = int(np.argmax(r))
            np.testing.assert_allclose((split.local_centers[i] + split.local_centers[j]) / 2,
                                       base.local_centers[i], atol=1e-6)
            q = base.local_rotations[i].astype(np.float64)
            x, y, z, w = q / np.linalg.norm(q)
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            along = R.T @ (split.local_centers[i] - base.local_centers[i])
            expected = np.zeros(3)
            expected[axis] = dmf.SPLIT_OFFSET * r[axis]
            np.testing.assert_allclose(along, expected, atol=1e-6, err_msg="moved along its own longest axis")
            radii = r.copy()
            radii[axis] *= dmf.SPLIT_LENGTH
            for k in (i, j):
                np.testing.assert_allclose(split.local_radii[k], radii, rtol=1e-6)
                np.testing.assert_array_equal(split.local_rotations[k], base.local_rotations[i])
                np.testing.assert_array_equal(split.shape_exponents[k], base.shape_exponents[i])
                self.assertEqual(split.bone_assignments[k], base.bone_assignments[i])
        self.assertIs(dmf.split_primitives(base, []), base)

    def test_choose_split_takes_mirror_twins_together(self):
        mass = np.array([5., 1., 4., 4.5, .5, 0.])
        partners = np.array([-1, 2, 1, 3, -1, -1])   # 1 and 2 are twins, 3 lies on the mirror plane
        self.assertEqual(dmf.choose_split(mass, partners, 2).tolist(), [0, 3])
        self.assertEqual(dmf.choose_split(mass, partners, 4).tolist(), [0, 1, 2, 3])
        self.assertEqual(dmf.choose_split(mass, partners, 3).tolist(), [0, 3, 4], "a pair that does not fit waits")
        self.assertEqual(dmf.choose_split(mass, partners, 10).tolist(), [0, 1, 2, 3, 4], "no error, no split")
        self.assertEqual((dmf.split_count(40, 207), dmf.split_count(40, 100), dmf.split_count(40, 1)), (40, 25, 0))

    def test_mirror_partners_pair_mirrored_primitives(self):
        # All on the root bone, which sits at the origin in the bind pose: world = local.
        centers = np.array([[-.3, 0, 0], [.3, 0, 0], [0, .1, 0], [.5, .2, 0], [-.31, .4, 0], [.31, .4, 0]],
                           np.float32)
        radii = np.array([[.1, .05, .05]] * 5 + [[.2, .05, .05]], np.float32)    # the last twin is bigger
        base = BoneLocalEllipsoids(
            local_centers=centers, local_radii=radii, local_rotations=np.tile([0, 0, 0, 1], (6, 1)).astype(np.float32),
            bone_assignments=np.zeros(6, np.int32), attachment_joints=np.zeros((6, 1), np.int32),
            attachment_weights=np.ones((6, 1), np.float32), primitive_type="superquadric",
            shape_exponents=np.ones((6, 2), np.float32))
        with mock.patch("bone_symmetry.detect_mirror_plane", return_value=(0, 0.0)):
            partners = dmf.mirror_partners(self.rig, base, Pose.t_pose())
        self.assertEqual(partners.tolist(), [1, 0, 2, -1, -1, -1])
        with mock.patch("bone_symmetry.detect_mirror_plane", return_value=None):
            self.assertEqual(dmf.mirror_partners(self.rig, base, Pose.t_pose()).tolist(), [-1] * 6)

    def test_remap_gives_the_pose_maps_of_the_new_base(self):
        poses = [Pose.t_pose(), hinge(self.rig, 40), hinge(self.rig, -30)]
        data = dmf.build_pose_data(torch, self.rig, self.base, Pose.t_pose(), poses, device=DEVICE,
                                   surface=50, near=50, wide=50, scale=.01, log=None)
        split = dmf.split_primitives(self.base, [2])
        remapped = dmf.remap_pose_data(data, self.rig, split)
        fresh = dmf.build_pose_data(torch, self.rig, split, Pose.t_pose(), poses, device=DEVICE,
                                    with_samples=False, log=None)
        for name in ("features", "linear", "offset", "prefix"):
            torch.testing.assert_close(getattr(remapped, name), getattr(fresh, name))
        self.assertIs(remapped.points, data.points)
        self.assertIs(remapped.keep, data.keep)
        self.assertIsNone(remapped.candidates)
        self.assertEqual(remapped.surface, data.surface)

    def test_bind_refit_fits_the_split_base_to_the_skin(self):
        split = dmf.split_primitives(self.base, [0, 1, 2])
        bind = dmf.build_pose_data(torch, self.rig, split, Pose.t_pose(), [Pose.t_pose()], device=DEVICE,
                                   surface=600, near=600, wide=600, scale=.01, seed=5, log=None)

        def error(base):
            fit = dmf.DirectFunctionFit(torch, self.rig, base, Pose.t_pose(), device=DEVICE)
            data = dmf.remap_pose_data(bind, self.rig, base)
            fit.refresh_candidates(data)
            return fit.validation_stats(data, .01).mean

        refit = dmf.refit_bind_pose(torch, self.rig, split, Pose.t_pose(), scale=.01, device=DEVICE, steps=150,
                                    samples=600, sets=2)
        self.assertEqual(refit.num_ellipsoids, split.num_ellipsoids)
        self.assertLess(error(refit), .8 * error(split))
        np.testing.assert_array_equal(refit.bone_assignments, split.bone_assignments)
        self.assertTrue(np.all((refit.shape_exponents >= .1) & (refit.shape_exponents <= 2)))
        with self.assertRaises(dmf.DirectFitCanceled):
            dmf.refit_bind_pose(torch, self.rig, split, Pose.t_pose(), scale=.01, device=DEVICE, steps=5,
                                samples=50, sets=1, should_stop=lambda: True)

    def test_bind_refit_can_keep_the_unsplit_primitives(self):
        # The motion split refits only its halves: an all-free refit made SMPL-X finger
        # SQs long and pointy (ε 0.6 -> 1.5) where its samples barely reach.
        split = dmf.split_primitives(self.base, [0])
        halves = [0, self.base.num_ellipsoids]
        refit = dmf.refit_bind_pose(torch, self.rig, split, Pose.t_pose(), scale=.01, device=DEVICE, steps=60,
                                    samples=400, sets=1, free=halves)
        others = np.setdiff1d(np.arange(split.num_ellipsoids), halves)
        for field in ("local_centers", "local_radii", "shape_exponents"):
            np.testing.assert_allclose(getattr(refit, field)[others], getattr(split, field)[others], atol=1e-6,
                                       err_msg=field)
        moved = np.abs(refit.local_radii[halves] - split.local_radii[halves]).max()
        self.assertGreater(moved, 1e-4, "the halves are refitted")
        self.assertTrue(dmf.DirectFitSettings().refit_split_only)


class DirectHost(WindowHost):
    """Real slots: PySide cannot deliver queued signals to ``__getattr__`` methods."""

    @QtCore.Slot(int, int, str)
    def _on_direct_fit_progress(self, done, total, message):
        MainWindow._on_direct_fit_progress(self, done, total, message)

    @QtCore.Slot(object)
    def _on_direct_fit_metrics(self, report):
        MainWindow._on_direct_fit_metrics(self, report)

    @QtCore.Slot(str)
    def _on_direct_fit_failed(self, message):
        MainWindow._on_direct_fit_failed(self, message)

    @QtCore.Slot()
    def _on_direct_fit_finished(self):
        MainWindow._on_direct_fit_finished(self)


class DirectFitWorkflowTest(unittest.TestCase):
    """Step 2 of the rig workflow with morph method "direct"."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.panel = RigModePanel(pose_dir=Path(self.temp.name))
        self.panel.setChecked(True)
        self.rig = make_rig()
        self.panel.set_rigged_mesh(self.rig)
        # Automatic saves must never touch the repository.
        patch = mock.patch.object(primitive_set_io, "DEFAULT_PRIMITIVE_SET_DIR", Path(self.temp.name) / "sets")
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        self.panel.deleteLater()
        self.app.processEvents()

    def host(self, library=None):
        host = DirectHost(self.panel, library)
        host._device = DEVICE
        self.addCleanup(host.deleteLater)
        return host

    def test_direct_is_the_default_method_and_switches_the_panel(self):
        panel = self.panel
        self.assertEqual(panel.morph_method, "direct")
        self.assertEqual(panel._btn_fit_morphs.text(), "2 · Fit Joint Functions")
        self.assertTrue(panel.is_setting_row_visible(panel._spin_function_poses))
        self.assertFalse(panel.is_setting_row_visible(panel._spin_morph_steps))
        panel.set_morph_method("keys")
        self.assertEqual(panel._btn_fit_morphs.text(), "2 · Fit Morph Poses")
        self.assertEqual(panel._btn_workflow.text(), "▶ Fit Base + Morph Poses")
        self.assertTrue(panel.is_setting_row_visible(panel._spin_morph_steps))
        self.assertFalse(panel.is_setting_row_visible(panel._spin_function_steps))
        keys = [key for key, _widget, _kind in panel.pose_tool_setting_specs()]
        for key in ("morph_method", "function_poses", "function_steps", "function_form", "function_auto_stop"):
            self.assertIn(key, keys)
        self.assertFalse(panel.is_setting_row_visible(panel._cmb_function_form))
        panel.set_morph_method("direct")
        self.assertTrue(panel.is_setting_row_visible(panel._chk_function_autostop))
        panel._spin_sweep_coverage.setValue(80)
        self.assertAlmostEqual(panel.direct_fit_values()["coverage"], .8)

    def test_step_two_follows_the_morph_method(self):
        host = self.host(make_library(self.rig))
        host._on_pose_corrective_fit_clicked = mock.Mock()
        with mock.patch.object(MainWindow, "_start_direct_function_fit") as direct:
            MainWindow._start_morph_stage(host)
            direct.assert_called_once_with(host)
            host._on_pose_corrective_fit_clicked.assert_not_called()
            self.panel.set_morph_method("keys")
            MainWindow._start_morph_stage(host)
            host._on_pose_corrective_fit_clicked.assert_called_once_with(force_full_window=True)
            host._api_job_id = "unity"
            self.panel.set_morph_method("direct")
            MainWindow._start_morph_stage(host)
            self.assertEqual(host._on_pose_corrective_fit_clicked.call_count, 2, "API jobs keep their keys")
            direct.assert_called_once()

    def test_centres_have_their_own_setting(self):
        """The pose-refit position lock is for key fits; the direct fit moves centres by default."""
        host = self.host(make_library(self.rig))
        self.assertTrue(app_settings.defaults()["direct_fit_position"])
        self.assertEqual(dmf.DirectFitSettings().poses, 1000)
        self.assertTrue(dmf.DirectFitSettings().optimize_centers)
        host._settings = {"pose_fit_position": False}
        settings = MainWindow._direct_fit_settings(host)
        self.assertTrue(settings.optimize_centers)
        self.assertEqual(settings.poses, self.panel._spin_function_poses.value())
        host._settings = {"pose_fit_position": True, "direct_fit_position": False}
        self.assertFalse(MainWindow._direct_fit_settings(host).optimize_centers)
        host._settings = {"pose_fit_scale": False}
        self.assertFalse(MainWindow._direct_fit_settings(host).optimize_radii, "other locks still apply")
        self.assertTrue(app_settings.defaults()["direct_fit_ignore_buried"])
        self.assertTrue(MainWindow._direct_fit_settings(host).ignore_buried)
        host._settings = {"direct_fit_ignore_buried": False}
        self.assertFalse(MainWindow._direct_fit_settings(host).ignore_buried)
        self.assertTrue(app_settings.defaults()["direct_fit_fast"])
        self.assertTrue(dmf.DirectFitSettings().fast)
        host._settings = {"direct_fit_fast": False}
        self.assertFalse(MainWindow._direct_fit_settings(host).fast)
        # The app calms hidden primitives by default (units of 1e-4); scripts keep it off.
        self.assertEqual(app_settings.defaults()["direct_fit_motion"], 3.0)
        settings = MainWindow._direct_fit_settings(host)
        self.assertAlmostEqual(settings.motion, 3e-4)
        self.assertTrue(settings.motion_hidden)
        self.assertEqual(dmf.DirectFitSettings().motion, 0.0)
        host._settings = {"direct_fit_motion": 0.0}
        self.assertEqual(MainWindow._direct_fit_settings(host).motion, 0.0)
        # The app bounds the exponent deltas and mines tip samples by default; scripts keep both off.
        self.assertEqual(app_settings.defaults()["direct_fit_exponent_trust"], 1.25)
        self.assertEqual(app_settings.defaults()["direct_fit_tip_weight"], 1.0)
        host._settings = {}
        settings = MainWindow._direct_fit_settings(host)
        self.assertEqual((settings.exponent_trust, settings.tip_weight), (1.25, 1.0))
        host._settings = {"direct_fit_exponent_trust": 0.0, "direct_fit_tip_weight": 0.0}
        settings = MainWindow._direct_fit_settings(host)
        self.assertEqual((settings.exponent_trust, settings.tip_weight), (0.0, 0.0))
        self.assertEqual(dmf.DirectFitSettings().tip_weight, 0.0)
        form = self.panel._cmb_function_form
        self.assertEqual(form.currentData(), 32, "32 units by default")
        self.assertEqual([form.itemData(i) for i in range(form.count())], [0, 16, 32])
        form.setCurrentIndex(form.findData(16))
        self.panel._chk_function_autostop.setChecked(False)
        settings = MainWindow._direct_fit_settings(host)
        self.assertEqual((settings.hidden, settings.auto_stop), (16, False))

    def run_fit(self, host):
        self.panel._spin_function_poses.setValue(20)
        self.panel._spin_function_steps.setValue(100)
        MainWindow._start_direct_function_fit(host)
        worker = host._pose_corrective_worker
        self.assertIsInstance(worker, dmf.DirectFunctionWorker)
        self.assertTrue(self.panel._pose_training_running)
        self.assertTrue(worker.wait(120000))
        return worker

    def test_direct_fit_installs_and_saves_the_joint_functions(self):
        library = make_library(self.rig)
        host = self.host(library)
        form = self.panel._cmb_function_form
        form.setCurrentIndex(form.findData(16))
        worker = self.run_fit(host)
        self.app.processEvents()           # deliver the queued finished signal
        self.assertEqual(worker.result.hidden_units, 16)
        self.assertIsNone(host._pose_corrective_worker)
        self.assertFalse(self.panel._pose_training_running)
        self.assertIs(host._pose_correctives, library, "keys of the same base stay for comparison")
        cached = host._joint_function
        self.assertIs(cached[0], library)
        self.assertIs(cached[2], worker.result)
        self.assertIs(MainWindow._joint_function_for(host, library), worker.result)
        self.assertEqual(self.panel.morph_model, "function")
        saved = Path(self.temp.name) / "sets" / "custom_mesh_joint_functions.json"
        self.assertTrue(saved.exists())
        opened = primitive_set_io.load_primitive_set(self.rig, saved)
        pose = hinge(self.rig, 70)
        np.testing.assert_allclose(opened.curves.evaluate(pose).local_radii,
                                   worker.result.evaluate(pose).local_radii, rtol=1e-5)
        np.testing.assert_allclose(worker.result.evaluate(Pose.t_pose()).local_radii,
                                   library.base.local_radii, rtol=1e-6)
        self.assertIn("direct fit", self.panel._lbl_function.text())
        self.assertIn("% of height", self.panel._lbl_function.text())
        self.assertEqual(opened.curves.hidden_units, 16, "the saved set keeps the chosen width")

    def test_direct_fit_reports_live_errors(self):
        """Analysis curves (training, validation, no-morph level) and the rig-panel readout."""
        host = self.host(make_library(self.rig))
        tracker = host._run_tracker
        texts = []
        self.panel.set_fit_live_text = mock.Mock(side_effect=lambda text: texts.append(text))
        worker = self.run_fit(host)
        self.app.processEvents()
        tracker.begin_run.assert_called_once()
        self.assertEqual(tracker.begin_run.call_args.kwargs["method"], "joint functions (direct)")
        (level, label), _ = tracker.set_reference.call_args
        self.assertEqual(label, "no morph")
        self.assertAlmostEqual(level, 100 * worker.start_stats.mean / worker.height)
        validated = [args[0] for args, _ in tracker.record_validation.call_args_list]
        self.assertEqual(validated, [0, 50, 100])
        self.assertEqual(tracker.record_validation.call_args_list[0].args[1], level)
        trained = [args[0] for args, _ in tracker.record_step.call_args_list]
        self.assertEqual(trained, list(range(1, 101)))
        tracker.finish_run.assert_called_once()
        self.assertTrue(any("validation poses" in text for text in texts))
        self.assertEqual(texts[-1], "", "the live readout is cleared when the fit ends")
        self.assertAlmostEqual(worker.best_stats.loss, worker.best_loss, msg="summary uses the kept coefficients")

    @unittest.skipUnless(DEVICE == "cuda", "three fits with a bind-pose refit are slow on the CPU")
    def test_motion_split_installs_the_larger_base_and_reruns_from_the_source(self):
        source = several_primitives()
        host = self.host(PoseCorrectiveLibrary(source, [], base_pose=Pose.t_pose()))
        self.assertEqual(self.panel._spin_function_split.value(), 40, "on by default")
        self.assertEqual(self.panel.direct_fit_values()["split"], 40)
        worker = self.run_fit(host)                  # 40 is capped at a quarter of 6 primitives: +1
        self.app.processEvents()
        base = self.panel.bone_local
        self.assertEqual(base.num_ellipsoids, 7)
        self.assertIs(base.motion_split_source, source)
        self.assertIs(worker.base, base)
        self.assertEqual(len(worker.split_indices), 1)
        self.assertIs(host._joint_function[0].base, base)
        self.assertEqual(len(worker.result.contexts), 7)
        self.assertIn("motion split: 1 primitives halved (6 → 7)", self.panel._lbl_function.text())

        again = self.run_fit(host)
        self.app.processEvents()
        self.assertIs(again.source_base, source, "a rerun starts from the unsplit base")
        self.assertEqual(self.panel.bone_local.num_ellipsoids, 7)

        self.panel._spin_function_split.setValue(0)
        self.run_fit(host)
        self.app.processEvents()
        self.assertIs(self.panel.bone_local, source, "off fits the unsplit base again")

    @unittest.skipUnless(DEVICE == "cuda", "the multi-pose rounds are slow on the CPU")
    def test_multi_pose_layout_installs_a_new_base_and_reruns_from_the_source(self):
        import multi_pose_base as mpb
        source = several_primitives()
        host = self.host(PoseCorrectiveLibrary(source, [], base_pose=Pose.t_pose()))
        panel = self.panel
        self.assertEqual(panel.direct_fit_values()["base_method"], "bind", "the bind-pose base is the default")
        self.assertTrue(panel.is_setting_row_visible(panel._cmb_base_method))
        self.assertIn("function_base_method", [key for key, _w, _k in panel.pose_tool_setting_specs()])
        panel._spin_function_split.setValue(0)
        method = panel._cmb_base_method
        method.setCurrentIndex(method.findData("multi_pose"))
        self.assertEqual(MainWindow._direct_fit_settings(host).base_method, "multi_pose")
        small = dict(poses=12, validation_poses=4, samples_per_kind=600, maintain=1, maintain_rounds=1,
                     maintain_every=30, steps=40, final_bind_refit=30, stop_window=0)
        with mock.patch.dict(mpb.PRESETS, {"multi_pose": {**mpb.PRESETS["multi_pose"], **small}}):
            worker = self.run_fit(host)
            self.app.processEvents()
            base = panel.bone_local
            self.assertIsNot(base, source)
            self.assertEqual(base.num_ellipsoids, source.num_ellipsoids, "the rounds keep the count")
            self.assertIs(base.motion_split_source, source)
            self.assertIsNotNone(worker.multi_pose_info)
            self.assertEqual(len(worker.multi_pose_info["rounds"]), 2)
            self.assertIs(host._joint_function[0].base, base)
            self.assertIn("multi-pose base layout", panel._lbl_function.text())
            np.testing.assert_allclose(base.attachment_weights.sum(1), 1, atol=1e-5)

            again = self.run_fit(host)
            self.app.processEvents()
            self.assertIs(again.source_base, source, "a rerun starts from the bind-pose base")
        method.setCurrentIndex(method.findData("bind"))
        self.run_fit(host)
        self.app.processEvents()
        self.assertIs(panel.bone_local, source, "bind pose fits the given base again")

    def test_stop_discards_the_running_fit(self):
        host = self.host(make_library(self.rig))
        self.panel._spin_function_steps.setValue(100000)
        MainWindow._start_direct_function_fit(host)
        worker = host._pose_corrective_worker
        MainWindow._stop_pose_corrective_fit(host)
        self.assertTrue(worker.isFinished())
        self.app.processEvents()
        self.assertIsNone(host._pose_corrective_worker)
        self.assertIsNone(worker.result)
        self.assertIsNone(getattr(host, "_joint_function", None))
        self.assertFalse(self.panel._pose_training_running)


if __name__ == "__main__":
    unittest.main()
