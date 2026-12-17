"""Body measurements <-> SMPL-X betas (smplx_measure) and their SMPL-X tab fields.

    .venv/Scripts/python.exe tools/smplx_measure_test.py

Needs the SMPL-X model files (approx_bench/third_party/smplx/models/smplx/);
without them only the hull test runs.
"""
from __future__ import annotations

import os
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import smplx_body  # noqa: E402
import smplx_measure as sm  # noqa: E402

HAVE_MODEL = all(smplx_body.model_available(gender=g) for g in smplx_body.GENDERS)


class HullTest(unittest.TestCase):
    def test_square_with_inner_and_duplicate_points(self):
        p = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [1, 0], [0.5, 0]], float)
        self.assertAlmostEqual(sm.hull_perimeter(p), 4.0)
        self.assertEqual(sorted(map(tuple, p[sm.convex_hull(p)])), [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_circle(self):
        a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        p = np.stack([np.cos(a), np.sin(a)], 1) * 0.3
        self.assertAlmostEqual(sm.hull_perimeter(p), 2 * np.pi * 0.3, places=3)


@unittest.skipUnless(HAVE_MODEL, "SMPL-X model files missing")
class MeasureTest(unittest.TestCase):
    def test_mean_bodies_are_human_sized(self):
        for g in smplx_body.GENDERS:
            v = sm.measure(g)
            self.assertTrue(150 < v["height"] < 190, (g, v))
            self.assertTrue(50 < v["weight"] < 100, (g, v))
            self.assertTrue(0.40 < v["inseam"] / v["height"] < 0.50, (g, v))
            self.assertTrue(70 < v["waist"] < v["hips"] < 120, (g, v))
            # Height matches the preview's bounding box.
            body = smplx_body.preview_body(g)
            self.assertAlmostEqual(v["height"], 100 * body["height_m"], places=1)

    def test_gradients_match_finite_differences(self):
        m = sm.measurer("female")
        b = np.random.default_rng(3).normal(size=smplx_body.NUM_BETAS)
        jac = m.jacobian(b)
        fd = np.stack([(m.measure(b + e * 1e-4) - m.measure(b - e * 1e-4)) / 2e-4
                       for e in np.eye(smplx_body.NUM_BETAS)], axis=1)
        np.testing.assert_allclose(jac, fd, atol=1e-3 * np.abs(fd).max())

    def test_beta0_is_size(self):
        """beta_0 changes the height by centimetres (its sign differs between the models)."""
        for g in smplx_body.GENDERS:
            m = sm.measurer(g)
            self.assertGreater(abs(m.measure([2.0])[sm.INDEX["height"]] - m.mean[sm.INDEX["height"]]), 5)

    def test_roundtrip_random_bodies(self):
        rng = np.random.default_rng(0)
        for g in smplx_body.GENDERS:
            for _ in range(3):
                truth = sm.measure(g, rng.normal(size=smplx_body.NUM_BETAS))
                _, reached = sm.betas_for(g, truth)
                for key in sm.KEYS:
                    self.assertAlmostEqual(reached[key], truth[key], delta=0.05, msg=(g, key))

    def test_longer_legs_same_height(self):
        mean = sm.measure("neutral")
        targets = dict(mean, inseam=mean["inseam"] + 4)
        weights = {k: 1.0 for k in sm.KEYS}
        weights.update(inseam=10.0, weight=0.0)
        betas, reached = sm.betas_for("neutral", targets, weights=weights)
        self.assertAlmostEqual(reached["inseam"], mean["inseam"] + 4, delta=0.2)
        for key in ("height", "arm", "shoulders", "chest", "waist", "hips"):
            self.assertAlmostEqual(reached[key], mean[key], delta=0.3, msg=key)
        self.assertLess(np.abs(betas).max(), 4.0)


@unittest.skipUnless(HAVE_MODEL, "SMPL-X model files missing")
class PanelMeasureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        import smplx_panel
        self.panel = smplx_panel.SmplxPanel()
        self.panel._autoload.setChecked(False)
        self.panel._preview()                 # measures the mean body

    def tearDown(self):
        self.panel.deleteLater()

    def field(self, key):
        return self.panel._m_spins[sm.INDEX[key]]

    def test_fields_follow_betas(self):
        self.assertTrue(self.panel._measures_box.isEnabled())
        self.assertAlmostEqual(self.field("height").value(), sm.measure("neutral")["height"], places=1)
        self.panel.set_betas([1.5])
        self.panel._preview()
        self.assertAlmostEqual(self.field("height").value(),
                               sm.measure("neutral", [1.5])["height"], places=1)

    def test_editing_leg_length_keeps_held_measurements(self):
        before = self.panel.measurements()
        self.field("inseam").setValue(round(before["inseam"] + 3, 1))
        self.panel._solve_timer.stop()
        self.panel._solve_measures()
        self.panel._preview()
        after = self.panel.measurements()
        self.assertAlmostEqual(after["inseam"], round(before["inseam"] + 3, 1), delta=0.2)
        self.assertAlmostEqual(after["height"], before["height"], delta=0.3)
        self.assertNotEqual(self.panel.betas().tolist(), [0.0] * smplx_body.NUM_BETAS)
        # The edit is not undone by the preview that follows it.
        self.assertAlmostEqual(self.field("inseam").value(), round(before["inseam"] + 3, 1), places=1)
        self.assertFalse(self.panel._m_status.isVisibleTo(self.panel))

    def test_weight_edit_frees_the_girths(self):
        w = self.panel.measure_weights(sm.INDEX["weight"])
        self.assertEqual([w[g] for g in ("chest", "waist", "hips")], [0.0, 0.0, 0.0])
        self.assertGreater(w["weight"], 1.0)
        self.assertEqual(self.panel.measure_weights(sm.INDEX["waist"])["weight"], 0.0)

    def test_set_measurements_from_code(self):
        self.panel.set_measurements({"height": 185.0, "weight": 85.0})
        reached = self.panel.measurements()
        self.assertAlmostEqual(reached["height"], 185.0, delta=0.3)
        self.assertAlmostEqual(reached["weight"], 85.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
