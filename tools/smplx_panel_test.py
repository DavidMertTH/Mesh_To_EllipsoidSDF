"""SMPL-X panel: number fields, sliders and the beta list stay in step.

    .venv/Scripts/python.exe tools/smplx_panel_test.py

Runs without the SMPL-X model files (the panel then only skips the preview).
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets  # noqa: E402

import smplx_body  # noqa: E402
import smplx_panel  # noqa: E402
from smplx_panel import SLIDER_STEPS, BETA_RANGE, SmplxPanel, format_betas, parse_betas  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class ParseTest(unittest.TestCase):
    def test_separators_and_padding(self):
        np.testing.assert_allclose(parse_betas("0.5, -1.2;0 3", 10), [0.5, -1.2, 0, 3, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(parse_betas("[0.25 -0.125]", 10)[:3], [0.25, -0.125, 0])
        np.testing.assert_allclose(parse_betas("  ", 10), np.zeros(10))

    def test_errors(self):
        for bad in ("1, x", "6", "nan", ",".join(["1"] * 11)):
            with self.assertRaises(ValueError):
                parse_betas(bad, 10)

    def test_roundtrip(self):
        b = np.array([0.5, -1.25, 0, 3.125, -4.999, 0.01, 0, 0, 0, 2])
        self.assertEqual(format_betas(b), "0.5, -1.25, 0, 3.125, -4.999, 0.01, 0, 0, 0, 2")
        np.testing.assert_allclose(parse_betas(format_betas(b), 10), b)


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.panel = SmplxPanel()
        self.panel._autoload.setChecked(False)

    def tearDown(self):
        self.panel.deleteLater()

    def test_slider_to_field(self):
        self.panel._sliders[1].setValue(SLIDER_STEPS // 2)
        self.assertAlmostEqual(self.panel._spins[1].value(), BETA_RANGE / 2)
        self.assertAlmostEqual(self.panel.betas()[1], BETA_RANGE / 2)
        self.assertTrue(self.panel._list_edit.text().startswith("0, 1.5, 0"))

    def test_field_to_slider_beyond_range(self):
        self.panel._spins[0].setValue(4.321)
        self.assertEqual(self.panel._sliders[0].value(), SLIDER_STEPS)  # pinned at its end
        self.assertAlmostEqual(self.panel.betas()[0], 4.321)           # exact value kept
        self.panel._spins[0].setValue(-0.255)
        self.assertEqual(self.panel._sliders[0].value(), round(-0.255 / BETA_RANGE * SLIDER_STEPS))

    def test_list_apply(self):
        self.panel._list_edit.setText("1.5, -2.25, 0.125")
        self.panel._apply_list()
        np.testing.assert_allclose(self.panel.betas()[:4], [1.5, -2.25, 0.125, 0])
        self.assertEqual(self.panel._sliders[1].value(), -225)
        self.assertFalse(self.panel._list_error.isVisibleTo(self.panel))
        before = self.panel.betas().copy()
        self.panel._list_edit.setText("1, 9")
        self.panel._apply_list()
        np.testing.assert_allclose(self.panel.betas(), before)      # rejected, unchanged
        self.assertIn("outside", self.panel._list_error.text())

    def test_set_betas_and_build_uses_fields(self):
        captured = {}
        orig = smplx_body.build_rig

        def fake_build(gender, betas, **_kw):
            captured["betas"] = np.array(betas)
            return object()

        smplx_panel.smplx_body.build_rig = fake_build
        orig_avail = self.panel._available
        self.panel._available = lambda: True
        try:
            self.panel.set_betas([0.3, 4.5, -3.75])
            self.panel._build()
        finally:
            smplx_panel.smplx_body.build_rig = orig
            self.panel._available = orig_avail
        np.testing.assert_allclose(captured["betas"][:4], [0.3, 4.5, -3.75, 0])

    def test_noa_preset_sets_all_betas(self):
        combo = self.panel._preset
        self.assertEqual(combo.currentText(), "Custom")
        combo.setCurrentIndex(combo.findData("NOA"))
        combo.activated.emit(combo.currentIndex())
        np.testing.assert_allclose(
            self.panel.betas(), np.round(smplx_body.BETA_PRESETS["NOA"], 3), atol=1e-9)
        self.assertEqual(self.panel.betas()[2], -1.042)
        self.assertEqual(combo.currentText(), "NOA")
        self.panel._spins[0].setValue(1.0)                # edited by hand: no longer the preset
        self.assertEqual(combo.currentText(), "Custom")
        self.panel._list_edit.setText(format_betas(np.round(smplx_body.BETA_PRESETS["NOA"], 3)))
        self.panel._apply_list()                          # typed back in: recognized again
        self.assertEqual(combo.currentText(), "NOA")


class BodyIdTest(unittest.TestCase):
    def test_slider_ids_unchanged(self):
        """Three-decimal rounding gives the same ids as the former two-decimal one."""
        rng = np.random.default_rng(0)
        for _ in range(2000):
            b = rng.integers(-SLIDER_STEPS, SLIDER_STEPS + 1, 10) / SLIDER_STEPS * BETA_RANGE
            self.assertEqual(np.round(b, 2).tobytes(), smplx_body._rounded_betas(b).tobytes())

    def test_third_decimal_distinguishes(self):
        self.assertNotEqual(smplx_body.body_id("female", [0.125]), smplx_body.body_id("female", [0.12]))
        self.assertIn("+0.125", smplx_body.body_label("female", [0.125]))
        self.assertIn("+0.50", smplx_body.body_label("female", [0.5]))


if __name__ == "__main__":
    unittest.main()
