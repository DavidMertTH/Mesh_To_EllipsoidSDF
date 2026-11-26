"""Pose-refit trust regions are configurable in Settings and reach both refit paths."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import app_settings  # noqa: E402
from main_window import MainWindow  # noqa: E402
from pose_correctives import PoseCorrectiveWorker  # noqa: E402
from tools.native_pose_ui_test import make_library, make_rig  # noqa: E402

KEYS = ("parameter_center_trust_radius_factor", "parameter_radii_trust_factor")


def _corrective_kwargs(fit_kwargs):
    library = make_library(make_rig())
    seed = library.corrected_bone_local(library.keys[0])
    worker = SimpleNamespace(_fit_kwargs=dict(fit_kwargs, primitive_shape="superquadric"),
                             _sdf_blowup_fraction=0.0, _base=library.base)
    sdf = SimpleNamespace(grid=np.zeros((2, 2, 2), np.float32), origin=np.zeros(3, np.float32),
                          dx=1.0, n=2, thickness=None)
    return PoseCorrectiveWorker._optimizer_kwargs(
        worker, sdf, seed, np.eye(3, dtype=np.float32)[None], np.zeros((1, 3), np.float32),
        np.array([[0, 0, 0, 1]], np.float32))


class PoseFitTrustRegionSettingsTest(unittest.TestCase):
    def test_defaults_let_long_primitives_retract(self):
        defaults = app_settings.defaults()
        self.assertEqual(defaults["parameter_center_trust_radius_factor"], 1.75)
        self.assertEqual(defaults["parameter_radii_trust_factor"], 6.0)
        tab = dict(app_settings.SETTINGS_SPEC)["Pose refit"]
        self.assertEqual({f[0] for f in dict(tab)["Trust region"]}, set(KEYS))

    def test_settings_reach_the_pose_corrective_optimizer(self):
        forwarded = MainWindow._optimizer_settings({
            "parameter_center_trust_radius_factor": 3.0,
            "parameter_radii_trust_factor": 6.0,
        })
        self.assertEqual(forwarded, {"parameter_center_trust_radius_factor": 3.0,
                                     "parameter_radii_trust_factor": 6.0})
        kwargs = _corrective_kwargs(forwarded)
        # The seed trust region and the outer bound around the base both follow.
        self.assertEqual(kwargs["parameter_center_trust_radius_factor"], 3.0)
        self.assertEqual(kwargs["parameter_bound_center_radius_factor"], 3.0)
        self.assertEqual(kwargs["parameter_radii_trust_factor"], 6.0)
        self.assertEqual(kwargs["parameter_bound_radii_factor"], 6.0)

    def test_corrective_defaults_are_unchanged_without_settings(self):
        kwargs = _corrective_kwargs({})
        self.assertEqual(kwargs["parameter_center_trust_radius_factor"], 1.75)
        self.assertEqual(kwargs["parameter_radii_trust_factor"], 2.5)

    def test_fit_pose_options_follow_settings(self):
        self.assertEqual(MainWindow._pose_fit_trust_options(None),
                         {"parameter_center_trust_radius_factor": 1.75,
                          "parameter_radii_trust_factor": 6.0})
        self.assertEqual(
            MainWindow._pose_fit_trust_options({"parameter_radii_trust_factor": 0.0}),
            {"parameter_center_trust_radius_factor": 1.75,
             "parameter_radii_trust_factor": 0.0})
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                MainWindow._pose_fit_trust_options({"parameter_radii_trust_factor": bad})


if __name__ == "__main__":
    unittest.main()
