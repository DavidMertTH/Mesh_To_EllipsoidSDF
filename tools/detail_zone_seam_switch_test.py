"""One switch turns every detail-zone seam measure on or off."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import app_settings  # noqa: E402
import detail_zone_stage as stage  # noqa: E402
import detail_zones as dz  # noqa: E402
from main_window import MainWindow  # noqa: E402


class SeamSwitchTest(unittest.TestCase):
    def test_defaults_keep_every_seam_measure_on(self):
        effective = stage.seam_settings(app_settings.defaults())
        self.assertEqual(effective, dict(enabled=True, pad_vox=4.0, band_vox=stage.SEAM_BAND_VOX,
                                         closed_target=True, stitch_steps=300, morph_stitch_steps=100))

    def test_switch_off_disables_all_of_them(self):
        settings = dict(app_settings.defaults(), detail_zone_seams=False,
                        detail_zone_stitch_steps=500, detail_zone_pad_vox=6.0)
        effective = stage.seam_settings(settings)
        self.assertEqual(effective, dict(enabled=False, pad_vox=0.0, band_vox=0.0,
                                         closed_target=False, stitch_steps=0, morph_stitch_steps=0))

    def test_individual_settings_apply_while_on(self):
        settings = dict(app_settings.defaults(), detail_zone_closed_target=False,
                        detail_zone_morph_stitch_steps=0, detail_zone_pad_vox=2.5)
        effective = stage.seam_settings(settings)
        self.assertFalse(effective["closed_target"])
        self.assertEqual(effective["morph_stitch_steps"], 0)
        self.assertEqual(effective["pad_vox"], 2.5)
        self.assertEqual(effective["stitch_steps"], 300)

    def test_switch_is_a_window_setting_grouped_with_the_seam_settings(self):
        self.assertIn("detail_zone_seams", stage.SETTING_KEYS)
        self.assertEqual(MainWindow._optimizer_settings({"detail_zone_seams": False}), {})
        groups = dict(dict(app_settings.SETTINGS_SPEC)["Local fit"])
        keys = [f[0] for f in groups["Detail-zone seams"]]
        self.assertEqual(keys[0], "detail_zone_seams")
        self.assertTrue({"detail_zone_pad_vox", "detail_zone_closed_target",
                         "detail_zone_stitch_steps", "detail_zone_morph_stitch_steps"} <= set(keys))

    def test_no_seam_band_frees_no_main_fit_samples(self):
        zone = dz.DetailZone(index=0, lo=np.full(3, -1.0), hi=np.full(3, 1.0),
                             core_lo=np.full(3, -0.5), core_hi=np.full(3, 0.5),
                             vertex_indices=np.arange(1), area=1.0, median_diameter=0.1)
        points = np.array([[0.45, 0, 0], [0.0, 0, 0]], np.float32)
        values = np.array([-0.1, -0.2], np.float32)
        off = stage.seam_settings({"detail_zone_seams": False})["band_vox"]
        self.assertFalse(dz.seam_band_mask(points, values, [zone], off * 0.1).any())
        self.assertTrue(dz.seam_band_mask(points, values, [zone], 3.0 * 0.1).any())

    def test_seam_band_zero_means_off(self):
        self.assertEqual(stage.seam_settings({"detail_zone_seam_vox": 0.0})["band_vox"], 0.0)
        self.assertEqual(stage.seam_settings({"detail_zone_seam_vox": 1.5})["band_vox"], 1.5)
        self.assertEqual(stage.seam_settings({})["band_vox"], stage.SEAM_BAND_VOX)

    def test_carve_passes_the_joints_to_the_seam_band(self):
        from types import SimpleNamespace
        from sdf_samples import SdfSampleSet
        zone = dz.DetailZone(index=0, lo=np.full(3, -1.0), hi=np.full(3, 1.0),
                             core_lo=np.full(3, -0.5), core_hi=np.full(3, 0.5),
                             vertex_indices=np.arange(1), area=1.0, median_diameter=0.1)
        plan = SimpleNamespace(zones=[zone], settings={}, vertices=None)
        points = np.array([[0.45, 0, 0], [-0.45, 0, 0]], np.float32)
        samples = SdfSampleSet(points, np.array([-0.1, -0.1], np.float32), None, dx=0.1)
        grid = np.full((2, 2, 2), -0.1, np.float32)
        _g, kept = stage.carve_global_target(plan, grid, np.full(3, -1.0, np.float32), 0.1, samples)
        self.assertEqual(len(kept.points), 0)                           # both in the free band
        _g, kept = stage.carve_global_target(plan, grid, np.full(3, -1.0, np.float32), 0.1, samples,
                                             joints=np.array([[0.5, 0.0, 0.0]], np.float32))
        np.testing.assert_allclose(kept.points, points[:1])             # +x face: joint, sample kept


if __name__ == "__main__":
    unittest.main()
