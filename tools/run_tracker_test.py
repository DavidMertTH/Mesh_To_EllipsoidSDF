"""Run tracker: held-out curve, reference level, persistence and CSV of a run."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets

from run_tracker import RunRecord, RunTrackerPanel


class RunTrackerValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.panel = RunTrackerPanel(runs_dir=self.temp.name)
        self.addCleanup(self.panel.deleteLater)

    def test_validation_curve_and_reference_follow_the_run(self):
        panel = self.panel
        rec = panel.begin_run(mesh_name="m", method="joint functions (direct)", grid_n=0,
                              label="surface error")
        self.assertTrue(rec.name.endswith("· surface error"))
        panel.set_reference(0.13, "no morph")
        panel.record_validation(0, 0.13)
        panel.record_step(1, 0.12)
        panel.record_validation(50, 0.09)
        panel.record_validation(50, 0.5)            # repeated step: ignored
        panel.record_validation(60, float("nan"))   # not finite: ignored
        self.assertEqual((rec.val_steps, rec.val_losses), ([0, 50], [0.13, 0.09]))
        curve = panel._val_items[rec.run_id]
        self.assertEqual(list(curve.getData()[1]), [0.13, 0.09])
        line = panel._ref_items[rec.run_id]
        self.assertAlmostEqual(line.value(), 0.13)
        self.assertTrue(curve.isVisible() and line.isVisible())
        info = panel._info_text.toPlainText()
        for part in ("Best val:       0.090000", "no morph:       0.130000", "Grid N:         —"):
            self.assertIn(part, info)
        self.assertEqual(RunTrackerPanel.csv_text(rec).splitlines(),
                         ["step,loss,validation", "0,,0.13000000", "1,0.12000000,", "50,,0.09000000"])
        panel.finish_run(rec)
        panel.record_validation(70, 0.08)
        self.assertEqual(rec.val_steps, [0, 50], "a finished run accepts no points")

        rec.save(Path(self.temp.name))
        loaded = RunTrackerPanel(runs_dir=self.temp.name)
        self.addCleanup(loaded.deleteLater)
        again = next(r for r in loaded._runs if r.run_id == rec.run_id)
        self.assertEqual((again.val_steps, again.reference_loss), ([0, 50], 0.13))
        self.assertIn(rec.run_id, loaded._val_items)
        self.assertIn(rec.run_id, loaded._ref_items)

    def test_old_saved_runs_still_load(self):
        old = RunRecord.from_dict({"run_id": "r1", "steps": [1, 2], "losses": [1.0, .5]})
        self.assertEqual((old.val_steps, old.reference_loss), ([], None))
        self.assertEqual(RunTrackerPanel.csv_text(old), "step,loss\n1,1.00000000\n2,0.50000000")

    def test_delete_removes_the_extra_items(self):
        panel = self.panel
        rec = panel.begin_run()
        panel.set_reference(1.0, "no morph")
        panel.record_validation(1, 0.5)
        items = list(panel._plot.plotItem.items)
        self.assertIn(panel._ref_items[rec.run_id], items)
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            panel._on_delete()
        self.assertNotIn(rec.run_id, panel._val_items)
        self.assertNotIn(rec.run_id, panel._ref_items)


if __name__ == "__main__":
    unittest.main()
