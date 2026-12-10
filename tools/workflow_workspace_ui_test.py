"""Headless contracts for the workflow workspace widgets (workspace_ui).

The real ``MainWindow`` constructor initializes Warp, loads a mesh and starts
background work, so these tests exercise the workspace building blocks on
their own: step bar, segmented controls mirroring combos, presets, the
collapsible "Advanced" section and the analysis drawer.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets  # noqa: E402

from workspace_ui import (  # noqa: E402
    AnalysisDrawer, CollapsibleSection, FileDragChip, LiveFitStatus, PresetControl, StepBar,
    segmented_for_combo,
)


class WorkflowWorkspaceUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_step_bar_numbers_visible_steps_and_marks_done(self) -> None:
        bar = StepBar([("mesh", "Mesh", ""), ("fit", "Fit", ""),
                       ("motion", "Motion", ""), ("export", "Export", "")])
        self.addCleanup(bar.deleteLater)
        selected = []
        bar.stepSelected.connect(selected.append)
        self.assertEqual(bar.step_text("export"), "4  Export")
        bar.set_step_visible("motion", False)
        self.assertEqual(bar.visible_keys(), ["mesh", "fit", "export"])
        self.assertEqual(bar.step_text("export"), "3  Export")
        bar.set_done("mesh", True)
        self.assertEqual(bar.step_text("mesh"), "✓  Mesh")
        bar.set_current("motion")          # hidden steps cannot be selected
        self.assertIsNone(bar.current())
        bar.set_current("fit", emit=True)
        self.assertEqual(bar.current(), "fit")
        self.assertEqual(selected, ["fit"])

    def test_segments_mirror_their_combo_both_ways(self) -> None:
        combo = QtWidgets.QComboBox()
        self.addCleanup(combo.deleteLater)
        for text, data in (("Polynomial", 0), ("Neural · 16 units", 16),
                           ("Neural · 32 units", 32)):
            combo.addItem(text, data)
        combo.setCurrentIndex(2)
        seg = segmented_for_combo(combo, ["Polynomial", "Neural 16", "Neural 32"])
        self.addCleanup(seg.deleteLater)
        self.assertEqual(seg.currentIndex(), 2)
        seg.button(0).click()
        self.assertEqual(combo.currentData(), 0)
        combo.setCurrentIndex(1)
        self.assertEqual(seg.currentData(), 16)

    def test_preset_writes_value_and_shows_custom_values(self) -> None:
        spin = QtWidgets.QSpinBox()
        spin.setRange(100, 100000)
        spin.setValue(5000)
        hint = QtWidgets.QLabel()
        self.addCleanup(spin.deleteLater)
        self.addCleanup(hint.deleteLater)
        preset = PresetControl(
            spin, [("Fast", 3000, ""), ("Balanced", 5000, ""), ("Best", 8000, "")],
            hint=hint, describe=lambda value, name: f"{name}:{value}")
        self.addCleanup(preset.deleteLater)
        self.assertEqual(preset.currentIndex(), 1)
        preset.button(2).click()
        self.assertEqual(spin.value(), 8000)
        self.assertEqual(hint.text(), "Best:8000")
        spin.setValue(4321)
        self.assertEqual(preset.currentIndex(), -1)
        self.assertEqual(hint.text(), "Custom:4321")

    def test_advanced_section_starts_collapsed(self) -> None:
        section = CollapsibleSection("Advanced")
        self.addCleanup(section.deleteLater)
        knob = QtWidgets.QSpinBox()
        section.add_widget(knob)
        section.show()
        self.app.processEvents()
        self.assertFalse(section.is_expanded())
        self.assertFalse(knob.isVisible())
        section.set_expanded(True)
        self.assertTrue(knob.isVisible())

    def test_analysis_drawer_folds_to_its_tab_row(self) -> None:
        drawer = AnalysisDrawer()
        self.addCleanup(drawer.deleteLater)
        changes = []
        drawer.openChanged.connect(changes.append)
        drawer.add_page("dashboard", QtWidgets.QLabel("graphs"), "Progress")
        drawer.add_page("pose_error", QtWidgets.QLabel("error"), "Pose error")
        drawer.show()
        self.app.processEvents()
        self.assertFalse(drawer.is_open())
        self.assertEqual(drawer.maximumHeight(), drawer.header_height())
        drawer.show_page("pose_error", open_drawer=True)
        self.assertTrue(drawer.is_open())
        self.assertEqual(drawer.current_key(), "pose_error")
        self.assertGreater(drawer.maximumHeight(), drawer.header_height())
        drawer.set_open(False)
        self.assertEqual(changes, [True, False])

    def test_file_chip_drags_the_exported_file(self) -> None:
        chip = FileDragChip("Drag into Unity's Project window")
        self.addCleanup(chip.deleteLater)
        self.assertTrue(chip.isHidden())             # nothing exported yet
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "T-Pose.ellipsdf"
            path.write_text("{}", encoding="utf-8")
            chip.set_file(path)
            self.assertFalse(chip.isHidden())
            self.assertEqual(chip.path(), path)
            self.assertIn("T-Pose.ellipsdf", chip.toolTip())
            urls = chip.mime_data().urls()
            self.assertEqual([Path(u.toLocalFile()) for u in urls], [path])
            with mock.patch("workspace_ui.reveal_in_file_manager") as reveal:
                chip.reveal()
            reveal.assert_called_once_with(path)

    def test_live_status_hides_without_text(self) -> None:
        status = LiveFitStatus()
        self.addCleanup(status.deleteLater)
        status.set_status("Step 10 / 100", 0.1)
        self.assertFalse(status.isHidden())
        status.set_status("")
        self.assertTrue(status.isHidden())


if __name__ == "__main__":
    unittest.main()
