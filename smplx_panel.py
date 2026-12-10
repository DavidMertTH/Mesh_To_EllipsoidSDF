"""SMPL-X tab: build a parametric body as a rig and load it into EllipSDF.

Gender and the first 10 shape coefficients (betas) define the body.

* Every change is shown at once: the panel evaluates the body (~5 ms) and
  emits ``previewReady`` with the bind mesh and joints, which the main window
  draws in the 3-D view without touching the loaded model.
* "Build & load" creates the rig (:func:`smplx_body.build_rig`: T-pose bind
  mesh, 55 joints with Mixamo names, LBS weights, joint limits, pose presets)
  and emits ``rigReady``; the main window opens it in rig mode like an FBX,
  which also recomputes the SDF.  With "Auto-load" this happens by itself
  once the sliders have rested for a moment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

import smplx_body

BETA_RANGE = 3.0          # slider range +-3 standard deviations
SLIDER_STEPS = 300        # 0.01 per step
PREVIEW_DELAY_MS = 15     # coalesce slider events into one evaluation per frame
AUTOLOAD_DELAY_MS = 700   # rest time before the (heavier) rig + SDF reload


class SmplxPanel(QtWidgets.QWidget):
    """Settings for one SMPL-X body."""

    previewReady = QtCore.Signal(object)       # dict from smplx_body.preview_body
    rigReady = QtCore.Signal(object, str)      # RiggedMesh, display label

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model_dir = smplx_body.DEFAULT_MODEL_DIR
        self._sliders: list[QtWidgets.QSlider] = []
        self._value_labels: list[QtWidgets.QLabel] = []
        self._touched = False      # no preview until the user changes something

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        model_row = QtWidgets.QHBoxLayout()
        self._model_label = QtWidgets.QLabel()
        self._model_label.setWordWrap(True)
        browse = QtWidgets.QPushButton("Model folder…")
        browse.clicked.connect(self._choose_model_dir)
        model_row.addWidget(self._model_label, 1)
        model_row.addWidget(browse)
        root.addLayout(model_row)

        form = QtWidgets.QFormLayout()
        self._gender = QtWidgets.QComboBox()
        for g in smplx_body.GENDERS:
            self._gender.addItem(g.capitalize(), g)
        self._gender.currentIndexChanged.connect(self._on_changed)
        form.addRow("Gender", self._gender)
        root.addLayout(form)

        betas_box = QtWidgets.QGroupBox("Shape (betas, in standard deviations)")
        grid = QtWidgets.QGridLayout(betas_box)
        hints = {0: "size", 1: "girth"}
        for i in range(smplx_body.NUM_BETAS):
            name = QtWidgets.QLabel(f"β{i}" + (f"  ({hints[i]})" if i in hints else ""))
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(-SLIDER_STEPS, SLIDER_STEPS)
            slider.setValue(0)
            value = QtWidgets.QLabel("+0.00")
            value.setMinimumWidth(42)
            value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            slider.valueChanged.connect(lambda _v, k=i: self._on_slider(k))
            grid.addWidget(name, i, 0)
            grid.addWidget(slider, i, 1)
            grid.addWidget(value, i, 2)
            self._sliders.append(slider)
            self._value_labels.append(value)
        buttons = QtWidgets.QHBoxLayout()
        reset = QtWidgets.QPushButton("Reset")
        reset.clicked.connect(self._reset)
        rnd = QtWidgets.QPushButton("Random")
        rnd.setToolTip("Draw betas from N(0, 1), clipped to ±2.5")
        rnd.clicked.connect(self._randomize)
        buttons.addWidget(reset)
        buttons.addWidget(rnd)
        buttons.addStretch(1)
        grid.addLayout(buttons, smplx_body.NUM_BETAS, 0, 1, 3)
        root.addWidget(betas_box)

        self._info = QtWidgets.QLabel()
        root.addWidget(self._info)

        self._autoload = QtWidgets.QCheckBox("Auto-load rig after changes")
        self._autoload.setChecked(True)
        self._autoload.setToolTip(
            "The 3-D view always follows the sliders.  With this on, the rig is also "
            "rebuilt and loaded (SDF included) once the sliders rest for "
            f"{AUTOLOAD_DELAY_MS} ms.  Loading replaces the current model and stops "
            "running fits.")
        root.addWidget(self._autoload)

        self._build_btn = QtWidgets.QPushButton("Build && load rig")
        self._build_btn.setToolTip(
            "Create the body in T-pose with 55 joints, LBS weights, joint limits and pose "
            "presets (A-pose, arms down, arms forward, walk, sit, relaxed hands, fist) and "
            "load it in rig mode.  The rig reproduces SMPL-X skinning without its "
            "pose-corrective blend shapes; jaw and eyes are locked.")
        self._build_btn.clicked.connect(self._build)
        root.addWidget(self._build_btn)

        note = QtWidgets.QLabel(
            "SMPL-X model: smpl-x.is.tue.mpg.de (non-commercial research licence). "
            "Eyeballs are removed and the mouth is closed so the body is watertight.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 11px;")
        root.addWidget(note)
        root.addStretch(1)

        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DELAY_MS)
        self._preview_timer.timeout.connect(self._preview)
        self._autoload_timer = QtCore.QTimer(self)
        self._autoload_timer.setSingleShot(True)
        self._autoload_timer.setInterval(AUTOLOAD_DELAY_MS)
        self._autoload_timer.timeout.connect(self._build)
        self._refresh_model_state()

    # ── state ────────────────────────────────────────────────────────────

    def betas(self) -> np.ndarray:
        return np.array([s.value() / SLIDER_STEPS * BETA_RANGE for s in self._sliders])

    def gender(self) -> str:
        return str(self._gender.currentData())

    def _available(self) -> bool:
        return smplx_body.model_available(self._model_dir, self.gender())

    def _refresh_model_state(self) -> None:
        ok = self._available()
        # Zero-width spaces after the separators let the path wrap; an
        # unbreakable path would set the minimum width of the whole tab group.
        ZWSP = chr(0x200B)
        shown = "".join(c + ZWSP if c in "/\\" else c for c in str(self._model_dir))
        self._model_label.setText(
            f"Model: {shown}" if ok else
            f"<b>SMPL-X model missing</b> in {shown}/{ZWSP}smplx/")
        self._model_label.setToolTip(str(self._model_dir))
        self._build_btn.setEnabled(ok)
        self._preview_timer.start()

    def _choose_model_dir(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Folder that contains smplx/SMPLX_NEUTRAL.npz", str(self._model_dir))
        if path:
            self._model_dir = Path(path)
            self._refresh_model_state()

    # ── changes ──────────────────────────────────────────────────────────

    def _on_changed(self, *_args) -> None:
        """Any parameter change: preview now, reload the rig once things rest."""
        self._touched = True
        self._preview_timer.start()
        if self._autoload.isChecked() and self._build_btn.isEnabled():
            self._autoload_timer.start()

    def _on_slider(self, k: int) -> None:
        self._value_labels[k].setText(f"{self.betas()[k]:+.2f}")
        self._on_changed()

    def _set_betas(self, values) -> None:
        for slider, v in zip(self._sliders, values):
            slider.blockSignals(True)
            slider.setValue(int(round(float(v) / BETA_RANGE * SLIDER_STEPS)))
            slider.blockSignals(False)
        for k in range(len(self._sliders)):
            self._value_labels[k].setText(f"{self.betas()[k]:+.2f}")
        self._on_changed()

    def _reset(self) -> None:
        self._set_betas(np.zeros(smplx_body.NUM_BETAS))

    def _randomize(self) -> None:
        self._set_betas(np.clip(np.random.default_rng().normal(size=smplx_body.NUM_BETAS), -2.5, 2.5))

    def _preview(self) -> None:
        if not self._available():
            self._info.setText("")
            return
        try:
            body = smplx_body.preview_body(self.gender(), self.betas(), self._model_dir)
        except Exception as exc:        # missing smplx package, broken file, ...
            self._info.setText(f"SMPL-X error: {exc}")
            return
        self._info.setText(f"Height {body['height_m']:.3f} m · arm span {body['span_m']:.3f} m")
        if self._touched:
            self.previewReady.emit(body)

    # ── build ────────────────────────────────────────────────────────────

    def _build(self) -> None:
        self._autoload_timer.stop()
        if not self._available():
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            rig = smplx_body.build_rig(self.gender(), self.betas(), model_dir=self._model_dir)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "SMPL-X", f"Could not build the body:\n{exc}")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.rigReady.emit(rig, smplx_body.body_label(self.gender(), self.betas()))
