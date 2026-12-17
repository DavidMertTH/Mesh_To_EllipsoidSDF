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
* Body measurements (height, weight, leg length, arm length, shoulder width,
  chest, waist, hips; :mod:`smplx_measure`) are a second way to set the same
  betas: they always show the current body, and editing one solves for the
  betas that give it while the measurements marked "Hold" stay put (weight
  follows the girths and is not held by default).  Changing the betas
  directly updates the measurements.
* Every beta also has a number field (−5 … 5, three decimals) that stays in
  step with its slider; values beyond the slider's ±3 are kept exactly, the
  slider then sits at its end.  The "All" line takes or shows all betas at
  once as a list (``0.5, -1.2, 0, …``).
"""

from __future__ import annotations

from pathlib import Path

import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import smplx_body
import smplx_measure

BETA_RANGE = 3.0          # slider range +-3 standard deviations
SLIDER_STEPS = 300        # 0.01 per step
BETA_LIMIT = 5.0          # number fields and the list accept +-5 standard deviations
BETA_DECIMALS = 3
PREVIEW_DELAY_MS = 15     # coalesce slider events into one evaluation per frame
AUTOLOAD_DELAY_MS = 700   # rest time before the (heavier) rig + SDF reload
MEASURE_STEPS = 10        # measurement sliders: 0.1 cm / 0.1 kg per step
MEASURE_RANGE = 3.0       # slider range: mean +- 3 spreads (betas ~ N(0, 1))
MEASURE_LIMIT = 5.0       # number fields: mean +- 5 spreads
MEASURE_TOLERANCE = 0.3   # cm / kg: a held or edited measurement off by more is reported
EDIT_WEIGHT = 10.0        # the edited measurement counts 10x a held one
GIRTHS = ("chest", "waist", "hips")


def format_beta(v: float) -> str:
    """Shortest form with at most three decimals: 0.5, -1.25, 2, 0."""
    text = f"{round(float(v), BETA_DECIMALS):.{BETA_DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if float(text) == 0.0 else text


def format_betas(values) -> str:
    return ", ".join(format_beta(v) for v in values)


def parse_betas(text: str, count: int = 10, limit: float = BETA_LIMIT) -> np.ndarray:
    """Parse a beta list such as ``0.5, -1.2 0;3`` or ``[0.5 -1.2]``.

    Separators: comma, semicolon, whitespace.  Missing trailing betas are 0.
    Raises ``ValueError`` with a readable message for bad input.
    """
    cleaned = text.strip().strip("[]()").strip()
    if not cleaned:
        return np.zeros(count)
    parts = [t for t in re.split(r"[,;\s]+", cleaned) if t]
    if len(parts) > count:
        raise ValueError(f"{len(parts)} values given, at most {count} allowed")
    values = np.zeros(count)
    for i, t in enumerate(parts):
        try:
            v = float(t)
        except ValueError:
            raise ValueError(f"β{i}: '{t}' is not a number") from None
        if not np.isfinite(v) or abs(v) > limit:
            raise ValueError(f"β{i} = {t} is outside ±{limit:g}")
        values[i] = v
    return values


class SmplxPanel(QtWidgets.QWidget):
    """Settings for one SMPL-X body."""

    previewReady = QtCore.Signal(object)       # dict from smplx_body.preview_body
    rigReady = QtCore.Signal(object, str)      # RiggedMesh, display label

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model_dir = smplx_body.DEFAULT_MODEL_DIR
        self._sliders: list[QtWidgets.QSlider] = []
        self._spins: list[QtWidgets.QDoubleSpinBox] = []
        self._touched = False      # no preview until the user changes something
        self._m_sliders: list[QtWidgets.QSlider] = []
        self._m_spins: list[QtWidgets.QDoubleSpinBox] = []
        self._m_holds: list[QtWidgets.QCheckBox] = []
        self._m_targets: np.ndarray | None = None   # what the measurement fields ask for
        self._m_resync = True          # next preview: take the targets from the betas
        self._m_edited: int | None = None
        self._from_measures = False    # betas being set by the measurement solver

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
        self._preset = QtWidgets.QComboBox()
        self._preset.addItem("Custom", None)
        for name in smplx_body.BETA_PRESETS:
            self._preset.addItem(name, name)
        self._preset.setToolTip("Named body shape: sets all betas (gender stays as chosen)")
        self._preset.activated.connect(self._on_preset)
        form.addRow("Preset", self._preset)
        root.addLayout(form)

        root.addWidget(self._build_measures_box())

        betas_box = QtWidgets.QGroupBox("Shape (betas, in standard deviations)")
        grid = QtWidgets.QGridLayout(betas_box)
        hints = {0: "size", 1: "girth"}
        for i in range(smplx_body.NUM_BETAS):
            name = QtWidgets.QLabel(f"β{i}" + (f"  ({hints[i]})" if i in hints else ""))
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(-SLIDER_STEPS, SLIDER_STEPS)
            slider.setValue(0)
            spin = QtWidgets.QDoubleSpinBox()
            # Always a decimal point, independent of the system locale, so the
            # fields read like the list below and like numbers pasted from code.
            spin.setLocale(QtCore.QLocale.c())
            spin.setRange(-BETA_LIMIT, BETA_LIMIT)
            spin.setDecimals(BETA_DECIMALS)
            spin.setSingleStep(0.05)
            spin.setValue(0.0)
            spin.setKeyboardTracking(False)      # apply on Enter / focus-out, not per keystroke
            spin.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            spin.setMinimumWidth(72)
            spin.setMaximumWidth(96)
            spin.setToolTip(f"β{i}: type a value between −{BETA_LIMIT:g} and {BETA_LIMIT:g} "
                            f"(the slider covers ±{BETA_RANGE:g})")
            slider.valueChanged.connect(lambda _v, k=i: self._on_slider(k))
            spin.valueChanged.connect(lambda _v, k=i: self._on_spin(k))
            grid.addWidget(name, i, 0)
            grid.addWidget(slider, i, 1)
            grid.addWidget(spin, i, 2)
            self._sliders.append(slider)
            self._spins.append(spin)
        row = smplx_body.NUM_BETAS
        grid.addWidget(QtWidgets.QLabel("All"), row, 0)
        self._list_edit = QtWidgets.QLineEdit()
        self._list_edit.setPlaceholderText("e.g. 0.5, -1.2, 0, 0.3")
        self._list_edit.setToolTip(
            f"All betas at once, separated by commas, semicolons or spaces "
            f"(β0 first, up to {smplx_body.NUM_BETAS} values, each within ±{BETA_LIMIT:g}; "
            "missing ones are 0).  Press Enter or 'Apply' to use them.")
        self._list_edit.returnPressed.connect(self._apply_list)
        self._list_edit.textEdited.connect(lambda _t: self._set_list_error(""))
        list_row = QtWidgets.QHBoxLayout()
        list_row.addWidget(self._list_edit, 1)
        apply_btn = QtWidgets.QPushButton("Apply")
        apply_btn.clicked.connect(self._apply_list)
        copy_btn = QtWidgets.QPushButton("Copy")
        copy_btn.setToolTip("Copy all betas as a comma-separated list")
        copy_btn.clicked.connect(self._copy_list)
        list_row.addWidget(apply_btn)
        list_row.addWidget(copy_btn)
        grid.addLayout(list_row, row, 1, 1, 2)
        self._list_error = QtWidgets.QLabel()
        self._list_error.setStyleSheet("color: #d9534f;")
        self._list_error.setWordWrap(True)
        self._list_error.setVisible(False)
        grid.addWidget(self._list_error, row + 1, 0, 1, 3)
        buttons = QtWidgets.QHBoxLayout()
        reset = QtWidgets.QPushButton("Reset")
        reset.clicked.connect(self._reset)
        rnd = QtWidgets.QPushButton("Random")
        rnd.setToolTip("Draw betas from N(0, 1), clipped to ±2.5")
        rnd.clicked.connect(self._randomize)
        buttons.addWidget(reset)
        buttons.addWidget(rnd)
        buttons.addStretch(1)
        grid.addLayout(buttons, row + 2, 0, 1, 3)
        grid.setColumnStretch(1, 1)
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
        self._solve_timer = QtCore.QTimer(self)
        self._solve_timer.setSingleShot(True)
        self._solve_timer.setInterval(PREVIEW_DELAY_MS)
        self._solve_timer.timeout.connect(self._solve_measures)
        self._refresh_model_state()
        self._sync_list()

    def _build_measures_box(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Body measurements")
        box.setToolTip(
            "Set the body by real measurements.  Editing one finds the betas that give it, "
            "keeping the measurements marked 'Hold' as they are.  SMPL-X has only 10 shape "
            "coefficients, so not every combination exists: what could not be reached is "
            "listed below the fields.")
        grid = QtWidgets.QGridLayout(box)
        hold_head = QtWidgets.QLabel("Hold")
        hold_head.setToolTip("Keep this measurement when another one is edited")
        grid.addWidget(hold_head, 0, 3)
        for i, m in enumerate(smplx_measure.MEASURES):
            name = QtWidgets.QLabel(f"{m.label} ({m.unit})")
            name.setToolTip(m.tooltip)
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setToolTip(m.tooltip)
            spin = QtWidgets.QDoubleSpinBox()
            spin.setLocale(QtCore.QLocale.c())
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setKeyboardTracking(False)
            spin.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            spin.setMinimumWidth(72)
            spin.setMaximumWidth(96)
            spin.setToolTip(m.tooltip)
            hold = QtWidgets.QCheckBox()
            # Weight follows the girths (it is their volume); holding it against
            # an edited girth asks for a body SMPL-X does not have.
            hold.setChecked(m.key != "weight")
            hold.setToolTip(f"Keep {m.label.lower()} when another measurement is edited")
            slider.valueChanged.connect(lambda _v, k=i: self._on_measure_slider(k))
            spin.valueChanged.connect(lambda _v, k=i: self._on_measure_spin(k))
            grid.addWidget(name, i + 1, 0)
            grid.addWidget(slider, i + 1, 1)
            grid.addWidget(spin, i + 1, 2)
            grid.addWidget(hold, i + 1, 3, QtCore.Qt.AlignCenter)
            self._m_sliders.append(slider)
            self._m_spins.append(spin)
            self._m_holds.append(hold)
        self._m_status = QtWidgets.QLabel()
        self._m_status.setWordWrap(True)
        self._m_status.setStyleSheet("color: #d9534f;")
        self._m_status.setVisible(False)
        grid.addWidget(self._m_status, len(smplx_measure.MEASURES) + 1, 0, 1, 4)
        grid.setColumnStretch(1, 1)
        self._measures_box = box
        box.setEnabled(False)          # until the first preview measured the body
        return box

    # ── state ────────────────────────────────────────────────────────────

    def betas(self) -> np.ndarray:
        return np.array([s.value() for s in self._spins])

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

    def _on_preset(self, _index: int) -> None:
        name = self._preset.currentData()
        if name is not None:
            self._set_betas(smplx_body.BETA_PRESETS[name])

    def _sync_preset(self) -> None:
        """Show the preset whose betas are set (to the fields' three decimals), else 'Custom'."""
        current = np.round(self.betas(), BETA_DECIMALS)
        match = next((name for name, values in smplx_body.BETA_PRESETS.items()
                      if np.allclose(np.round(np.asarray(values, float), BETA_DECIMALS), current)), None)
        self._preset.blockSignals(True)
        self._preset.setCurrentIndex(max(0, self._preset.findData(match)) if match else 0)
        self._preset.blockSignals(False)

    def _on_changed(self, *_args) -> None:
        """Any parameter change: preview now, reload the rig once things rest."""
        if not self._from_measures:
            self._m_resync = True      # betas or gender set directly: measurements follow
        self._sync_preset()
        self._touched = True
        self._preview_timer.start()
        if self._autoload.isChecked() and self._build_btn.isEnabled():
            self._autoload_timer.start()

    @staticmethod
    def _slider_pos(v: float) -> int:
        """Slider position for a beta; values beyond ±BETA_RANGE pin it to its end."""
        return int(np.clip(round(float(v) / BETA_RANGE * SLIDER_STEPS), -SLIDER_STEPS, SLIDER_STEPS))

    def _on_slider(self, k: int) -> None:
        spin = self._spins[k]
        spin.blockSignals(True)
        spin.setValue(self._sliders[k].value() / SLIDER_STEPS * BETA_RANGE)
        spin.blockSignals(False)
        self._sync_list()
        self._on_changed()

    def _on_spin(self, k: int) -> None:
        slider = self._sliders[k]
        slider.blockSignals(True)
        slider.setValue(self._slider_pos(self._spins[k].value()))
        slider.blockSignals(False)
        self._sync_list()
        self._on_changed()

    def _set_betas(self, values) -> None:
        values = np.zeros(len(self._spins)) if values is None else np.asarray(values, float)
        for k, (slider, spin) in enumerate(zip(self._sliders, self._spins)):
            v = float(np.clip(values[k], -BETA_LIMIT, BETA_LIMIT)) if k < len(values) else 0.0
            for w in (slider, spin):
                w.blockSignals(True)
            spin.setValue(v)
            slider.setValue(self._slider_pos(v))
            for w in (slider, spin):
                w.blockSignals(False)
        self._sync_list()
        self._on_changed()

    def set_betas(self, values) -> None:
        """Set all betas from code (missing ones are 0, values clipped to ±BETA_LIMIT)."""
        self._set_betas(values)

    # ── list of all betas ────────────────────────────────────────────────

    def _sync_list(self) -> None:
        """Show the current betas in the list field (unless the user is typing there)."""
        if not self._list_edit.hasFocus() or not self._list_edit.isModified():
            self._list_edit.setText(format_betas(self.betas()))
            self._list_edit.setModified(False)
        self._set_list_error("")

    def _set_list_error(self, message: str) -> None:
        self._list_error.setText(message)
        self._list_error.setVisible(bool(message))

    def _apply_list(self) -> None:
        try:
            values = parse_betas(self._list_edit.text(), smplx_body.NUM_BETAS)
        except ValueError as exc:
            self._set_list_error(str(exc))
            return
        self._list_edit.setModified(False)
        self._set_betas(values)

    def _copy_list(self) -> None:
        QtGui.QGuiApplication.clipboard().setText(format_betas(self.betas()))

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
        self._update_measures()
        if self._touched:
            self.previewReady.emit(body)

    # ── measurements ─────────────────────────────────────────────────────

    def _measurer(self):
        return smplx_measure.measurer(self.gender(), str(self._model_dir))

    def measurements(self) -> dict[str, float]:
        """Measurements of the current body (cm / kg); empty without the model."""
        if not self._available():
            return {}
        return self._measurer().measure_dict(self.betas())

    def _set_measure_widgets(self, values) -> None:
        for slider, spin, v in zip(self._m_sliders, self._m_spins, values):
            for w in (slider, spin):
                w.blockSignals(True)
            spin.setValue(float(v))
            slider.setValue(int(round(float(v) * MEASURE_STEPS)))
            for w in (slider, spin):
                w.blockSignals(False)

    def _update_measures(self) -> None:
        """After a preview: follow the betas (if they were set directly), report misses."""
        try:
            m = self._measurer()
            values = m.measure(self.betas())
        except Exception as exc:
            self._measures_box.setEnabled(False)
            self._set_measure_status(f"Measurements unavailable: {exc}")
            return
        self._measures_box.setEnabled(True)
        if self._m_resync or self._m_targets is None:
            for slider, spin, mean, spread in zip(self._m_sliders, self._m_spins, m.mean, m.spread):
                lo, hi = mean - MEASURE_RANGE * spread, mean + MEASURE_RANGE * spread
                slider.blockSignals(True)
                slider.setRange(int(max(1.0, lo) * MEASURE_STEPS), int(hi * MEASURE_STEPS))
                slider.blockSignals(False)
                spin.blockSignals(True)
                spin.setRange(max(1.0, mean - MEASURE_LIMIT * spread), mean + MEASURE_LIMIT * spread)
                spin.blockSignals(False)
            self._m_targets = values.copy()
            self._m_edited = None
            self._m_resync = False
            self._set_measure_widgets(values)
        self._report_misses(values)

    def _report_misses(self, values) -> None:
        if self._m_targets is None:
            return
        misses = []
        for i, meas in enumerate(smplx_measure.MEASURES):
            asked = self._m_holds[i].isChecked() or i == self._m_edited
            if asked and abs(values[i] - self._m_targets[i]) > MEASURE_TOLERANCE:
                misses.append(f"{meas.label} {values[i]:.1f} (asked {self._m_targets[i]:.1f})")
        self._set_measure_status("Not reachable with 10 betas: " + ", ".join(misses) if misses else "")

    def _set_measure_status(self, message: str) -> None:
        self._m_status.setText(message)
        self._m_status.setVisible(bool(message))

    def _on_measure_slider(self, k: int) -> None:
        spin = self._m_spins[k]
        spin.blockSignals(True)
        spin.setValue(self._m_sliders[k].value() / MEASURE_STEPS)
        spin.blockSignals(False)
        self._measure_edited(k, spin.value())

    def _on_measure_spin(self, k: int) -> None:
        slider = self._m_sliders[k]
        slider.blockSignals(True)
        slider.setValue(int(round(self._m_spins[k].value() * MEASURE_STEPS)))
        slider.blockSignals(False)
        self._measure_edited(k, self._m_spins[k].value())

    def _measure_edited(self, k: int, value: float) -> None:
        if self._m_targets is None:
            return
        self._m_targets[k] = value
        self._m_edited = k
        self._solve_timer.start()

    def measure_weights(self, edited: int | None) -> dict[str, float]:
        """Solver weight per measurement: held 1, free 0, the edited one EDIT_WEIGHT."""
        keys = smplx_measure.KEYS
        weights = {key: 1.0 if hold.isChecked() else 0.0 for key, hold in zip(keys, self._m_holds)}
        if edited is not None:
            key = keys[edited]
            # Weight is the girths' volume: one of them moves with the other.
            if key == "weight":
                weights.update({g: 0.0 for g in GIRTHS})
            elif key in GIRTHS:
                weights["weight"] = 0.0
            weights[key] = EDIT_WEIGHT
        return weights

    def set_measurements(self, values: dict[str, float]) -> None:
        """Set measurements from code (``{key: cm or kg}``); the others are held as checked."""
        if self._m_targets is None:
            self._update_measures()
        if self._m_targets is None:
            return
        for key, v in values.items():
            self._m_targets[smplx_measure.INDEX[key]] = float(v)
        self._m_edited = None
        weights = self.measure_weights(None)
        weights.update({key: EDIT_WEIGHT for key in values})
        self._solve_measures(weights)

    def _solve_measures(self, weights: dict[str, float] | None = None) -> None:
        if self._m_targets is None or not self._available():
            return
        weights = weights or self.measure_weights(self._m_edited)
        targets = dict(zip(smplx_measure.KEYS, self._m_targets.tolist()))
        try:
            betas, values = self._measurer().solve(targets, weights, self.betas(), limit=BETA_LIMIT)
        except Exception as exc:
            self._set_measure_status(f"Could not solve for the measurements: {exc}")
            return
        # Measurements nobody asked for follow the body.
        for i, key in enumerate(smplx_measure.KEYS):
            if weights.get(key, 0.0) <= 0.0:
                self._m_targets[i] = values[i]
        self._set_measure_widgets(self._m_targets)
        self._from_measures = True
        try:
            self._set_betas(np.round(betas, BETA_DECIMALS))
        finally:
            self._from_measures = False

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
