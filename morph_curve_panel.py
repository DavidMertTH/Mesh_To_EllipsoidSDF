"""Dockable joint-angle versus primitive-parameter plots from stored fits."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

from morph_curve_data import (MorphCurveSeries, build_morph_curve_series, fit_metrics,
                              function_slice, parameter_values)
import theme


PARAMETERS = (
    ("Exponents", "exponents", "Exponent", ("ε1", "ε2")),
    ("Scale / base", "scale", "Radius / base radius", ("X", "Y", "Z")),
    ("Radii (local)", "radii", "Local radius", ("X", "Y", "Z")),
    ("Position (local)", "position", "Local position", ("X", "Y", "Z")),
    ("Position Δ (local)", "position_delta", "Position Δ from base", ("X", "Y", "Z")),
    ("Rotation Δ (°)", "rotation", "Rotation Δ from base (°)", ("X", "Y", "Z")),
)
UNITS = {"rotation": "°"}
COLORS = ("#38a9ee", "#ef9d40", "#ab7bea")
NEUTRAL = "#a0a7b4"
SLICE_POINTS = 161
MIN_FUNCTION_KEYS = 5

FUNCTION_TIP = (
    "Show the fitted joint function of this primitive.\n\n"
    "Dashed line: the function swept along the selected joint axis while every\n"
    "other joint stays at the base pose (a slice through the function).\n"
    "Hollow rings: the function evaluated at each sample's full pose, which is\n"
    "what the preview shows. A filled dot inside its ring is hit exactly; the\n"
    "vertical gap between dot and ring is that pose's fit error.\n\n"
    "Dots may scatter around the dashed line although the function fits them\n"
    "well: the function also reads the other input joints, which vary between\n"
    "the sampled poses.")
METRIC_HEADERS = (
    ("Fit R²",
     "Fit R² (coefficient of determination) on the fitted poses:\n"
     "    R² = 1 − Σ(target − function)² / Σ(target − mean)²\n"
     "The share of this channel's variation across the poses that the function\n"
     "reproduces. 1 = every target hit, 0 = no better than a constant at the\n"
     "mean, below 0 = worse than that constant.\n"
     "Measured with the hollow rings (the function at each full pose), not with\n"
     "the dashed slice."),
    ("Held-out R²",
     "Held-out R² (leave-one-out): the same R², but every pose is predicted by\n"
     "a function fitted without that pose (exact closed form of the ridge fit).\n"
     "This is the honest score for poses the function has not seen. A large gap\n"
     "below Fit R² means the function memorizes the samples instead of\n"
     "generalizing (overfitting).\n"
     "Rough guide: above 0.9 very good, 0.7–0.9 usable, below 0.5 the function\n"
     "misses most of this channel's motion.\n"
     "A low score can also mean the targets are noise rather than motion: a\n"
     "rotation about a nearly round primitive's own axis, or a radius the surface\n"
     "barely constrains, hardly changes the shape, so the per-pose fits scatter\n"
     "freely. Check the surface error in the Pose Error dock before chasing it."),
    ("Held-out RMSE",
     "Held-out RMSE: the typical size of the leave-one-out miss, in the\n"
     "parameter's units (square root of the mean squared deviation).\n"
     "Unlike R² it shows how large the miss is in absolute terms; compare it\n"
     "with how much the targets themselves spread."),
    ("Max error",
     "Max error: the largest leave-one-out deviation over all poses, i.e. the\n"
     "worst single pose. Hover the value for the pose name and select that pose\n"
     "in the table to inspect it."),
)
UNDEFINED_TIP = "This channel does not change across the fitted poses, so R² is undefined."


def _number(value, unit=""):
    return "–" if not np.isfinite(value) else f"{value:.3g}{unit}"


def _share(value):
    return f"{max(value, 0.0) * 100:.0f} %"


class MorphCurvePanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rig = self._library = self._function = None
        self._series = MorphCurveSeries()
        self._check = None
        self._order = np.empty(0, dtype=int)
        self._fitted_values = self._held_values = None
        self._curves = []
        self._function_items = []
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        controls = QtWidgets.QGridLayout()
        self._joint = QtWidgets.QComboBox()
        self._primitive = QtWidgets.QComboBox()
        self._axis = QtWidgets.QComboBox()
        for label, value in (("Auto (largest range)", "auto"), ("Local X", "x"),
                ("Local Y", "y"), ("Local Z", "z"), ("Total angle (unsigned)", "total")):
            self._axis.addItem(label, value)
        self._parameter = QtWidgets.QComboBox()
        for label, value, _units, _channels in PARAMETERS:
            self._parameter.addItem(label, value)
        for row, (label, widget) in enumerate((("Joint", self._joint),
                ("Primitive", self._primitive), ("Angle axis", self._axis),
                ("Parameter", self._parameter))):
            widget.setMinimumContentsLength(12)
            widget.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            controls.addWidget(QtWidgets.QLabel(label), row, 0)
            controls.addWidget(widget, row, 1)
        layout.addLayout(controls)
        switches = QtWidgets.QHBoxLayout()
        self._all_primitives = QtWidgets.QCheckBox("All primitives")
        self._connect = QtWidgets.QCheckBox("Connect samples")
        self._show_function = QtWidgets.QCheckBox("Joint function")
        self._show_function.setChecked(True)
        self._show_function.setToolTip(FUNCTION_TIP)
        switches.addWidget(self._all_primitives)
        switches.addWidget(self._connect)
        switches.addWidget(self._show_function)
        switches.addStretch()
        layout.addLayout(switches)
        self._status = QtWidgets.QLabel()
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._function_info = QtWidgets.QLabel()
        self._function_info.setWordWrap(True)
        self._function_info.setToolTip(FUNCTION_TIP)
        layout.addWidget(self._function_info)
        self._metrics = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self._metrics)
        grid.setContentsMargins(0, 2, 0, 4)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(2)
        for column, (text, tip) in enumerate(METRIC_HEADERS, start=1):
            header = QtWidgets.QLabel(f"<b>{text}</b>")
            header.setToolTip(tip)
            header.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            grid.addWidget(header, 0, column)
        self._metric_labels = []
        for row in range(3):
            cells = [QtWidgets.QLabel() for _ in range(len(METRIC_HEADERS) + 1)]
            for column, cell in enumerate(cells):
                if column:
                    cell.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                grid.addWidget(cell, row + 1, column)
            self._metric_labels.append(cells)
        grid.setColumnStretch(len(METRIC_HEADERS) + 1, 1)
        layout.addWidget(self._metrics)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self._plot = pg.PlotWidget()
        self._plot.showGrid(x=True, y=True, alpha=.25)
        self._plot.setMinimumHeight(130)
        self._plot.setMenuEnabled(False)
        self._legend = self._plot.addLegend()
        self._selection = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(NEUTRAL, style=QtCore.Qt.DashLine))
        self._plot.addItem(self._selection)
        self._selection.hide()
        splitter.addWidget(self._plot)
        self._table = QtWidgets.QTableWidget()
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self._table.verticalHeader().hide()
        self._table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setStretchLastSection(True)
        splitter.addWidget(self._table)
        splitter.setSizes([300, 150])
        layout.addWidget(splitter, 1)
        self._detail = QtWidgets.QLabel("Select a sample to inspect its pose and values.")
        self._detail.setWordWrap(True)
        layout.addWidget(self._detail)
        hint = QtWidgets.QLabel("Stored fit samples; other joints may vary between poses. Connecting samples is a visual guide.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self._joint.currentIndexChanged.connect(self._populate_primitives)
        self._primitive.currentIndexChanged.connect(self._rebuild_series)
        self._all_primitives.toggled.connect(self._populate_primitives)
        self._axis.currentIndexChanged.connect(self._redraw)
        self._parameter.currentIndexChanged.connect(self._redraw)
        self._connect.toggled.connect(self._redraw)
        self._show_function.toggled.connect(self._redraw)
        self._table.itemSelectionChanged.connect(self._select_table_sample)
        self.apply_theme()
        self.set_source(None, None)

    def set_source(self, rig, library, function=None):
        """Show *library*'s samples; *function* is its fitted ``JointFunctionModel`` (optional)."""
        if function is not None and getattr(function, "library", None) is not library:
            function = None
        if rig is self._rig and library is self._library and self._joint.count():
            if function is not self._function:
                self._function = function
                self._rebuild_series()
            return
        previous = self._joint.currentData() if rig is self._rig else None
        had_library = self._library is not None
        self._rig, self._library, self._function = rig, library, function
        with QtCore.QSignalBlocker(self._joint):
            self._joint.clear()
            if rig is not None and rig.skeleton.num_bones:
                counts = (np.bincount(library.base.bone_assignments, minlength=rig.skeleton.num_bones)
                          if library is not None else np.zeros(rig.skeleton.num_bones, dtype=int))
                for index, bone in enumerate(rig.skeleton.bones):
                    self._joint.addItem(f"{bone.name.rsplit(':', 1)[-1]} ({counts[index]} primitives)", index)
                    self._joint.setItemData(index, bone.name, QtCore.Qt.ToolTipRole)
                initial = self._joint.findData(previous) if previous is not None else -1
                if initial >= 0 and not had_library and not counts[initial]:
                    initial = -1
                self._joint.setCurrentIndex(initial if initial >= 0 else int(np.argmax(counts)))
        available = rig is not None and library is not None
        for widget in (self._joint, self._primitive, self._axis, self._parameter, self._all_primitives,
                       self._connect, self._show_function):
            widget.setEnabled(available)
        self._populate_primitives()

    def _populate_primitives(self, *_):
        previous = self._primitive.currentData()
        with QtCore.QSignalBlocker(self._primitive):
            self._primitive.clear()
            if self._library is not None:
                for index, joint in enumerate(self._library.base.bone_assignments):
                    if self._all_primitives.isChecked() or joint == self._joint.currentData():
                        self._primitive.addItem(f"ID {index} · {self._library.base.primitive_type}", index)
                selected = self._primitive.findData(previous)
                self._primitive.setCurrentIndex(selected if selected >= 0 else 0)
        self._rebuild_series()

    def _rebuild_series(self, *_):
        joint, primitive = self._joint.currentData(), self._primitive.currentData()
        self._series = (build_morph_curve_series(self._rig.skeleton, self._library, joint, primitive)
                       if self._rig is not None and self._library is not None
                       and joint is not None and primitive is not None else MorphCurveSeries())
        self._check = None
        if self._function is not None and primitive is not None and self._series.samples:
            _targets, fitted, held_out = self._function.training_check(int(primitive))
            self._check = (fitted, held_out)
        self._redraw()

    # ── joint function ──
    def _to_values(self, parameter, deltas):
        base = self._series.samples[0]
        return parameter_values(parameter, *self._function.primitive_parameters(self._primitive.currentData(), deltas),
                                base.position, base.radii)

    def _function_values(self, parameter):
        """Fitted and held-out function values aligned with the samples, and the training-pose mask."""
        samples = self._series.samples
        fitted_rows, held_rows = self._check
        rows = {key: row for row, key in enumerate(self._function.key_indices)}
        fitted = np.full((len(samples), fitted_rows.shape[1]), np.nan)
        held = fitted.copy()
        mask = np.zeros(len(samples), dtype=bool)
        for index, sample in enumerate(samples):
            if sample.key_index < 0:
                fitted[index] = held[index] = 0.0            # the base pose is reproduced exactly
            elif sample.key_index in rows:
                fitted[index], held[index] = fitted_rows[rows[sample.key_index]], held_rows[rows[sample.key_index]]
                mask[index] = True
        return self._to_values(parameter, fitted), self._to_values(parameter, held), mask

    def _draw_function(self, parameter, axis, angles, values, channels):
        fitted, held, mask = self._function_values(parameter)
        self._fitted_values, self._held_values = fitted, held
        joint, primitive = self._joint.currentData(), self._primitive.currentData()
        dashed = axis != "total"
        if dashed:
            low, high = min(float(angles.min()), 0.0), max(float(angles.max()), 0.0)
            if high - low < 1.0:
                low, high = low - 10.0, high + 10.0
            pad = .05 * (high - low)
            theta = np.linspace(low - pad, high + pad, SLICE_POINTS)
            line = self._to_values(parameter, function_slice(self._function, joint, primitive, axis, theta))
        for channel in range(len(channels)):
            if dashed:
                self._add_function_item(pg.PlotDataItem(theta, line[:, channel], pen=pg.mkPen(
                    COLORS[channel], width=2, style=QtCore.Qt.DashLine)))
            rings = pg.PlotDataItem(angles[self._order], fitted[self._order, channel], pen=None, symbol="o",
                symbolSize=13, symbolBrush=pg.mkBrush(0, 0, 0, 0), symbolPen=pg.mkPen(COLORS[channel], width=1.5),
                data=list(range(len(self._order))))
            rings.sigPointsClicked.connect(self._select_plot_sample)
            self._add_function_item(rings)
        if dashed:
            self._add_function_item(pg.PlotDataItem([], [], name="function (slice)",
                pen=pg.mkPen(NEUTRAL, width=2, style=QtCore.Qt.DashLine)))
        ring = pg.PlotDataItem([], [], name="function at pose", pen=None, symbol="o")
        # The legend paints the scatter's own options, which empty data never updates.
        ring.scatter.setBrush(pg.mkBrush(0, 0, 0, 0))
        ring.scatter.setPen(pg.mkPen(NEUTRAL, width=1.5))
        ring.scatter.setSize(11)
        self._add_function_item(ring)
        names = [self._rig.skeleton.bones[j].name.rsplit(":", 1)[-1] for j in self._function.contexts[primitive]]
        info = (f"Joint function inputs: {', '.join(names) if names else 'none (constant)'} · "
                f"{int(mask.sum())} fitted poses.")
        if joint not in self._function.contexts[primitive]:
            info += " The selected joint is not an input of this function, so the dashed line is flat."
        if not dashed:
            info += " The dashed slice needs a signed axis (X, Y or Z)."
        self._function_info.setText(info)
        self._show_metrics(parameter, values[mask], fitted[mask], held[mask],
                           [s.name for s, keep in zip(self._series.samples, mask) if keep], channels)

    def _add_function_item(self, item):
        self._plot.addItem(item)
        self._function_items.append(item)

    def _show_metrics(self, parameter, targets, fitted, held, names, channels):
        metrics = fit_metrics(targets, fitted, held)
        unit = UNITS.get(parameter, "")
        self._metrics.setVisible(metrics.count >= 2)
        spread = targets.std(axis=0) if len(targets) else np.zeros(len(channels))
        for row, cells in enumerate(self._metric_labels):
            for cell in cells:
                cell.setVisible(row < len(channels))
                cell.clear()
                cell.setToolTip("")
            if row >= len(channels):
                continue
            name = channels[row]
            cells[0].setText(f'<span style="color:{COLORS[row]}">●</span> {name}')
            fit_r2, loo_r2 = metrics.r2[row], metrics.held_out_r2[row]
            cells[1].setText("–" if not np.isfinite(fit_r2) else f"{fit_r2:.3f}")
            cells[2].setText("–" if not np.isfinite(loo_r2) else f"{loo_r2:.3f}")
            cells[3].setText(_number(metrics.held_out_rmse[row], unit))
            cells[4].setText(_number(metrics.max_error[row], unit))
            if not np.isfinite(fit_r2):
                cells[1].setToolTip(UNDEFINED_TIP)
                cells[2].setToolTip(UNDEFINED_TIP)
            else:
                cells[1].setToolTip(
                    f"Fit R² = {fit_r2:.3f}: the function reproduces {_share(fit_r2)} of how {name} varies "
                    f"across the {metrics.count} fitted poses.\n\n" + METRIC_HEADERS[0][1])
                gap = ("\n\nThe gap to Fit R² ({:.2f}) points to overfitting: the function follows the "
                       "samples more closely than it generalizes.".format(fit_r2) if fit_r2 - loo_r2 > .15 else "")
                cells[2].setToolTip(
                    f"Held-out R² = {loo_r2:.3f}: on poses it was not fitted to, the function predicts "
                    f"{_share(loo_r2)} of how {name} varies.{gap}\n\n" + METRIC_HEADERS[1][1])
            cells[3].setToolTip(
                f"Held-out RMSE = {_number(metrics.held_out_rmse[row], unit)}: the typical miss on a pose the "
                f"function has not seen. The targets themselves spread by {_number(spread[row], unit)} "
                f"(standard deviation).\n\n" + METRIC_HEADERS[2][1])
            if metrics.count:
                cells[4].setToolTip(
                    f"Max error = {_number(metrics.max_error[row], unit)} at “{names[metrics.worst[row]]}”.\n\n"
                    + METRIC_HEADERS[3][1])

    def _function_unavailable_text(self):
        if self._library is None or not self._series.samples:
            return ""
        keys = sum(key.pose is not None for key in self._library.keys)
        if keys < MIN_FUNCTION_KEYS:
            return (f"No joint function: it needs at least {MIN_FUNCTION_KEYS} fitted pose keys "
                    f"(this fit has {keys}).")
        return "No joint function is available for this fit yet."

    # ── drawing ──
    def _redraw(self, *_):
        for curve in self._curves + self._function_items:
            self._plot.removeItem(curve)
        self._curves.clear()
        self._function_items.clear()
        self._fitted_values = self._held_values = None
        self._legend.clear()
        self._selection.hide()
        self._detail.setText("Select a sample to inspect its pose and values.")
        parameter = self._parameter.currentData()
        _label, _key, units, channels = next(p for p in PARAMETERS if p[1] == parameter)
        axis = self._series.resolved_axis(self._axis.currentData())
        self._plot.setLabel("bottom", "Joint angle / base (°) · " + ("total" if axis == "total" else axis.upper()))
        self._plot.setLabel("left", units)
        angles = self._series.angles(self._axis.currentData())
        values = self._series.values(parameter)
        self._order = np.argsort(angles, kind="stable")
        for channel, name in enumerate(channels):
            if not len(angles):
                break
            curve = self._plot.plot(angles[self._order], values[self._order, channel],
                name=name, pen=pg.mkPen(COLORS[channel], width=2) if self._connect.isChecked() else None,
                symbol="o",
                symbolSize=8, symbolBrush=COLORS[channel], symbolPen=COLORS[channel],
                data=list(range(len(self._order))))
            curve.sigPointsClicked.connect(self._select_plot_sample)
            self._curves.append(curve)
        self._metrics.hide()
        self._function_info.clear()
        if self._show_function.isChecked() and len(angles):
            if self._check is not None:
                self._draw_function(parameter, axis, angles, values, channels)
            else:
                self._function_info.setText(self._function_unavailable_text())
        self._function_info.setVisible(bool(self._function_info.text()))
        self._plot.enableAutoRange()
        self._fill_table(angles, values, channels)
        if self._rig is None:
            message = "Load a rigged model to inspect morph curves."
        elif self._library is None:
            message = "Train pose correctives or load a morph fit to see its captured curves."
        elif not self._series.samples:
            message = "No samples for this selection. Choose another joint or enable All primitives."
        else:
            message = f"{len(self._series.samples) - 1} fitted samples + base · ID {self._primitive.currentData()}"
            if self._series.skipped:
                message += f" · {self._series.skipped} skipped (missing pose/parameters or invalid values)"
        self._status.setText(message)

    def _fill_table(self, angles, values, channels):
        function = self._fitted_values
        headers = ["Pose", "Angle (°)", *channels]
        if function is not None:
            headers += [f"{name} fn" for name in channels]
        with QtCore.QSignalBlocker(self._table):
            self._table.clear()
            self._table.setColumnCount(len(headers))
            self._table.setHorizontalHeaderLabels(headers)
            if function is not None:
                for column in range(2 + len(channels), len(headers)):
                    self._table.horizontalHeaderItem(column).setToolTip(
                        "Joint-function value at this pose (the hollow ring); compare with the fitted target "
                        "in the column of the same channel.")
            self._table.setRowCount(len(self._order))
            for row, index in enumerate(self._order):
                sample = self._series.samples[index]
                fields = [sample.name, f"{angles[index]:.5g}", *[f"{v:.6g}" for v in values[index]]]
                if function is not None:
                    fields += [f"{v:.6g}" if np.isfinite(v) else "–" for v in function[index]]
                for column, value in enumerate(fields):
                    item = QtWidgets.QTableWidgetItem(value)
                    item.setToolTip(f"{sample.name}\n" + ("Base pose" if sample.key_index < 0 else f"Pose key {sample.key_index}"))
                    self._table.setItem(row, column, item)

    def _select_plot_sample(self, _curve, points, _event):
        if points:
            self._table.selectRow(int(points[0].data()))

    def _select_table_sample(self):
        row = self._table.currentRow()
        if not 0 <= row < len(self._order):
            return
        index = self._order[row]
        sample = self._series.samples[index]
        angle = self._series.angles(self._axis.currentData())[index]
        values = self._series.values(self._parameter.currentData())[index]
        channels = next(p[3] for p in PARAMETERS if p[1] == self._parameter.currentData())
        self._selection.setValue(float(angle))
        self._selection.show()
        text = (f"{sample.name} · {angle:.5g}° · "
                + " · ".join(f"{name} = {value:.6g}" for name, value in zip(channels, values)))
        if self._fitted_values is not None and sample.key_index >= 0 and np.isfinite(self._fitted_values[index]).all():
            text += ("\nFunction at this pose: "
                     + " · ".join(f"{name} = {value:.6g}" for name, value in zip(channels, self._fitted_values[index]))
                     + "\nHeld-out (fitted without this pose): "
                     + " · ".join(f"{name} = {value:.6g}" for name, value in zip(channels, self._held_values[index])))
        self._detail.setText(text)

    def apply_theme(self):
        self._plot.setBackground(theme.bg((2, 11, 13)))
        for name in ("left", "bottom"):
            self._plot.getAxis(name).setPen(theme.pg_fg())
            self._plot.getAxis(name).setTextPen(theme.pg_fg())
