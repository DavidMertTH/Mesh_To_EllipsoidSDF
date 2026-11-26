"""Evaluation page: charts and heat maps that compare the measured methods.

The main window hands over the input mesh (:meth:`EvaluationView.set_input`)
and one :class:`~approx_bench.ui.model.EvalEntry` per measured column
(:meth:`EvaluationView.set_entries`).  Everything shown is derived from those
entries; all stored lengths are in the normalized frame and converted to the
unit picked in the top bar.

Sub-tabs: Overview (one small bar chart per metric), Distance distribution
(histogram + CDF of the per-sample surface distances), Error maps (input mesh
coloured by the per-vertex signed distance, cameras linked), Accuracy vs.
complexity (scatter) and Table.  Only the visible sub-tab is redrawn; the
others are marked dirty and drawn when they are opened.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import textwrap
from functools import partial
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.mesh import InputMesh
from ..metrics.definitions import METRIC_BY_KEY, METRICS, UNITS, MetricDef, convert, \
    length_factor, unit_suffix
from . import charts as ch
from .model import EvalEntry
from .viewer import MeshView, is_dark

Qt = QtCore.Qt

_GROUP_NOTES = {
    "Surface": "distances between the input surface and the approximation surface",
    "Volume": "enclosed volumes (Monte Carlo estimates)",
    "Complexity": "size and cost of the representation",
}
_DIRECTIONS = [
    ("gt", "original → approx"),
    ("approx", "approx → original"),
    ("both", "both"),
]
_X_METRICS = [("num_params", "Parameters"), ("num_primitives", "Primitives"), ("fit_time", "Fit time")]
_MAP_MODES = [("signed", "signed"), ("absolute", "absolute")]
_TAB_NAMES = ["overview", "distances", "error_maps", "accuracy_vs_complexity", "table"]
_LENGTH = MetricDef("_length", "Length", 1)


class _ElidedLabel(QtWidgets.QLabel):
    """Single-line label that elides instead of widening its parent."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def _elide(self) -> None:
        fm = QtGui.QFontMetrics(self.font())
        super().setText(fm.elidedText(self._full, Qt.ElideRight, max(self.width(), 20)))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _finite(v):
    """JSON value: None instead of NaN / inf."""
    return float(v) if v is not None and np.isfinite(v) else None


def _plain_number(v, metric: MetricDef, digits: int = 6) -> str:
    """Number for CSV / clipboard: no thousands separators, '' for missing."""
    if v is None or not np.isfinite(v):
        return ""
    if metric.integer:
        return str(int(round(v)))
    return f"{v:.{digits}g}"


class EvaluationView(QtWidgets.QWidget):
    """Second page of ApproxBench: compares the measured methods."""

    OVERVIEW, DISTANCES, ERROR_MAPS, SCATTER, TABLE = range(5)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._input: InputMesh | None = None
        self._diag = 1.0
        self._scale = 1.0
        self._entries: list[EvalEntry] = []
        self._up = "y"
        self._dirty: set[int] = set(range(5))
        self._maps_level = 3            # 3 rebuild views, 2 recolour, 1 labels, 0 clean
        self._views: list[MeshView] = []
        self._map_camera: dict | None = None
        self._auto_range = 0.0          # error-map range, normalized frame
        self._user_range: float | None = None
        self._theme_pending = False
        self._scatter_labels: list[tuple[pg.TextItem, float, float, str]] = []
        self._build_ui()
        self._refresh_state()

    # ══ public API ═══════════════════════════════════════════════════════════
    def set_input(self, inp: InputMesh | None) -> None:
        """Input mesh: needed for unit conversion and the heat-map mesh."""
        self._input = inp
        if inp is not None:
            self._diag = float(inp.diagonal) or 1.0
            self._scale = float(inp.scale) or 1.0
        else:
            self._diag, self._scale = 1.0, 1.0
        self._map_camera = None
        self._invalidate(maps=3)

    def set_up_axis(self, axis: str) -> None:
        axis = "z" if str(axis).lower() == "z" else "y"
        if axis == self._up:
            return
        self._up = axis
        self._map_camera = None
        for v in self._views:
            v.set_up_axis(axis)
        self._frame_views()

    def set_entries(self, entries: list[EvalEntry]) -> None:
        """Replace all measured columns and redraw."""
        self._entries = [e for e in (entries or []) if e is not None and e.evaluation is not None]
        self._invalidate(maps=3)

    def clear(self) -> None:
        self.set_entries([])

    # convenience (also used by tests / the main window if it wants to)
    def unit(self) -> str:
        return self._unit_combo.currentData()

    def set_unit(self, key: str) -> None:
        i = self._unit_combo.findData(key)
        if i >= 0:
            self._unit_combo.setCurrentIndex(i)

    def set_error_mode(self, mode: str) -> None:
        i = self._map_mode.findData(mode)
        if i >= 0:
            self._map_mode.setCurrentIndex(i)

    def set_current_tab(self, index: int) -> None:
        self._tabs.setCurrentIndex(index)

    def tab_count(self) -> int:
        return self._tabs.count()

    def current_tab_name(self) -> str:
        return _TAB_NAMES[self._tabs.currentIndex()]

    # ══ UI construction ══════════════════════════════════════════════════════
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Unit:"))
        self._unit_combo = QtWidgets.QComboBox()
        for key, label in UNITS:
            self._unit_combo.addItem(label, key)
        self._unit_combo.setToolTip("Unit of all lengths in the charts, maps and table")
        self._unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        top.addWidget(self._unit_combo)
        top.addSpacing(10)
        self._info = _ElidedLabel()
        top.addWidget(self._info, 1)
        self._btn_csv = QtWidgets.QPushButton("Export CSV")
        self._btn_csv.setToolTip("Metrics of all methods in the selected unit")
        self._btn_csv.clicked.connect(self._on_export_csv)
        self._btn_json = QtWidgets.QPushButton("Export JSON")
        self._btn_json.setToolTip("Metrics (normalized and converted), method settings and the "
                                  "fitted primitives of all methods")
        self._btn_json.clicked.connect(self._on_export_json)
        self._btn_png = QtWidgets.QPushButton("Save charts as PNG")
        self._btn_png.setToolTip("Save the current sub-tab as an image")
        self._btn_png.clicked.connect(self._on_save_png)
        for b in (self._btn_csv, self._btn_json, self._btn_png):
            top.addWidget(b)
        root.addLayout(top)

        self._stack = QtWidgets.QStackedWidget()
        self._placeholder = QtWidgets.QLabel()
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setWordWrap(True)
        self._stack.addWidget(self._placeholder)
        self._tabs = QtWidgets.QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.addTab(self._build_overview(), "Overview")
        self._tabs.addTab(self._build_distances(), "Distance distribution")
        self._tabs.addTab(self._build_maps(), "Error maps")
        self._tabs.addTab(self._build_scatter(), "Accuracy vs. complexity")
        self._tabs.addTab(self._build_table(), "Table")
        self._tabs.currentChanged.connect(lambda _i: self._refresh_current())
        self._stack.addWidget(self._tabs)
        root.addWidget(self._stack, 1)
        self._style_static()

    def _controls_row(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(4, 4, 4, 0)
        row.setSpacing(6)
        return row

    def _muted_label(self, text: str = "") -> QtWidgets.QLabel:
        lab = QtWidgets.QLabel(text)
        lab.setProperty("muted", True)
        return lab

    # ── overview ─────────────────────────────────────────────────────────────
    def _build_overview(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        content = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(content)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        self._legend = ch.LegendStrip()
        v.addWidget(self._legend)
        self._cards: dict[str, ch.BarChartCard] = {}
        self._group_headers: list[tuple[QtWidgets.QLabel, str]] = []
        groups: list[str] = []
        for m in METRICS:
            if m.group not in groups:
                groups.append(m.group)
        for group in groups:
            header = QtWidgets.QLabel()
            self._group_headers.append((header, group))
            v.addSpacing(4)
            v.addWidget(header)
            grid = ch.CardGrid(card_width=330)
            cards = []
            for m in METRICS:
                if m.group == group:
                    card = ch.BarChartCard(m)
                    self._cards[m.key] = card
                    cards.append(card)
            grid.set_widgets(cards)
            v.addWidget(grid)
        v.addStretch(1)
        scroll.setWidget(content)
        self._overview_content = content
        return scroll

    # ── distances ────────────────────────────────────────────────────────────
    def _build_distances(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        row = self._controls_row()
        row.addWidget(QtWidgets.QLabel("Direction:"))
        self._dist_dir = QtWidgets.QComboBox()
        for key, label in _DIRECTIONS:
            self._dist_dir.addItem(label, key)
        self._dist_dir.setToolTip(
            "original → approx: distance of input-surface samples to the approximation "
            "(completeness)\napprox → original: distance of approximation-surface samples to "
            "the input (accuracy)\nboth: both directions, each weighted 50 % (like Chamfer)")
        self._dist_dir.currentIndexChanged.connect(lambda _i: self._invalidate({self.DISTANCES}))
        row.addWidget(self._dist_dir)
        row.addSpacing(10)
        self._dist_log = QtWidgets.QCheckBox("Log x")
        self._dist_log.toggled.connect(lambda _c: self._invalidate({self.DISTANCES}))
        row.addWidget(self._dist_log)
        row.addSpacing(16)
        row.addWidget(self._muted_label(
            "Histogram range ends at the 99.5th percentile · dashed line = F-score threshold τ"), 1)
        v.addLayout(row)
        split = QtWidgets.QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        self._hist = ch.make_plot()
        self._cdf = ch.make_plot()
        for pw in (self._hist, self._cdf):
            pw.showGrid(x=True, y=True, alpha=0.12)
            pw.getPlotItem().setMenuEnabled(False)
            split.addWidget(pw)
        self._hist.addLegend(offset=(-10, 10))
        self._cdf.addLegend(offset=(-10, -10))
        v.addWidget(split, 1)
        return page

    # ── error maps ───────────────────────────────────────────────────────────
    def _build_maps(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 4)
        row = self._controls_row()
        row.addWidget(QtWidgets.QLabel("Colouring:"))
        self._map_mode = QtWidgets.QComboBox()
        for key, label in _MAP_MODES:
            self._map_mode.addItem(label, key)
        self._map_mode.setToolTip("signed: blue = input inside the approximation (too large), "
                                  "red = outside (too small)\nabsolute: |distance|")
        self._map_mode.currentIndexChanged.connect(lambda _i: self._invalidate(maps=2))
        row.addWidget(self._map_mode)
        row.addSpacing(14)
        row.addWidget(QtWidgets.QLabel("Range:"))
        self._map_auto = QtWidgets.QCheckBox("auto (95th percentile)")
        self._map_auto.setChecked(True)
        self._map_auto.setToolTip("Shared colour range of all maps: the 95th percentile of "
                                  "|error| over all methods")
        self._map_auto.toggled.connect(self._on_auto_range_toggled)
        row.addWidget(self._map_auto)
        self._map_range = QtWidgets.QDoubleSpinBox()
        self._map_range.setDecimals(4)
        self._map_range.setRange(1e-6, 1e9)
        self._map_range.setKeyboardTracking(False)
        self._map_range.setMinimumWidth(120)
        # "." decimals like every other number on this page, whatever the OS locale
        loc = QtCore.QLocale(QtCore.QLocale.English, QtCore.QLocale.UnitedStates)
        loc.setNumberOptions(QtCore.QLocale.OmitGroupSeparator)
        self._map_range.setLocale(loc)
        self._map_range.setEnabled(False)
        self._map_range.setToolTip("Error that maps to the end of the colour scale")
        self._map_range.valueChanged.connect(self._on_range_edited)
        row.addWidget(self._map_range)
        row.addSpacing(14)
        btn = QtWidgets.QPushButton("Reset view")
        btn.setToolTip("Re-frame all maps (the cameras of the maps are linked)")
        btn.clicked.connect(self._reset_map_views)
        row.addWidget(btn)
        row.addStretch(1)
        v.addLayout(row)
        self._maps_stack = QtWidgets.QStackedWidget()
        self._maps_msg = QtWidgets.QLabel()
        self._maps_msg.setAlignment(Qt.AlignCenter)
        self._maps_stack.addWidget(self._maps_msg)
        self._maps_grid_host = QtWidgets.QWidget()
        self._maps_grid = QtWidgets.QGridLayout(self._maps_grid_host)
        self._maps_grid.setContentsMargins(4, 4, 4, 4)
        self._maps_grid.setSpacing(4)
        self._maps_stack.addWidget(self._maps_grid_host)
        v.addWidget(self._maps_stack, 1)
        self._colorbar = ch.ColorBar()
        v.addWidget(self._colorbar)
        self._frame_timer = QtCore.QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.setInterval(30)
        self._frame_timer.timeout.connect(self._auto_frame)
        self._maps_page = page
        return page

    # ── scatter ──────────────────────────────────────────────────────────────
    def _build_scatter(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        row = self._controls_row()
        row.addWidget(QtWidgets.QLabel("x:"))
        self._sc_x = QtWidgets.QComboBox()
        for key, label in _X_METRICS:
            self._sc_x.addItem(label, key)
        self._sc_x.currentIndexChanged.connect(self._on_scatter_x_changed)
        row.addWidget(self._sc_x)
        self._sc_log = QtWidgets.QCheckBox("Log x")
        self._sc_log.setChecked(True)
        self._sc_log.toggled.connect(lambda _c: self._invalidate({self.SCATTER}))
        row.addWidget(self._sc_log)
        row.addSpacing(16)
        row.addWidget(QtWidgets.QLabel("y:"))
        self._sc_y = QtWidgets.QComboBox()
        for m in METRICS:
            if m.group != "Complexity":
                self._sc_y.addItem(m.label, m.key)
        self._sc_y.setCurrentIndex(max(self._sc_y.findData("chamfer_l1"), 0))
        self._sc_y.currentIndexChanged.connect(lambda _i: self._invalidate({self.SCATTER}))
        row.addWidget(self._sc_y)
        row.addSpacing(16)
        row.addWidget(self._muted_label("Line = Pareto front (no other method is both simpler "
                                        "and better)"), 1)
        v.addLayout(row)
        self._scatter = ch.make_plot()
        self._scatter.showGrid(x=True, y=True, alpha=0.12)
        self._scatter.getPlotItem().setMenuEnabled(False)
        vb = self._scatter.getPlotItem().getViewBox()
        self._label_timer = QtCore.QTimer(self)
        self._label_timer.setSingleShot(True)
        self._label_timer.setInterval(30)
        self._label_timer.timeout.connect(self._place_scatter_labels)
        vb.sigResized.connect(lambda *_: self._label_timer.start())
        vb.sigRangeChanged.connect(lambda *_: self._label_timer.start())
        v.addWidget(self._scatter, 1)
        return page

    # ── table ────────────────────────────────────────────────────────────────
    def _build_table(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        row = self._controls_row()
        btn = QtWidgets.QPushButton("Copy to clipboard")
        btn.setToolTip("Copy the table as tab-separated text (paste into a spreadsheet)")
        btn.clicked.connect(self.copy_table)
        row.addWidget(btn)
        row.addSpacing(12)
        row.addWidget(self._muted_label("Best value per row in bold on green · hover a row "
                                        "header for the metric description"), 1)
        v.addLayout(row)
        self._table = QtWidgets.QTableWidget()
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self._table.horizontalHeader().setStretchLastSection(False)
        v.addWidget(self._table, 1)
        return page

    # ══ state / invalidation ═════════════════════════════════════════════════
    def _has_data(self) -> bool:
        return bool(self._entries)

    def _invalidate(self, tabs: set[int] | None = None, maps: int = 0) -> None:
        if tabs is None:
            tabs = {self.OVERVIEW, self.DISTANCES, self.SCATTER, self.TABLE}
        self._dirty |= set(tabs)
        if maps:
            self._maps_level = max(self._maps_level, maps)
            self._dirty.add(self.ERROR_MAPS)
        if maps >= 3:
            self._compute_auto_range()
        self._refresh_state()
        self._refresh_current()

    def _refresh_state(self) -> None:
        has = self._has_data()
        self._stack.setCurrentIndex(1 if has else 0)
        for b in (self._btn_csv, self._btn_json, self._btn_png):
            b.setEnabled(has)
        self._update_info()

    def _refresh_current(self) -> None:
        if not self._has_data():
            return
        idx = self._tabs.currentIndex()
        if idx not in self._dirty:
            return
        self._dirty.discard(idx)
        if idx == self.OVERVIEW:
            self._draw_overview()
        elif idx == self.DISTANCES:
            self._draw_distances()
        elif idx == self.ERROR_MAPS:
            self._draw_maps()
        elif idx == self.SCATTER:
            self._draw_scatter()
        elif idx == self.TABLE:
            self._draw_table()

    def showEvent(self, ev):
        super().showEvent(ev)
        self._refresh_current()

    # ══ units and values ═════════════════════════════════════════════════════
    def _eff_unit(self) -> str:
        unit = self._unit_combo.currentData()
        if self._input is None and unit != "normalized":
            return "normalized"         # no diagonal / scale without an input mesh
        return unit

    def _lf(self) -> float:
        return length_factor(self._eff_unit(), self._diag, self._scale)

    def _suffix(self, metric: MetricDef) -> str:
        unit = self._eff_unit()
        s = unit_suffix(metric, unit)
        if metric.dim > 0 and unit == "normalized":
            return "normalized" if metric.dim == 1 else "normalized²"
        return s

    def _length_unit(self) -> str:
        return self._suffix(_LENGTH)

    @staticmethod
    def _raw(e: EvalEntry, key: str) -> float:
        v = e.evaluation.scalars.get(key) if e.evaluation is not None else None
        if v is None:
            try:
                if key == "num_primitives":
                    v = e.result.num_primitives
                elif key == "num_params":
                    v = e.result.num_params
                elif key == "fit_time":
                    v = e.result.fit_time
            except Exception:
                v = None
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    def _value(self, e: EvalEntry, metric: MetricDef) -> float:
        return convert(self._raw(e, metric.key), metric, self._eff_unit(), self._diag, self._scale)

    def _labels(self) -> list[str]:
        return [str(e.label) for e in self._entries]

    def _colors(self) -> list[tuple[int, int, int]]:
        out = []
        for e in self._entries:
            c = tuple(int(x) for x in tuple(e.color)[:3]) if e.color is not None else (150, 150, 150)
            out.append(c)
        return out

    def _on_unit_changed(self, _i: int) -> None:
        self._invalidate(maps=1)

    def _update_info(self) -> None:
        parts = []
        if self._input is not None:
            parts.append(self._input.name)
        if self._entries:
            ev = self._entries[0].evaluation
            lf = self._lf()
            if ev.tau and np.isfinite(ev.tau):
                parts.append(f"F-score τ = {ch.fmt_number(ev.tau * lf)} {self._length_unit()}")
            samples = []
            for k, val in (ev.extra or {}).items():
                if "sample" in str(k).lower() and isinstance(val, (int, float, np.integer)) \
                        and not isinstance(val, bool):
                    samples.append(f"{str(k).replace('_', ' ')} {int(val):,}")
            if not samples:
                n1 = len(np.asarray(ev.gt_to_approx).ravel())
                n2 = len(np.asarray(ev.approx_to_gt).ravel())
                if n1 or n2:
                    samples.append(f"distance samples {n1:,} (original) / {n2:,} (approx)")
            parts.extend(samples)
            parts.append(f"{len(self._entries)} method{'s' if len(self._entries) != 1 else ''}")
            if self._input is None and self._unit_combo.currentData() != "normalized":
                parts.append("no input mesh: lengths in normalized units")
        self._info.set_full_text("   ·   ".join(parts))

    # ══ theme ════════════════════════════════════════════════════════════════
    def changeEvent(self, ev):
        if ev.type() in (QtCore.QEvent.ApplicationPaletteChange, QtCore.QEvent.PaletteChange) \
                and not self._theme_pending and hasattr(self, "_tabs"):
            self._theme_pending = True
            # Deferred so the main window can update pyqtgraph's defaults first.
            QtCore.QTimer.singleShot(0, self._apply_theme)
        super().changeEvent(ev)

    def _apply_theme(self) -> None:
        self._theme_pending = False
        self._style_static()
        for card in self._cards.values():
            card.apply_theme()
        self._dirty |= {self.OVERVIEW, self.DISTANCES, self.SCATTER, self.TABLE}
        self._maps_level = max(self._maps_level, 1)
        self._dirty.add(self.ERROR_MAPS)
        self._colorbar.update()
        self._refresh_current()

    def _style_static(self) -> None:
        muted = ch.ui_muted_color().name()
        self._placeholder.setText(
            f"<div style='font-size:15pt'>Load a mesh, run methods and press <b>Measure</b></div>"
            f"<div style='color:{muted}; margin-top:6px'>The charts compare every measured "
            f"method against the input mesh.</div>")
        self._maps_msg.setStyleSheet(f"color: {muted};")
        for header, group in self._group_headers:
            note = _GROUP_NOTES.get(group, "")
            header.setText(f"<span style='font-size:12pt; font-weight:600'>{group}</span>"
                           f"&nbsp;&nbsp;<span style='color:{muted}'>{note}</span>")
        for lab in self.findChildren(QtWidgets.QLabel):
            if lab.property("muted"):
                lab.setStyleSheet(f"color: {muted};")
        for pw in (self._hist, self._cdf, self._scatter):
            ch.style_plot(pw)

    # ══ overview ═════════════════════════════════════════════════════════════
    def _draw_overview(self) -> None:
        labels, colors = self._labels(), self._colors()
        self._legend.set_items(list(zip(labels, colors)), numbered=True)
        lf = self._lf()
        for m in METRICS:
            card = self._cards[m.key]
            values = [self._value(e, m) for e in self._entries]
            note = ""
            if m.key == "fscore" and self._entries:
                tau = self._entries[0].evaluation.tau
                note = f"τ = {ch.fmt_number(tau * lf)} {self._length_unit()}"
            card.set_data(labels, colors, values, ch.best_indices(m, values), self._suffix(m), note)

    # ══ distance distribution ════════════════════════════════════════════════
    def _distance_parts(self, e: EvalEntry, direction: str, lf: float) -> list[np.ndarray]:
        ev = e.evaluation
        arrays = []
        if direction in ("gt", "both"):
            arrays.append(ev.gt_to_approx)
        if direction in ("approx", "both"):
            arrays.append(ev.approx_to_gt)
        parts = []
        for a in arrays:
            a = np.asarray(a if a is not None else [], np.float64).ravel()
            a = a[np.isfinite(a)]
            if a.size:
                parts.append(np.sort(np.abs(a)) * lf)
        return parts

    def _draw_distances(self) -> None:
        hist, cdf = self._hist, self._cdf
        for pw in (hist, cdf):
            pw.getPlotItem().clear()
            if pw.getPlotItem().legend is not None:
                pw.getPlotItem().legend.clear()
        lf = self._lf()
        unit = self._length_unit()
        direction = self._dist_dir.currentData()
        log = self._dist_log.isChecked()
        series = [(i, e, self._distance_parts(e, direction, lf)) for i, e in enumerate(self._entries)]
        series = [s for s in series if s[2]]
        colors = self._colors()
        ch.set_axis_label(hist, "bottom", f"distance [{unit}]")
        ch.set_axis_label(cdf, "bottom", f"distance d [{unit}]")
        ch.set_axis_label(hist, "left", "share of samples per bin [%]")
        ch.set_axis_label(cdf, "left", "samples within distance d [%]")
        tc = ch.css(ch.text_color())
        hist.setTitle("Histogram", color=tc, size="10pt")
        cdf.setTitle("Cumulative distribution", color=tc, size="10pt")
        for pw in (hist, cdf):
            pw.setLogMode(x=log, y=False)
            if pw.getPlotItem().legend is not None:
                pw.getPlotItem().legend.setVisible(bool(series))
        if not series:
            for pw in (hist, cdf):
                t = pg.TextItem("No distance samples", color=ch.muted_color(), anchor=(0.5, 0.5))
                pw.addItem(t)
                t.setPos(0.5, 0.5)
                pw.setXRange(0, 1)
                pw.setYRange(0, 1)
            return
        hi = max(float(np.percentile(p, 99.5)) for _i, _e, parts in series for p in parts)
        gmax = max(float(p[-1]) for _i, _e, parts in series for p in parts)
        hi = max(hi, 1e-12)
        gmax = max(gmax, hi)
        if log:
            lows = [float(np.percentile(p[p > 0], 0.5)) for _i, _e, parts in series
                    for p in parts if np.any(p > 0)]
            lo = min(lows) if lows else hi * 1e-4
            lo = min(max(lo, hi * 1e-6), hi * 0.5)
            edges = np.geomspace(lo, hi, 71)
            grid = np.geomspace(lo, gmax, 700)
        else:
            lo = 0.0
            edges = np.linspace(0.0, hi, 71)
            grid = np.linspace(0.0, hi, 600)
            if gmax > hi:
                grid = np.concatenate([grid, np.linspace(hi, gmax, 120)[1:]])
        tau_d = None
        if self._entries and self._entries[0].evaluation.tau:
            tau_d = float(self._entries[0].evaluation.tau) * lf
        hmax = 0.0
        third = (len(edges) - 1) // 3
        left_max = right_max = 0.0
        for i, e, parts in series:
            pen = pg.mkPen(colors[i], width=2)
            h = np.zeros(len(edges) - 1)
            F = np.zeros(len(grid))
            for p in parts:
                h += np.histogram(p, edges)[0] / len(p)
                F += np.searchsorted(p, grid, side="right") / len(p)
            h *= 100.0 / len(parts)
            F *= 100.0 / len(parts)
            hmax = max(hmax, float(h.max()) if h.size else 0.0)
            left_max = max(left_max, float(h[:third].max()) if third else 0.0)
            right_max = max(right_max, float(h[-third:].max()) if third else 0.0)
            hist.plot(edges, h, stepMode="center", pen=pen, name=e.label)
            name = e.label
            if tau_d is not None:
                within = np.mean([np.searchsorted(p, tau_d, side="right") / len(p) for p in parts])
                name = f"{e.label}  ({within * 100:.1f} % ≤ τ)"
            cdf.plot(grid, F, pen=pen, name=name)
        # τ line (named in the titles: an in-plot label collides with legends / curves)
        if tau_d is not None and tau_d > 0:
            pos = math.log10(tau_d) if log else tau_d
            for pw in (hist, cdf):
                pw.addItem(pg.InfiniteLine(
                    pos=pos, angle=90, movable=False,
                    pen=pg.mkPen(ch.muted_color(), width=1.5, style=Qt.DashLine)))
            tau_txt = f"  ·  dashed line: τ = {ch.fmt_number(tau_d)} {unit}"
            hist.setTitle("Histogram" + tau_txt, color=tc, size="10pt")
            cdf.setTitle("Cumulative distribution" + tau_txt, color=tc, size="10pt")
        if log:
            hist.setXRange(math.log10(lo), math.log10(hi), padding=0.02)
            cdf.setXRange(math.log10(lo), math.log10(gmax), padding=0.02)
        else:
            hist.setXRange(0.0, hi, padding=0.02)
            cdf.setXRange(0.0, hi, padding=0.02)
        hist.setYRange(0.0, max(hmax, 1e-9) * 1.12, padding=0)
        cdf.setYRange(0.0, 100.0, padding=0.02)
        # histogram legend in the upper corner where the curves are lower
        legend = hist.getPlotItem().legend
        if legend is not None:
            if left_max < right_max:
                legend.anchor(itemPos=(0, 0), parentPos=(0, 0), offset=(10, 10))
            else:
                legend.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-10, 10))
        ch.style_plot(hist)
        ch.style_plot(cdf)

    # ══ error maps ═══════════════════════════════════════════════════════════
    def _vertex_error(self, e: EvalEntry) -> np.ndarray | None:
        if self._input is None or e.evaluation is None or e.evaluation.vertex_error is None:
            return None
        err = np.asarray(e.evaluation.vertex_error, np.float64).ravel()
        if len(err) != self._input.mesh.n_vertices:
            return None
        return err

    def _compute_auto_range(self) -> None:
        vals = []
        for e in self._entries:
            err = self._vertex_error(e)
            if err is not None:
                a = np.abs(err[np.isfinite(err)])
                if a.size:
                    vals.append(a)
        if vals:
            r = float(np.percentile(np.concatenate(vals), 95))
            self._auto_range = r if r > 0 else float(max(a.max() for a in vals)) or 1e-6
        else:
            self._auto_range = 0.0

    def _active_range(self) -> float:
        if self._map_auto.isChecked() or not self._user_range:
            return self._auto_range if self._auto_range > 0 else 1e-6
        return float(self._user_range)

    def _on_auto_range_toggled(self, checked: bool) -> None:
        self._map_range.setEnabled(not checked)
        if not checked and not self._user_range:
            self._user_range = self._auto_range or None
        self._invalidate(set(), maps=2)

    def _on_range_edited(self, value: float) -> None:
        if self._map_auto.isChecked():
            return
        lf = self._lf()
        self._user_range = float(value) / lf if lf > 0 else float(value)
        self._invalidate(set(), maps=2)

    def _draw_maps(self) -> None:
        level, self._maps_level = self._maps_level, 0
        if level >= 3:
            self._rebuild_map_views()
        if not self._views:
            self._update_map_labels()
            return
        if level >= 2:
            self._recolor_maps()
        self._update_map_labels()

    def _rebuild_map_views(self) -> None:
        for v in self._views:
            self._maps_grid.removeWidget(v)
            v.hide()
            v.deleteLater()
        self._views = []
        for i in range(12):
            self._maps_grid.setRowStretch(i, 0)
            self._maps_grid.setColumnStretch(i, 0)
        if self._input is None:
            self._maps_msg.setText("Load an input mesh to see the error maps.")
            self._maps_stack.setCurrentIndex(0)
            return
        if not any(self._vertex_error(e) is not None for e in self._entries):
            self._maps_msg.setText("No per-vertex errors in the measurements "
                                   "(press Measure again for this mesh).")
            self._maps_stack.setCurrentIndex(0)
            return
        n = len(self._entries)
        cols = n if n <= 3 else (2 if n == 4 else (3 if n <= 9 else 4))
        rows = int(math.ceil(n / cols))
        for i, _e in enumerate(self._entries):
            view = MeshView()
            view.set_up_axis(self._up)
            view.cameraChanged.connect(partial(self._on_map_camera, view))
            view.installEventFilter(self)       # re-frame on resize (aspect-dependent)
            self._maps_grid.addWidget(view, i // cols, i % cols)
            self._views.append(view)
        for r in range(rows):
            self._maps_grid.setRowStretch(r, 1)
        for c in range(cols):
            self._maps_grid.setColumnStretch(c, 1)
        self._maps_stack.setCurrentIndex(1)
        self._frame_views()

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Resize and obj in self._views and self._map_camera is None:
            self._frame_timer.start()
        return super().eventFilter(obj, ev)

    def _auto_frame(self) -> None:
        """Keep the default framing while the user has not moved the camera."""
        if self._map_camera is None:
            self._frame_views()

    def _recolor_maps(self) -> None:
        mesh = self._input.mesh
        vmax = self._active_range()
        mode = self._map_mode.currentData()
        for view, e in zip(self._views, self._entries):
            err = self._vertex_error(e)
            colors = ch.error_colors(err, vmax, mode) if err is not None else None
            view.set_layer("error", mesh, colors=colors, color=(0.6, 0.6, 0.6, 1.0))

    def _update_map_labels(self) -> None:
        lf = self._lf()
        unit = self._length_unit()
        mode = self._map_mode.currentData()
        for view, e in zip(self._views, self._entries):
            err = self._vertex_error(e)
            if err is None:
                view.set_overlay_text(f"{e.label}\nno per-vertex errors")
                continue
            fin = err[np.isfinite(err)]
            mean_abs = float(np.mean(np.abs(fin))) * lf if fin.size else float("nan")
            text = f"{e.label}\nmean |error| {ch.fmt_number(mean_abs)} {unit}"
            if mode == "signed" and fin.size:
                ms = float(np.mean(fin)) * lf
                sign = "+" if ms > 0 else ""
                text += f"\nmean signed {sign}{ch.fmt_number(ms)} {unit}"
            view.set_overlay_text(text)
        vmax_d = self._active_range() * lf
        # spin box shows the active range in the display unit
        self._map_range.blockSignals(True)
        if vmax_d > 0:
            mag = math.floor(math.log10(vmax_d))
            self._map_range.setDecimals(int(min(max(3 - mag, 2), 8)))
            self._map_range.setSingleStep(10.0 ** (mag - 1))
        self._map_range.setSuffix(f" {unit}")
        self._map_range.setValue(vmax_d)
        self._map_range.blockSignals(False)
        lut = ch.colormap_lut(mode)
        if mode == "signed":
            s = ch.fmt_scale([-vmax_d, -vmax_d / 2, 0.0, vmax_d / 2, vmax_d], vmax_d)
            ticks = [(0.0, f"≤ {s[0]}"), (0.25, s[1]), (0.5, s[2]), (0.75, s[3]),
                     (1.0, f"≥ {s[4]}")]
            caption = f"Signed distance of the input vertices to the approximation [{unit}]"
            notes = ("← approximation too large (input inside)",
                     "approximation too small (input outside) →")
        else:
            s = ch.fmt_scale([0.0, vmax_d / 4, vmax_d / 2, 3 * vmax_d / 4, vmax_d], vmax_d)
            ticks = [(0.0, s[0]), (0.25, s[1]), (0.5, s[2]), (0.75, s[3]), (1.0, f"≥ {s[4]}")]
            caption = f"Distance of the input vertices to the approximation surface [{unit}]"
            notes = ("", "")
        self._colorbar.set_scale(lut, ticks, caption, notes)

    def _frame_views(self) -> None:
        if self._input is None or not self._views:
            return
        lo, hi = self._input.mesh.bounds()
        for v in self._views:
            v.frame(lo, hi)
            # MeshView.frame fits the bounding sphere into the horizontal field of
            # view: tighten a little (silhouettes are smaller than that sphere) and
            # widen for landscape cells, whose vertical field of view is smaller.
            k = 0.9
            w, h = v.width(), v.height()
            if w > 50 and h > 50 and w > h:
                k *= w / h
            v.setCameraPosition(distance=v.opts["distance"] * k)
        if self._map_camera is not None:
            for v in self._views:
                v.apply_camera_state(self._copy_camera(self._map_camera))

    @staticmethod
    def _copy_camera(state: dict) -> dict:
        s = dict(state)
        if "center" in s:
            s["center"] = QtGui.QVector3D(s["center"])
        return s

    def _on_map_camera(self, src: MeshView, state: dict) -> None:
        self._map_camera = self._copy_camera(state)
        for v in self._views:
            if v is not src:
                v.apply_camera_state(self._copy_camera(state))

    def _reset_map_views(self) -> None:
        self._map_camera = None
        for v in self._views:
            v.setCameraPosition(elevation=12, azimuth=-90)
        self._frame_views()

    # ══ accuracy vs. complexity ══════════════════════════════════════════════
    def _on_scatter_x_changed(self, _i: int) -> None:
        self._sc_log.blockSignals(True)
        self._sc_log.setChecked(self._sc_x.currentData() == "num_params")
        self._sc_log.blockSignals(False)
        self._invalidate({self.SCATTER})

    def _draw_scatter(self) -> None:
        pw = self._scatter
        pi = pw.getPlotItem()
        pi.clear()
        self._scatter_labels = []
        xkey = self._sc_x.currentData()
        xlabel = self._sc_x.currentText()
        ym = METRIC_BY_KEY[self._sc_y.currentData()]
        xm = METRIC_BY_KEY.get(xkey, MetricDef(xkey, xlabel, 0))
        log = self._sc_log.isChecked()
        colors = self._colors()
        bg, _fg = ch.plot_colors()
        pts = []
        for i, e in enumerate(self._entries):
            x = self._raw(e, xkey)
            y = self._value(e, ym)
            if not (np.isfinite(x) and np.isfinite(y)) or (log and x <= 0):
                continue
            pts.append((i, x, y))
        xunit = f" [{xm.unit}]" if xm.unit else ""
        ch.set_axis_label(pw, "bottom", f"{xlabel}{xunit}" + (" (log scale)" if log else ""))
        ysuf = self._suffix(ym)
        ch.set_axis_label(pw, "left", f"{ym.label}" + (f" [{ysuf}]" if ysuf else ""))
        corner = {"low": "lower left", "high": "upper left",
                  "zero": "the y = 0 line and left", "one": "the y = 1 line and left"}[ym.better]
        pw.setTitle(f"{ym.label} vs. {xlabel.lower()}  ·  better: toward {corner}",
                    color=ch.css(ch.text_color()), size="10pt")
        pi.setLogMode(x=log, y=False)
        if not pts:
            t = pg.TextItem("No values to plot", color=ch.muted_color(), anchor=(0.5, 0.5))
            pi.addItem(t)
            ch.style_plot(pw)
            return
        idx = [p[0] for p in pts]
        X = np.array([math.log10(p[1]) if log else p[1] for p in pts])
        Y = np.array([p[2] for p in pts])
        # reference line for "closest to" metrics
        ref = {"zero": 0.0, "one": 1.0}.get(ym.better)
        if ref is not None:
            pi.addItem(pg.InfiniteLine(pos=ref, angle=0,
                                       pen=pg.mkPen(ch.muted_color(), width=1, style=Qt.DashLine)))
        # Pareto front (simpler and better), for monotone metrics
        if ym.better in ("low", "high") and len(pts) > 1:
            order = np.lexsort((Y if ym.better == "low" else -Y, X))
            front, best_y = [], None
            for k in order:
                if best_y is None or (Y[k] < best_y if ym.better == "low" else Y[k] > best_y):
                    front.append(k)
                    best_y = Y[k]
            if len(front) > 1:
                pi.addItem(pg.PlotCurveItem(X[front], Y[front],
                                            pen=pg.mkPen(ch.muted_color(), width=1.5)))
        names = [self._entries[i].label for i in idx]
        xs_raw = [p[1] for p in pts]

        def tip(x, y, data):
            k = int(data)
            return (f"{names[k]}\n{xlabel}: {ch.format_metric(xs_raw[k], xm, 4)}{xunit}\n"
                    f"{ym.label}: {ch.format_metric(Y[k], ym, 4)} {ysuf}")

        scatter = pg.ScatterPlotItem(
            x=X, y=Y, data=list(range(len(pts))), size=14,
            brush=[pg.mkBrush(*colors[i]) for i in idx], pen=pg.mkPen(bg, width=2),
            hoverable=True, hoverSize=18, tip=tip)
        pi.addItem(scatter)
        tc = ch.text_color()
        for k, i in enumerate(idx):
            ti = pg.TextItem(color=tc)
            pi.addItem(ti)
            ti.setPos(float(X[k]), float(Y[k]))
            self._scatter_labels.append((ti, float(X[k]), float(Y[k]), names[k]))
        # ranges with room for the labels
        def span(a, frac, minimum):
            lo, hi = float(a.min()), float(a.max())
            if ref is not None and a is Y:
                lo, hi = min(lo, ref), max(hi, ref)
            d = hi - lo
            if d <= 0:
                d = max(abs(hi) * 0.5, minimum)
                return lo - d, hi + d
            return lo - frac * d, hi + frac * d
        x0, x1 = span(X, 0.18, 0.5 if log else 1.0)
        y0, y1 = span(Y, 0.15, 1e-6)
        pi.setXRange(x0, x1, padding=0)
        pi.setYRange(y0, y1, padding=0)
        ch.style_plot(pw)
        self._label_timer.start()

    def _place_scatter_labels(self) -> None:
        """Greedy label placement that avoids other labels and markers."""
        if not self._scatter_labels:
            return
        vb = self._scatter.getPlotItem().getViewBox()
        view_rect = vb.sceneBoundingRect()
        fm = QtGui.QFontMetrics(self._scatter.font())
        tc = ch.css(ch.text_color())
        pad = "&nbsp;&nbsp;&nbsp;"
        pts = [vb.mapViewToScene(QtCore.QPointF(x, y)) for _t, x, y, _n in self._scatter_labels]
        markers = [QtCore.QRectF(p.x() - 9, p.y() - 9, 18, 18) for p in pts]
        placed: list[QtCore.QRectF] = []
        # (anchor x, anchor y, text on the right side of the point)
        candidates = [(0.0, 0.5, True), (1.0, 0.5, False), (0.0, 1.0, True), (0.0, 0.0, True),
                      (1.0, 1.0, False), (1.0, 0.0, False)]
        for k, (ti, _x, _y, name) in enumerate(self._scatter_labels):
            esc = ch.html_escape(name)
            w = fm.horizontalAdvance("   " + name) + 8
            h = fm.height() + 8
            p = pts[k]
            choice = None
            for ax, ay, right in candidates:
                r = QtCore.QRectF(p.x() - ax * w, p.y() - ay * h, w, h)
                if not view_rect.contains(r):
                    continue
                if any(r.intersects(o) for o in placed):
                    continue
                if any(r.intersects(m) for j, m in enumerate(markers) if j != k):
                    continue
                choice = (ax, ay, right, r)
                break
            if choice is None:
                ax, ay, right = candidates[0]
                choice = (ax, ay, right, QtCore.QRectF(p.x(), p.y() - h / 2, w, h))
            ax, ay, right, r = choice
            placed.append(r)
            html = (f"<span style='color:{tc}'>{pad}{esc}</span>" if right
                    else f"<span style='color:{tc}'>{esc}{pad}</span>")
            ti.setHtml(html)
            ti.setAnchor((ax, ay))

    # ══ table ════════════════════════════════════════════════════════════════
    def _draw_table(self) -> None:
        t = self._table
        t.clear()
        entries = self._entries
        t.setRowCount(len(METRICS))
        t.setColumnCount(len(entries))
        dark = is_dark()
        tint = QtGui.QColor(38, 96, 52) if dark else QtGui.QColor(200, 238, 207)
        for c, (e, rgb) in enumerate(zip(entries, self._colors())):
            item = QtWidgets.QTableWidgetItem(QtGui.QIcon(ch.color_swatch(rgb, 12)),
                                             textwrap.fill(str(e.label), 24, break_long_words=False))
            params = ", ".join(f"{k}={v}" for k, v in (e.params or {}).items())
            item.setToolTip(f"{e.label} ({e.method_id})" + (f"\n{params}" if params else ""))
            t.setHorizontalHeaderItem(c, item)
        for r, m in enumerate(METRICS):
            suf = self._suffix(m)
            head = QtWidgets.QTableWidgetItem(f"{m.label}" + (f"  [{suf}]" if suf else ""))
            head.setToolTip(f"{m.description}\n{ch.better_text(m)}".strip())
            t.setVerticalHeaderItem(r, head)
            values = [self._value(e, m) for e in entries]
            best = ch.best_indices(m, values)
            for c, v in enumerate(values):
                item = QtWidgets.QTableWidgetItem(ch.format_metric(v, m, 4))
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c in best:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                    item.setBackground(tint)
                    item.setToolTip("best")
                t.setItem(r, c, item)
        t.resizeColumnsToContents()
        for c in range(t.columnCount()):
            t.setColumnWidth(c, max(t.columnWidth(c) + 16, 110))
        t.resizeRowsToContents()

    def table_text(self) -> str:
        """The table as tab-separated text (values in the selected unit)."""
        lines = ["\t".join(["Metric", "Unit"] + self._labels())]
        for m in METRICS:
            vals = [_plain_number(self._value(e, m), m) for e in self._entries]
            lines.append("\t".join([m.label, self._suffix(m)] + vals))
        return "\n".join(lines) + "\n"

    def copy_table(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.table_text())

    # ══ export ═══════════════════════════════════════════════════════════════
    def _default_stem(self) -> str:
        name = Path(self._input.name).stem if self._input is not None else "evaluation"
        return f"{name}_evaluation"

    def _ask_path(self, title: str, suffix: str, filt: str) -> str | None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, f"{self._default_stem()}{suffix}", filt)
        return path or None

    def _on_export_csv(self) -> None:
        path = self._ask_path("Export CSV", ".csv", "CSV files (*.csv)")
        if path:
            self._report(self.export_csv, path)

    def _on_export_json(self) -> None:
        path = self._ask_path("Export JSON", ".json", "JSON files (*.json)")
        if path:
            self._report(self.export_json, path)

    def _on_save_png(self) -> None:
        stem = f"{self._default_stem()}_{self.current_tab_name()}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save charts as PNG", f"{stem}.png",
                                                        "PNG images (*.png)")
        if path:
            self._report(self.save_png, path)

    def _report(self, fn, path: str) -> None:
        try:
            ok = fn(path)
        except Exception as exc:          # noqa: BLE001 - shown to the user
            QtWidgets.QMessageBox.warning(self, "Export failed", f"{path}\n\n{exc}")
            return
        if ok is False:
            QtWidgets.QMessageBox.warning(self, "Export failed", f"Could not write {path}")

    def export_csv(self, path: str) -> bool:
        """Metrics of all entries (rows) in the selected unit (columns = entries)."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["metric", "key", "unit", "better"] + self._labels())
            w.writerow(["Method", "method_id", "", ""] + [e.method_id for e in self._entries])
            for m in METRICS:
                w.writerow([m.label, m.key, self._suffix(m), m.better]
                           + [_plain_number(self._value(e, m), m, 10) for e in self._entries])
            w.writerow(["Evaluation time", "eval_time", "s", ""]
                       + [f"{float(e.evaluation.eval_time):.6g}" for e in self._entries])
        return True

    def export_json(self, path: str) -> bool:
        """Everything: metrics (normalized + display unit), settings, primitives."""
        unit = self._eff_unit()
        inp = self._input
        doc = {
            "app": "ApproxBench",
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "unit": unit,
            "unit_label": dict(UNITS).get(unit, unit),
            "mesh": None if inp is None else {
                "name": inp.name, "path": inp.path, "vertices": inp.mesh.n_vertices,
                "faces": inp.mesh.n_faces, "diagonal_normalized": self._diag,
                "scale_original_to_normalized": self._scale,
                "center_original": np.asarray(inp.center).tolist(),
                "watertight": bool(inp.watertight)},
            "metrics": [{"key": m.key, "label": m.label, "dim": m.dim, "better": m.better,
                         "group": m.group, "unit": self._suffix(m), "description": m.description}
                        for m in METRICS],
            "entries": [],
        }
        for e in self._entries:
            ev = e.evaluation
            try:
                result = e.result.to_dict()
            except Exception as exc:     # noqa: BLE001
                result = {"error": str(exc)}
            doc["entries"].append({
                "column_id": e.column_id, "label": e.label, "method_id": e.method_id,
                "color": list(e.color), "params": e.params,
                "metrics_normalized": {m.key: _finite(self._raw(e, m.key)) for m in METRICS},
                "metrics_display": {m.key: _finite(self._value(e, m)) for m in METRICS},
                "tau_normalized": ev.tau, "eval_time": ev.eval_time,
                "num_distance_samples": {
                    "gt_to_approx": int(np.asarray(ev.gt_to_approx).size),
                    "approx_to_gt": int(np.asarray(ev.approx_to_gt).size)},
                "extra": ev.extra, "result": result})
        text = json.dumps(doc, default=_json_default, allow_nan=True, indent=1)
        Path(path).write_text(text, encoding="utf-8")
        return True

    def grab_current(self) -> QtGui.QPixmap:
        """Image of the current sub-tab (whole overview, GL maps composited)."""
        if not self._has_data():
            return self.grab()
        idx = self._tabs.currentIndex()
        self._refresh_current()
        if idx == self.OVERVIEW:
            return self._overview_content.grab()
        if idx == self.ERROR_MAPS:
            return self._grab_maps()
        return self._tabs.currentWidget().grab()

    def _grab_maps(self) -> QtGui.QPixmap:
        page = self._maps_page
        pm = page.grab()
        if not self._views or self._maps_stack.currentIndex() != 1:
            return pm
        p = QtGui.QPainter(pm)
        for v in self._views:
            pos = v.mapTo(page, QtCore.QPoint(0, 0))
            p.drawImage(QtCore.QRect(pos, v.size()), v.grab_image())
            overlay = getattr(v, "_overlay", None)
            if overlay is not None and overlay.isVisible():
                overlay.render(p, pos + overlay.pos(), QtGui.QRegion(),
                               QtWidgets.QWidget.RenderFlag.DrawChildren)
        p.end()
        return pm

    def save_png(self, path: str) -> bool:
        return bool(self.grab_current().save(path, "PNG"))
