"""Columns of the approximation page.

:class:`OriginalColumn` shows the input mesh, :class:`MethodColumn` one
approximation method: header (colour chip, editable title, "Run all"
checkbox, run / stop / remove), a status line, the settings panel and the 3-D
view.  Both share the same skeleton so the viewers line up side by side.
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.mesh import InputMesh, TriMesh
from ..methods.base import ApproxMethod, ApproxResult
from ..metrics.definitions import METRIC_BY_KEY, convert
from .param_panel import ParamPanel
from .viewer import MeshView

COLUMN_MIN_WIDTH = 300
GHOST_OPACITY = 0.18
GHOST_COLOR = (0.82, 0.84, 0.90, 1.0)
EMPTY_HINT = "Drop a mesh file here\nor use “Load mesh…”"
_ROW1_HEIGHT = 28
_ROW2_HEIGHT = 18


def mesh_color() -> tuple[float, float, float, float]:
    """EllipSDF's mesh colour (theme primary), if available."""
    try:
        import theme  # EllipSDF
        return (*theme.BLUE01, 1.0)
    except Exception:
        return (0.67, 0.67, 1.0, 1.0)


def make_icon(kind: str, rgb: tuple[int, int, int]) -> QtGui.QIcon:
    """Small vector icon ("play", "stop", "close") in the given colour."""
    size = 48
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    color = QtGui.QColor(*rgb)
    if kind == "play":
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(color)
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(14, 9), QtCore.QPointF(38, 24),
                                       QtCore.QPointF(14, 39)]))
    elif kind == "stop":
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QtCore.QRectF(13, 13, 22, 22), 3, 3)
    else:
        pen = QtGui.QPen(color, 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        p.setPen(pen)
        p.drawLine(QtCore.QPointF(15, 15), QtCore.QPointF(33, 33))
        p.drawLine(QtCore.QPointF(33, 15), QtCore.QPointF(15, 33))
    p.end()
    return QtGui.QIcon(pix)


def _fmt_seconds(s: float) -> str:
    if s < 60:
        return f"{s:.1f} s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}:{s:02d} min"
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d} h"


class ElidedLabel(QtWidgets.QLabel):
    """Single-line label that elides instead of widening its column."""

    TONES = {"normal": None, "error": (220, 60, 60), "warn": (215, 150, 40),
             "ok": None, "dim": None}

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._tone = "normal"
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setMinimumWidth(10)

    def set_tone(self, tone: str) -> None:
        if tone != self._tone:
            self._tone = tone
            self.update()

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(10, self.fontMetrics().height())

    def paintEvent(self, ev: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideRight, rect.width())
        rgb = self.TONES.get(self._tone)
        if rgb is not None:
            color = QtGui.QColor(*rgb)
        else:
            color = self.palette().color(QtGui.QPalette.WindowText)
            if self._tone == "dim":
                color.setAlpha(150)
        p.setPen(color)
        p.drawText(rect, int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter), text)
        p.end()


class ColorChip(QtWidgets.QLabel):
    def __init__(self, rgb: tuple[int, int, int], parent=None):
        super().__init__(parent)
        self.setFixedSize(12, 12)
        self.set_color(rgb)

    def set_color(self, rgb) -> None:
        r, g, b = (int(c) for c in rgb[:3])
        self.setStyleSheet(f"QLabel {{ background: rgb({r},{g},{b}); border-radius: 3px; }}")


class _ColumnBase(QtWidgets.QFrame):
    """Colour strip, two header rows, then a vertical splitter (panel | view)."""

    def __init__(self, rgb: tuple[int, int, int], parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setMinimumWidth(COLUMN_MIN_WIDTH)
        self._rgb = tuple(int(c) for c in rgb)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)
        self.strip = QtWidgets.QFrame(self)
        self.strip.setFixedHeight(3)
        self._paint_strip()
        outer.addWidget(self.strip)

        inner = QtWidgets.QVBoxLayout()
        inner.setContentsMargins(5, 4, 5, 4)
        inner.setSpacing(3)
        outer.addLayout(inner, 1)

        self.row1 = QtWidgets.QHBoxLayout()
        self.row1.setSpacing(4)
        row1w = QtWidgets.QWidget(self)
        row1w.setFixedHeight(_ROW1_HEIGHT)
        row1w.setLayout(self.row1)
        self.row1.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(row1w)

        self.row2 = QtWidgets.QHBoxLayout()
        self.row2.setSpacing(6)
        self.row2.setContentsMargins(0, 0, 0, 0)
        row2w = QtWidgets.QWidget(self)
        row2w.setFixedHeight(_ROW2_HEIGHT)
        row2w.setLayout(self.row2)
        inner.addWidget(row2w)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        inner.addWidget(self.splitter, 1)

        self.view = MeshView(self)
        self.view.set_overlay_text(EMPTY_HINT)
        self._inp: InputMesh | None = None

    def _paint_strip(self) -> None:
        r, g, b = self._rgb
        self.strip.setStyleSheet(f"QFrame {{ background: rgb({r},{g},{b}); border: none; }}")

    def _finish_splitter(self, top: QtWidgets.QWidget) -> None:
        self.splitter.addWidget(top)
        self.splitter.addWidget(self.view)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([300, 600])

    @property
    def color(self) -> tuple[int, int, int]:
        return self._rgb

    @property
    def input(self) -> InputMesh | None:
        return self._inp

    def set_up_axis(self, axis: str) -> None:
        self.view.set_up_axis(axis)

    def frame_input(self) -> None:
        if self._inp is not None:
            lo, hi = self._inp.mesh.bounds()
            self.view.frame(lo, hi)


# ── original ─────────────────────────────────────────────────────────────────

class OriginalColumn(_ColumnBase):
    """First, fixed column: the input mesh and its properties."""

    column_id = "original"

    def __init__(self, parent=None):
        super().__init__((150, 152, 160), parent)
        self.chip = ColorChip(self._rgb, self)
        self.row1.addWidget(self.chip)
        title = QtWidgets.QLabel("Original", self)
        f = title.font()
        f.setBold(True)
        title.setFont(f)
        self.row1.addWidget(title, 1)

        self.file_label = ElidedLabel("No mesh loaded", self)
        self.file_label.set_tone("dim")
        self.row2.addWidget(self.file_label, 1)

        info = QtWidgets.QWidget(self)
        form = QtWidgets.QFormLayout(info)
        form.setContentsMargins(4, 4, 4, 4)
        form.setVerticalSpacing(3)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self._fields: dict[str, QtWidgets.QLabel] = {}
        for key, label in [("file", "File"), ("vertices", "Vertices"), ("faces", "Faces"),
                           ("watertight", "Watertight"), ("extents", "Extents"),
                           ("diagonal", "Diagonal"), ("scale", "Normalization")]:
            value = QtWidgets.QLabel("–", info)
            value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            value.setWordWrap(True)
            value.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            self._fields[key] = value
            form.addRow(label, value)
        area = QtWidgets.QScrollArea(self)
        area.setWidgetResizable(True)
        area.setFrameShape(QtWidgets.QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        area.setWidget(info)
        self._finish_splitter(area)

    def set_input(self, inp: InputMesh | None) -> None:
        self._inp = inp
        self.view.clear_layers()
        if inp is None:
            self.file_label.setText("No mesh loaded")
            for v in self._fields.values():
                v.setText("–")
            self.view.set_overlay_text(EMPTY_HINT)
            return
        self.view.set_layer("mesh", inp.mesh, color=mesh_color())
        self.file_label.setText(inp.path)
        self.file_label.setToolTip(inp.path)
        ext = inp.info.get("extent_original") or list(np.asarray(inp.to_original_length(
            inp.mesh.bounds()[1] - inp.mesh.bounds()[0])))
        diag_orig = float(np.linalg.norm(np.asarray(ext, float)))
        self._fields["file"].setText(inp.name)
        self._fields["file"].setToolTip(inp.path)
        self._fields["vertices"].setText(f"{inp.mesh.n_vertices:,}")
        self._fields["faces"].setText(f"{inp.mesh.n_faces:,}")
        self._fields["watertight"].setText("yes" if inp.watertight else "no")
        self._fields["extents"].setText(" × ".join(f"{float(e):.4g}" for e in ext))
        self._fields["diagonal"].setText(f"{diag_orig:.4g}  (normalized {inp.diagonal:.4g})")
        self._fields["scale"].setText(f"longest axis = 2, scale × {inp.scale:.4g}")
        self.view.set_overlay_text(f"{inp.mesh.n_vertices:,} vertices · {inp.mesh.n_faces:,} faces")


# ── method ───────────────────────────────────────────────────────────────────

class MethodColumn(_ColumnBase):
    """One approximation method with its settings, status and 3-D view.

    Signals
    -------
    runRequested(object)       ▶ pressed (argument: this column)
    stopRequested(object)      ■ pressed
    removeRequested(object)    ✕ pressed
    titleEdited(object)        the title was edited
    resultChanged(object)      a result / evaluation was set or cleared
    logMessage(object, str)    a log line from the method (or an error)
    """

    runRequested = QtCore.Signal(object)
    stopRequested = QtCore.Signal(object)
    removeRequested = QtCore.Signal(object)
    titleEdited = QtCore.Signal(object)
    resultChanged = QtCore.Signal(object)
    logMessage = QtCore.Signal(object, str)

    def __init__(self, method_cls: type[ApproxMethod], column_id: str, title: str,
                 rgb: tuple[int, int, int] | None = None, parent=None):
        super().__init__(rgb or method_cls.color, parent)
        self.method_cls = method_cls
        self.method = method_cls()
        self.column_id = column_id

        # results
        self.result: ApproxResult | None = None
        self.run_params: dict | None = None
        self.evaluation = None
        self.eval_key = None
        self._shown: tuple[TriMesh, np.ndarray] | None = None
        self._preview_info: ApproxResult | None = None
        self._worker = None
        self._state = "idle"           # idle queued running done failed cancelled
        self._message = ""
        self._error = ""
        self._measuring = False
        self._elapsed = 0.0
        self._ghost_visible = False
        self._clock = QtCore.QElapsedTimer()
        self._tick = QtCore.QTimer(self)
        self._tick.setInterval(250)
        self._tick.timeout.connect(self._update_elapsed)

        # header row 1
        self.chip = ColorChip(self._rgb, self)
        self.row1.addWidget(self.chip)
        self.title_edit = QtWidgets.QLineEdit(title, self)
        self.title_edit.setCursorPosition(0)
        f = self.title_edit.font()
        f.setBold(True)
        self.title_edit.setFont(f)
        self.title_edit.setFrame(False)
        self.title_edit.setMinimumWidth(60)
        self.title_edit.setStyleSheet("QLineEdit { background: transparent; }")
        tip = method_cls.name
        if method_cls.description:
            tip += "\n" + method_cls.description
        if method_cls.reference:
            tip += "\n" + method_cls.reference
        self.title_edit.setToolTip(tip + "\n\n(click to rename this column)")
        self.title_edit.editingFinished.connect(self._on_title_edited)
        self.row1.addWidget(self.title_edit, 1)

        self.include_box = QtWidgets.QCheckBox("Run all", self)
        self.include_box.setChecked(True)
        self.include_box.setToolTip("Include this column in “Run all”.")
        self.row1.addWidget(self.include_box)

        self.run_button = self._tool_button(
            "play", (80, 185, 95), "Run this column (queued after running columns)")
        self.stop_button = self._tool_button(
            "stop", (225, 90, 75), "Stop this column / remove it from the queue")
        self.remove_button = self._tool_button("close", (150, 152, 160), "Remove this column")
        self.stop_button.setEnabled(False)
        self.run_button.clicked.connect(lambda: self.runRequested.emit(self))
        self.stop_button.clicked.connect(lambda: self.stopRequested.emit(self))
        self.remove_button.clicked.connect(lambda: self.removeRequested.emit(self))
        for b in (self.run_button, self.stop_button, self.remove_button):
            self.row1.addWidget(b)

        # header row 2 (status)
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedSize(80, 10)
        self.progress_bar.hide()
        self.row2.addWidget(self.progress_bar)
        self.status_label = ElidedLabel("", self)
        self.row2.addWidget(self.status_label, 1)
        self.time_label = QtWidgets.QLabel("", self)
        self.time_label.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        self.row2.addWidget(self.time_label)

        # settings + view
        self.params = ParamPanel(self.method, self)
        self.params.changed.connect(self._on_params_changed)
        self.param_area = QtWidgets.QScrollArea(self)
        self.param_area.setWidgetResizable(True)
        self.param_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.param_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.param_area.setWidget(self.params)
        self.param_area.setMinimumHeight(60)
        self._finish_splitter(self.param_area)
        self._update_status()

    def _tool_button(self, icon: str, rgb, tip: str) -> QtWidgets.QToolButton:
        b = QtWidgets.QToolButton(self)
        b.setIcon(make_icon(icon, rgb))
        b.setIconSize(QtCore.QSize(16, 16))
        b.setToolTip(tip)
        b.setAutoRaise(True)
        b.setFixedSize(24, 24)
        return b

    # ── simple properties ────────────────────────────────────────────────────
    def title(self) -> str:
        return self.title_edit.text().strip() or self.method_cls.name

    def set_title(self, title: str) -> None:
        self.title_edit.setText(title)
        self.title_edit.setCursorPosition(0)     # show the start of a long title

    def include(self) -> bool:
        return self.include_box.isChecked()

    def set_include(self, on: bool) -> None:
        self.include_box.setChecked(bool(on))

    @property
    def state(self) -> str:
        return self._state

    @property
    def running(self) -> bool:
        return self._worker is not None

    def has_result(self) -> bool:
        return self.result is not None

    def is_stale(self) -> bool:
        return (self.result is not None and self.run_params is not None
                and self.params.values() != self.run_params)

    def set_run_enabled(self, enabled: bool) -> None:
        self.run_button.setEnabled(bool(enabled))

    def state_dict(self) -> dict:
        """Persistent settings of this column."""
        return {"method": self.method_cls.id, "title": self.title(), "include": self.include(),
                "params": self.params.values(),
                "advanced_open": self.params.advanced_expanded()}

    # ── input / display ──────────────────────────────────────────────────────
    def set_input(self, inp: InputMesh | None) -> None:
        """New input mesh: drops the result (the caller cancelled runs first)."""
        self.detach_worker()
        self._inp = inp
        self.view.clear_layers()
        self.result = self.run_params = None
        self.evaluation = self.eval_key = None
        self._shown = self._preview_info = None
        self._state, self._message, self._error = "idle", "", ""
        self._elapsed = 0.0
        if inp is not None and self._ghost_visible:
            self._show_ghost()
        self._update_status()
        self._update_overlay()
        self.resultChanged.emit(self)

    def _show_ghost(self) -> None:
        if self._inp is not None and not self.view.has_layer("ghost"):
            self.view.set_layer("ghost", self._inp.mesh, color=GHOST_COLOR,
                                opacity=GHOST_OPACITY, depth=10)

    def set_ghost_visible(self, visible: bool) -> None:
        self._ghost_visible = bool(visible)
        if visible:
            self._show_ghost()
        self.view.set_layer_visible("ghost", self._ghost_visible)
        self.view.update()

    def _show_mesh(self, mesh: TriMesh | None, colors: np.ndarray | None) -> None:
        if mesh is None:
            self.view.clear_layer("result")
        else:
            self.view.set_layer("result", mesh, colors=colors, depth=0)
        self.view.update()

    # ── queue / worker ───────────────────────────────────────────────────────
    def set_queued(self, queued: bool) -> None:
        if queued:
            self._state = "queued"
            self._message = "Queued"
        elif self._state == "queued":
            self._state = "done" if self.result is not None else "idle"
            self._message = ""
        self._update_status()

    def attach_worker(self, worker, params: dict) -> None:
        """Bind a started :class:`MethodWorker` (called by the RunQueue)."""
        self.detach_worker()
        self._worker = worker
        self._pending_params = dict(params)
        self._preview_info = None
        self._state, self._message, self._error = "running", "Starting…", ""
        self._measuring = False
        self.progress_bar.setValue(0)
        self._clock.start()
        self._elapsed = 0.0
        self._tick.start()
        worker.progress.connect(self._on_progress)
        worker.preview.connect(self._on_preview)
        worker.log.connect(self._on_log)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        self._update_status()

    def detach_worker(self) -> None:
        """Ignore the current worker from now on (it may still be stopping)."""
        if self._worker is not None:
            for sig, slot in ((self._worker.progress, self._on_progress),
                              (self._worker.preview, self._on_preview),
                              (self._worker.log, self._on_log),
                              (self._worker.done, self._on_done),
                              (self._worker.failed, self._on_failed),
                              (self._worker.cancelled, self._on_cancelled)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._worker = None
        self._tick.stop()
        if self._state == "running":
            self._state = "cancelled"
            self._message = "Stopped"
            self._update_status()

    def _from_worker(self) -> bool:
        s = self.sender()
        return s is not None and s is self._worker

    @QtCore.Slot(float, str)
    def _on_progress(self, frac: float, msg: str) -> None:
        if not self._from_worker():
            return
        self.progress_bar.setValue(int(round(1000 * frac)))
        if msg:
            self._message = msg
        self._update_status()

    @QtCore.Slot(object, object, object)
    def _on_preview(self, result, mesh, colors) -> None:
        if not self._from_worker():
            return
        self._preview_info = result
        self._show_mesh(mesh, colors)
        self._update_overlay()

    @QtCore.Slot(str)
    def _on_log(self, msg: str) -> None:
        if self._from_worker():
            self.logMessage.emit(self, msg)

    def _end_run(self) -> None:
        self._elapsed = self._clock.elapsed() / 1000.0 if self._clock.isValid() else 0.0
        self._worker = None
        self._tick.stop()
        self.progress_bar.hide()

    @QtCore.Slot(object, object, object)
    def _on_done(self, result, mesh, colors) -> None:
        if not self._from_worker():
            return
        self._end_run()
        self.result = result
        self.run_params = dict(self._pending_params)
        self.evaluation = self.eval_key = None
        self._shown = (mesh, colors)
        self._preview_info = None
        self._show_mesh(mesh, colors)
        self._state, self._message = "done", "Done"
        self._update_status()
        self._update_overlay()
        self.resultChanged.emit(self)

    def _restore_previous(self) -> bool:
        """After a stop / failure: show the previous result again if there is one."""
        self._preview_info = None
        if self._shown is not None:
            self._show_mesh(*self._shown)
            return True
        return False

    @QtCore.Slot(str)
    def _on_failed(self, tb: str) -> None:
        if not self._from_worker():
            return
        self._end_run()
        self.report_error(tb, restore=True)

    @QtCore.Slot()
    def _on_cancelled(self) -> None:
        if not self._from_worker():
            return
        self._end_run()
        had_preview = self._preview_info is not None
        restored = self._restore_previous()
        self._state = "cancelled"
        if restored:
            self._message = "Stopped · previous result kept"
        elif had_preview:
            self._message = "Stopped · last preview shown (not measurable)"
            self._preview_info = None
        else:
            self._message = "Stopped"
        self._update_status()
        self._update_overlay()

    def report_error(self, tb: str, restore: bool = False) -> None:
        """Error state (red status, traceback in tooltip and log)."""
        restored = self._restore_previous() if restore else False
        lines = [ln for ln in str(tb).strip().splitlines() if ln.strip()]
        last = lines[-1].strip() if lines else "unknown error"
        self._state = "failed"
        self._error = str(tb)
        self._message = f"Failed: {last}" + (" · previous result kept" if restored else "")
        self.logMessage.emit(self, f"ERROR\n{tb.rstrip()}")
        self._update_status()
        self._update_overlay()

    # ── evaluation ───────────────────────────────────────────────────────────
    def set_measuring(self, on: bool) -> None:
        self._measuring = bool(on)
        self._update_status()

    def set_evaluation(self, evaluation, key=None) -> None:
        self.evaluation = evaluation
        self.eval_key = key if evaluation is not None else None
        self._measuring = False
        self._update_status()
        self._update_overlay()
        self.resultChanged.emit(self)

    def clear_evaluation(self) -> None:
        if self.evaluation is not None:
            self.set_evaluation(None)

    # ── status / overlay ─────────────────────────────────────────────────────
    def _on_title_edited(self) -> None:
        if not self.title_edit.text().strip():
            self.title_edit.setText(self.method_cls.name)
        self.title_edit.setCursorPosition(0)
        self.titleEdited.emit(self)

    def _on_params_changed(self) -> None:
        self._update_status()

    def _update_elapsed(self) -> None:
        if self._worker is not None and self._clock.isValid():
            self.time_label.setText(_fmt_seconds(self._clock.elapsed() / 1000.0))

    def _update_status(self) -> None:
        state = self._state
        tone, text, tip = "normal", self._message, ""
        running = state == "running"
        self.progress_bar.setVisible(running)
        self.stop_button.setEnabled(running or state == "queued")
        if state == "idle":
            text = "Ready" if self._inp is not None else "No mesh loaded"
            tone = "dim"
        elif state == "queued":
            text, tone = "Queued", "dim"
        elif state == "failed":
            tone, tip = "error", "\n".join(self._error.strip().splitlines()[-30:])
        elif state == "cancelled":
            tone = "warn"
        if state in ("done", "cancelled", "failed") and self.result is not None:
            if self._measuring:
                text, tone = "Measuring…", "normal"
            elif state == "done":
                text = "Done" + (" · measured" if self.evaluation is not None else "")
            if self.is_stale():
                text += " · settings changed (re-run to update)"
                tone = "error" if state == "failed" else "warn"
                tip = tip or "The settings differ from the ones used for the shown result."
        self.status_label.setText(text)
        self.status_label.set_tone(tone)
        self.status_label.setToolTip(tip or text)
        if running:
            self._update_elapsed()
        elif self._elapsed > 0 and state in ("done", "failed", "cancelled"):
            self.time_label.setText(_fmt_seconds(self._elapsed))
        else:
            self.time_label.setText("")

    def _update_overlay(self) -> None:
        if self._inp is None:
            self.view.set_overlay_text(EMPTY_HINT)
            return
        if self._preview_info is not None:
            r = self._preview_info
            self.view.set_overlay_text(f"Preview · {r.num_primitives:,} primitives")
            return
        r = self.result
        if r is None:
            self.view.set_overlay_text("")
            return
        if r.primitives is not None:
            n = r.num_primitives
            noun = "primitive" if r.kind == "mixed" else r.kind
            lines = [f"{n:,} {noun}{'' if n == 1 else 's'} · {r.num_params:,} parameters"]
            if r.kind == "mixed":
                types = r.primitives.types
                lines.append(f"{int((types == 1).sum())} cuboids · {int((types == 2).sum())} "
                             f"cylinders · {int((types == 0).sum())} ellipsoids")
        else:
            lines = [f"Mesh · {r.mesh.n_vertices:,} vertices · {r.mesh.n_faces:,} faces",
                     f"{r.num_params:,} parameters"]
        lines.append(f"Fit time {_fmt_seconds(float(r.fit_time))}")
        ev = self.evaluation
        if ev is not None:
            parts = []
            s = getattr(ev, "scalars", {}) or {}
            if s.get("chamfer_l1") is not None:
                v = convert(s["chamfer_l1"], METRIC_BY_KEY["chamfer_l1"], "diag_pct",
                            self._inp.diagonal, self._inp.scale)
                parts.append(f"Chamfer-L1 {v:.3g} % diag")
            if s.get("iou") is not None:
                v = convert(s["iou"], METRIC_BY_KEY["iou"], "diag_pct",
                            self._inp.diagonal, self._inp.scale)
                parts.append(f"IoU {v:.1f} %")
            if parts:
                lines.append(" · ".join(parts))
        self.view.set_overlay_text("\n".join(lines))
