"""ApproxBench main window.

Toolbar (load, add method, run all / stop, measure, view options, log),
an "Approximation" page with one column per method next to the original
mesh, an "Evaluation" page with the charts, a log dock and a status bar with
the global progress.  Fits run strictly one after another through the
:class:`RunQueue`; measuring and fitting never overlap (both use the GPU).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import time
import traceback
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.mesh import InputMesh, load_input_mesh
from ..methods.base import available_methods, discovery_errors
from ..metrics.definitions import EvalSettings
from ..paths import REPO_DIR, SETTINGS_FILE
from .method_column import COLUMN_MIN_WIDTH, MethodColumn, OriginalColumn
from .model import EvalEntry
from .param_panel import sanitize_params
from .runner import MetricsWorker, RunQueue, release_thread

DEFAULT_METHODS = ["ellipsdf", "morphit", "marching_primitives"]
MESH_FILTER = ("Meshes (*.obj *.ply *.stl *.off *.glb *.gltf *.fbx *.dae *.3mf);;"
               "All files (*)")
SETTINGS_VERSION = 1


def _b64(data: QtCore.QByteArray) -> str:
    return base64.b64encode(bytes(data)).decode("ascii")


def _unb64(text) -> QtCore.QByteArray | None:
    try:
        return QtCore.QByteArray(base64.b64decode(str(text)))
    except Exception:
        return None


def _variant_color(rgb: tuple[int, int, int], index: int) -> tuple[int, int, int]:
    """Colour of the ``index``-th column of the same method (0 = method colour)."""
    if index <= 0:
        return tuple(int(c) for c in rgb)
    c = QtGui.QColor(*rgb)
    h, s, v, _ = c.getHsv()
    step = (index + 1) // 2
    sign = 1 if index % 2 else -1
    h = (max(h, 0) + sign * 22 * step) % 360
    v = int(max(60, min(255, v + (-35 if index % 2 else 25))))
    out = QtGui.QColor.fromHsv(h, s, v)
    return out.red(), out.green(), out.blue()


# ── measurement settings dialog ──────────────────────────────────────────────

class EvalSettingsDialog(QtWidgets.QDialog):
    def __init__(self, settings: EvalSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Measurement settings")
        form = QtWidgets.QFormLayout()

        def spin(lo, hi, value, tip, adaptive=True):
            w = QtWidgets.QSpinBox(self)
            w.setRange(lo, hi)
            if adaptive:
                w.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
            w.setGroupSeparatorShown(True)
            w.setValue(int(value))
            w.setToolTip(tip)
            return w

        self.surface = spin(1_000, 50_000_000, settings.surface_samples,
                            "Points sampled on each surface for the distance metrics.")
        self.volume = spin(1_000, 50_000_000, settings.volume_samples,
                           "Monte-Carlo points for the volume metrics (IoU, coverage).")
        self.tau = QtWidgets.QDoubleSpinBox(self)
        self.tau.setRange(0.001, 50.0)
        self.tau.setDecimals(3)
        self.tau.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
        self.tau.setValue(float(settings.fscore_tau_pct))
        self.tau.setToolTip("Distance threshold of the F-score in % of the bounding-box diagonal.")
        self.tess = spin(0, 7, settings.tessellation,
                         "Icosphere subdivision used to turn primitives into surfaces.", False)
        self.seed = spin(0, 2**31 - 1, settings.seed, "Random seed of the samplers.", False)
        form.addRow("Surface samples", self.surface)
        form.addRow("Volume samples", self.volume)
        form.addRow("F-score τ [% diag]", self.tau)
        form.addRow("Tessellation", self.tess)
        form.addRow("Seed", self.seed)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
            | QtWidgets.QDialogButtonBox.RestoreDefaults, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QtWidgets.QDialogButtonBox.RestoreDefaults).clicked.connect(
            self._defaults)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        note = QtWidgets.QLabel("Changed settings take effect at the next “Measure”; every "
                                "column is then measured again.", self)
        note.setWordWrap(True)
        note.setEnabled(False)
        lay.addWidget(note)
        lay.addWidget(buttons)

    def _defaults(self) -> None:
        d = EvalSettings()
        self.surface.setValue(d.surface_samples)
        self.volume.setValue(d.volume_samples)
        self.tau.setValue(d.fscore_tau_pct)
        self.tess.setValue(d.tessellation)
        self.seed.setValue(d.seed)

    def settings(self) -> EvalSettings:
        return EvalSettings(surface_samples=self.surface.value(), volume_samples=self.volume.value(),
                            fscore_tau_pct=self.tau.value(), tessellation=self.tess.value(),
                            seed=self.seed.value())


# ── main window ──────────────────────────────────────────────────────────────

class MainWindow(QtWidgets.QMainWindow):
    """Signals: meshLoaded(object InputMesh), runsFinished(), measureFinished(str outcome)."""

    meshLoaded = QtCore.Signal(object)
    runsFinished = QtCore.Signal()
    measureFinished = QtCore.Signal(str)

    def __init__(self, settings_file: str | os.PathLike | None = None, parent=None):
        super().__init__(parent)
        self.settings_file = Path(settings_file) if settings_file else SETTINGS_FILE
        self.setWindowTitle("ApproxBench")
        self.setAcceptDrops(True)

        self._inp: InputMesh | None = None
        self._mesh_serial = 0
        self._columns: list[MethodColumn] = []
        self._col_counter = 0
        self._eval_settings = EvalSettings()
        self._gt_cache: tuple | None = None          # (key, GroundTruth)
        self._metrics_worker: MetricsWorker | None = None
        self._cam_syncing = False
        self._vsplit_syncing = False
        self._vsizes: list[int] | None = None
        self._up_axis = "y"
        self._last_dir = str(REPO_DIR / "meshes")
        self._has_saved_geometry = False
        self._pending_widths: list[int] | None = None
        self._shown_once = False
        self._closing = False
        self._methods = available_methods()

        self.queue = RunQueue(lambda: self._inp, self)
        self.queue.busyChanged.connect(self._on_queue_busy)
        self.queue.progress.connect(self._on_queue_progress)
        self.queue.columnStarted.connect(self._on_column_started)
        self.queue.columnEnded.connect(self._on_column_ended)

        self._publish_timer = QtCore.QTimer(self)
        self._publish_timer.setSingleShot(True)
        self._publish_timer.setInterval(0)
        self._publish_timer.timeout.connect(lambda: self._publish_entries(False))

        self._build_log_dock()
        self._build_central()
        self._build_toolbar()
        self._build_status_bar()

        self._restore(self._read_settings())
        self._report_discovery_errors()
        self._update_controls()

    # ── construction ─────────────────────────────────────────────────────────
    def _build_toolbar(self) -> None:
        tb = QtWidgets.QToolBar("Main", self)
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        tb.setIconSize(QtCore.QSize(16, 16))
        self.addToolBar(QtCore.Qt.TopToolBarArea, tb)
        self.toolbar = tb

        self.act_load = tb.addAction("Load mesh…", self.choose_mesh)
        self.act_load.setShortcut(QtGui.QKeySequence.Open)
        self.act_load.setToolTip("Load a mesh (OBJ, PLY, STL, GLB, FBX, …). "
                                 "You can also drop a file onto the window.")
        self.mesh_label = QtWidgets.QLabel("No mesh loaded", self)
        self.mesh_label.setContentsMargins(6, 0, 10, 0)
        self.mesh_label.setTextFormat(QtCore.Qt.RichText)
        tb.addWidget(self.mesh_label)
        tb.addSeparator()

        self.add_button = QtWidgets.QToolButton(self)
        self.add_button.setText("+ Add method")
        self.add_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.add_menu = QtWidgets.QMenu(self)
        self.add_menu.setToolTipsVisible(True)
        self.add_button.setMenu(self.add_menu)
        self._fill_add_menu()
        tb.addWidget(self.add_button)

        self.act_run_all = tb.addAction("Run all", self.run_all)
        self.act_run_all.setToolTip("Run every column whose “Run all” box is checked, "
                                    "one after another.")
        self.act_run_all.setShortcut(QtGui.QKeySequence("F5"))
        self.act_stop = tb.addAction("Stop", self.stop_all)
        self.act_stop.setToolTip("Stop the running column and clear the queue.")
        self.act_stop.setShortcut(QtGui.QKeySequence("Shift+F5"))
        tb.addSeparator()

        self.act_measure = tb.addAction("Measure", self.measure)
        self.act_measure.setToolTip("Compute the quality metrics of every finished column "
                                    "and show them on the Evaluation page.")
        self.gear_button = QtWidgets.QToolButton(self)
        self.gear_button.setText("⚙")
        self.gear_button.setToolTip("Measurement settings…")
        self.gear_button.setAutoRaise(True)
        self.gear_button.clicked.connect(self.edit_eval_settings)
        tb.addWidget(self.gear_button)
        tb.addSeparator()

        self.link_box = QtWidgets.QCheckBox("Link cameras", self)
        self.link_box.setChecked(True)
        self.link_box.setToolTip("Moving the camera in one view moves all views.")
        self.link_box.toggled.connect(self._on_link_toggled)
        self.ghost_box = QtWidgets.QCheckBox("Show original", self)
        self.ghost_box.setToolTip("Show the input mesh as a translucent ghost in every method view.")
        self.ghost_box.toggled.connect(self._on_ghost_toggled)
        self.up_combo = QtWidgets.QComboBox(self)
        self.up_combo.addItem("Up axis: Y", "y")
        self.up_combo.addItem("Up axis: Z", "z")
        self.up_combo.setToolTip("Which mesh axis points up in the 3-D views.")
        self.up_combo.currentIndexChanged.connect(self._on_up_axis_changed)
        for w in (self.link_box, self.ghost_box, self.up_combo):
            box = QtWidgets.QWidget(self)
            lay = QtWidgets.QHBoxLayout(box)
            lay.setContentsMargins(6, 0, 6, 0)
            lay.addWidget(w)
            tb.addWidget(box)

        spacer = QtWidgets.QWidget(self)
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.act_log = self.log_dock.toggleViewAction()
        self.act_log.setText("Log")
        self.act_log.setToolTip("Show / hide the log (method output, errors).")
        tb.addAction(self.act_log)

    def _fill_add_menu(self) -> None:
        self.add_menu.clear()
        for mid, cls in sorted(self._methods.items(), key=lambda kv: kv[1].name.lower()):
            act = self.add_menu.addAction(cls.name)
            tip = cls.description or cls.name
            if cls.reference:
                tip += "\n" + cls.reference
            act.setToolTip(tip)
            pix = QtGui.QPixmap(12, 12)
            pix.fill(QtGui.QColor(*cls.color))
            act.setIcon(QtGui.QIcon(pix))
            act.triggered.connect(lambda _=False, m=mid: self._add_column_from_menu(m))
        errors = discovery_errors()
        if errors:
            self.add_menu.addSeparator()
            for name, tb in errors.items():
                act = self.add_menu.addAction(f"{name} (failed to load)")
                act.setEnabled(False)
                act.setToolTip(tb.strip().splitlines()[-1] if tb.strip() else name)
        if not self._methods and not errors:
            act = self.add_menu.addAction("No methods found")
            act.setEnabled(False)

    def _build_central(self) -> None:
        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.setDocumentMode(True)

        self.col_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.col_splitter.setChildrenCollapsible(False)
        self.col_splitter.setHandleWidth(6)
        self.original = OriginalColumn()
        self._wire_view(self.original.view)
        self.original.splitter.splitterMoved.connect(self._on_vsplit_moved)
        self.col_splitter.addWidget(self.original)
        self.col_splitter.setStretchFactor(0, 1)     # all columns grow alike (e.g. on maximize)

        self.col_area = QtWidgets.QScrollArea(self)
        self.col_area.setWidgetResizable(True)
        self.col_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.col_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.col_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.col_area.setWidget(self.col_splitter)
        self.tabs.addTab(self.col_area, "Approximation")

        self.eval_view = None
        self._eval_import_error = ""
        try:
            from .evaluation_view import EvaluationView
            self.eval_view = EvaluationView(self)
            page = self.eval_view
        except Exception:
            self._eval_import_error = traceback.format_exc()
            page = QtWidgets.QLabel("The evaluation view could not be loaded – see Log.", self)
            page.setAlignment(QtCore.Qt.AlignCenter)
        self.tabs.addTab(page, "Evaluation")
        self.setCentralWidget(self.tabs)
        if self._eval_import_error:
            self.log("Evaluation view unavailable:\n" + self._eval_import_error.rstrip())

    def _build_log_dock(self) -> None:
        self.log_dock = QtWidgets.QDockWidget("Log", self)
        self.log_dock.setObjectName("log_dock")
        self.log_dock.setAllowedAreas(QtCore.Qt.BottomDockWidgetArea | QtCore.Qt.TopDockWidgetArea
                                      | QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.log_edit = QtWidgets.QPlainTextEdit(self.log_dock)
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumBlockCount(50000)
        self.log_edit.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        font.setPointSize(max(8, font.pointSize() - 1))
        self.log_edit.setFont(font)
        self.log_dock.setWidget(self.log_edit)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        self.status_progress = QtWidgets.QProgressBar(self)
        self.status_progress.setRange(0, 1000)
        self.status_progress.setFixedWidth(260)
        self.status_progress.setMaximumHeight(16)
        self.status_progress.setTextVisible(True)
        self.status_progress.setFormat("%p %")
        self.status_progress.hide()
        sb.addPermanentWidget(self.status_progress)

    def _wire_view(self, view) -> None:
        view.cameraChanged.connect(self._on_camera_changed)
        view.fileDropped.connect(self.load_mesh)

    # ── logging ──────────────────────────────────────────────────────────────
    def log(self, message: str, source: str | None = None) -> None:
        stamp = time.strftime("%H:%M:%S")
        prefix = f"[{stamp}] " + (f"{source}: " if source else "")
        self.log_edit.appendPlainText(prefix + str(message).rstrip("\n"))

    def _report_discovery_errors(self) -> None:
        errors = discovery_errors()
        for name, tb in errors.items():
            self.log(f"Method module '{name}' failed to load:\n{tb.rstrip()}")
        if errors:
            self.statusBar().showMessage(
                f"{len(errors)} method module(s) failed to load – see Log.", 15000)

    # ── columns ──────────────────────────────────────────────────────────────
    @property
    def columns(self) -> list[MethodColumn]:
        return list(self._columns)

    def column(self, column_id: str) -> MethodColumn | None:
        return next((c for c in self._columns if c.column_id == column_id), None)

    def _unique_title(self, name: str) -> str:
        used = {c.title() for c in self._columns}
        if name not in used:
            return name
        n = 2
        while f"{name} ({n})" in used:
            n += 1
        return f"{name} ({n})"

    def _add_column_from_menu(self, method_id: str) -> None:
        col = self.add_column(method_id)
        if col is not None:
            self.tabs.setCurrentIndex(0)
            QtCore.QTimer.singleShot(0, lambda: self.col_area.ensureWidgetVisible(col, 0, 0))

    def add_column(self, method_id: str, title: str | None = None, include: bool = True,
                   params: dict | None = None, advanced_open: bool = False) -> MethodColumn | None:
        cls = self._methods.get(method_id)
        if cls is None:
            self.log(f"Unknown method '{method_id}' – column skipped.")
            return None
        same = sum(1 for c in self._columns if c.method_cls.id == method_id)
        self._col_counter += 1
        title = str(title).strip() if title else ""
        if not title or title in {c.title() for c in self._columns}:
            title = self._unique_title(title or cls.name)
        col = MethodColumn(cls, f"{method_id}-{self._col_counter}", title,
                           _variant_color(cls.color, same))
        if params is not None:
            col.params.set_values(sanitize_params(cls, params))
        col.set_include(include)
        col.params.set_advanced_expanded(advanced_open)
        col.runRequested.connect(self.run_column)
        col.stopRequested.connect(self.queue.cancel_column)
        col.removeRequested.connect(self.remove_column)
        col.titleEdited.connect(lambda _c: self._schedule_publish())
        col.resultChanged.connect(lambda _c: self._on_column_result_changed())
        col.logMessage.connect(lambda c, m: self.log(m, c.title()))
        col.include_box.toggled.connect(lambda _on: self._update_controls())
        col.splitter.splitterMoved.connect(self._on_vsplit_moved)
        self._wire_view(col.view)

        col.set_up_axis(self._up_axis)
        col.set_ghost_visible(self.ghost_box.isChecked() if hasattr(self, "ghost_box") else False)
        col.set_input(self._inp)
        if self._inp is not None:
            col.frame_input()
            if self.link_box.isChecked():
                col.view.apply_camera_state(self._copy_state(self.original.view.camera_state()))
        self.col_splitter.addWidget(col)
        self.col_splitter.setStretchFactor(self.col_splitter.indexOf(col), 1)
        self._columns.append(col)
        if self._shown_once:
            col.splitter.setSizes(self.original.splitter.sizes())
            QtCore.QTimer.singleShot(0, self._after_column_added)
        self._update_controls()
        return col

    def _after_column_added(self) -> None:
        self._equalize_widths()
        self._apply_vsizes(self.original.splitter.sizes())

    def remove_column(self, col: MethodColumn) -> None:
        if col not in self._columns:
            return
        self.queue.cancel_column(col)
        col.detach_worker()
        self._columns.remove(col)
        col.hide()
        col.setParent(None)
        col.deleteLater()
        self._schedule_publish()
        self._update_controls()

    # ── mesh ─────────────────────────────────────────────────────────────────
    @property
    def input_mesh(self) -> InputMesh | None:
        return self._inp

    def choose_mesh(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load mesh", self._last_dir,
                                                        MESH_FILTER)
        if path:
            self.load_mesh(path)

    def load_mesh(self, path: str) -> bool:
        """Load ``path``; cancels runs and clears every result."""
        if not path:
            return False
        path = str(path)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.statusBar().showMessage(f"Loading {path} …")
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        try:
            inp = load_input_mesh(path)
        except Exception:
            QtWidgets.QApplication.restoreOverrideCursor()
            tb = traceback.format_exc()
            self.log(f"Could not load {path}:\n{tb.rstrip()}")
            self.statusBar().showMessage("Loading failed – see Log.", 10000)
            QtWidgets.QMessageBox.warning(self, "Load mesh",
                                          f"Could not load\n{path}\n\n{tb.strip().splitlines()[-1]}")
            return False
        QtWidgets.QApplication.restoreOverrideCursor()

        # cancel everything that refers to the old mesh
        self.queue.stop_all()
        if self._metrics_worker is not None:
            self._metrics_worker.cancel()
        self._inp = inp
        self._mesh_serial += 1
        self._gt_cache = None
        self._last_dir = str(Path(path).resolve().parent)

        wt = "watertight" if inp.watertight else "<span style='color:#d7962a'>not watertight</span>"
        self.mesh_label.setText(f"<b>{inp.name}</b> · {inp.mesh.n_vertices:,} vertices · "
                                f"{inp.mesh.n_faces:,} faces · {wt}")
        self.mesh_label.setToolTip(inp.path)
        self.setWindowTitle(f"ApproxBench — {inp.name}")
        self.original.set_input(inp)
        for col in self._columns:
            col.set_input(inp)
        self._frame_all()
        self._eval_call("set_input", inp)
        self._eval_call("clear")
        self.log(f"Loaded {inp.path}: {inp.mesh.n_vertices:,} vertices, {inp.mesh.n_faces:,} faces, "
                 f"{'watertight' if inp.watertight else 'not watertight'}")
        self.statusBar().showMessage(f"Loaded {inp.name}", 5000)
        self._update_controls()
        self.meshLoaded.emit(inp)
        return True

    def _frame_all(self) -> None:
        if self._inp is None:
            return
        lo, hi = self._inp.mesh.bounds()
        for v in self._views():
            v.frame(lo, hi)

    # ── running ──────────────────────────────────────────────────────────────
    def run_column(self, col: MethodColumn) -> None:
        if self._inp is None:
            self.statusBar().showMessage("Load a mesh first.", 5000)
            return
        if self._metrics_worker is not None:
            self.statusBar().showMessage("Wait until measuring has finished.", 5000)
            return
        self.queue.enqueue([col])

    def run_all(self) -> None:
        if self._inp is None:
            self.statusBar().showMessage("Load a mesh first.", 5000)
            return
        if self._metrics_worker is not None:
            return
        cols = [c for c in self._columns if c.include()]
        if not cols:
            self.statusBar().showMessage("No column has “Run all” checked.", 5000)
            return
        self.tabs.setCurrentIndex(0)
        self.queue.enqueue(cols)

    def stop_all(self) -> None:
        self.queue.stop_all()
        if self._metrics_worker is not None:
            self._metrics_worker.cancel()
            self.statusBar().showMessage("Stopping measurement …")

    def _on_queue_busy(self, busy: bool) -> None:
        if not busy:
            self.status_progress.hide()
            if not self._closing:
                self.statusBar().showMessage("Runs finished.", 5000)
            self.runsFinished.emit()
        self._update_controls()

    def _on_queue_progress(self, frac: float, msg: str) -> None:
        self.status_progress.show()
        self.status_progress.setValue(int(round(1000 * frac)))
        self.statusBar().showMessage(msg)

    def _on_column_started(self, col) -> None:
        if col in self._columns:
            self.log(f"Started with {json.dumps(col.params.values(), sort_keys=True)}", col.title())

    def _on_column_ended(self, col, outcome: str) -> None:
        if col not in self._columns:
            return
        if outcome == "done" and col.result is not None:
            r = col.result
            self.log(f"Done: {r.num_primitives} primitives, {r.num_params} parameters, "
                     f"fit {r.fit_time:.2f} s", col.title())
        elif outcome == "failed":
            self.statusBar().showMessage(f"{col.title()} failed – see Log.", 10000)
        else:
            self.log("Stopped", col.title())
        self._update_controls()

    # ── measuring ────────────────────────────────────────────────────────────
    @property
    def eval_settings(self) -> EvalSettings:
        return self._eval_settings

    def set_eval_settings(self, settings: EvalSettings) -> None:
        if settings != self._eval_settings:
            self._eval_settings = settings
            self._gt_cache = None

    def edit_eval_settings(self) -> None:
        dlg = EvalSettingsDialog(self._eval_settings, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.set_eval_settings(dlg.settings())

    def _eval_key(self) -> tuple:
        return (self._mesh_serial, tuple(sorted(dataclasses.asdict(self._eval_settings).items())))

    def measure(self) -> None:
        if self.queue.is_busy() or self._metrics_worker is not None:
            self.statusBar().showMessage("Wait until the running job has finished.", 5000)
            return
        if self._inp is None:
            self.statusBar().showMessage("Load a mesh first.", 5000)
            return
        cols = [c for c in self._columns if c.result is not None]
        if not cols:
            self.statusBar().showMessage("Nothing to measure – run a method first.", 5000)
            return
        key = self._eval_key()
        todo = [c for c in cols if c.evaluation is None or c.eval_key != key]
        if not todo:
            self._publish_entries(True)
            self.statusBar().showMessage("All columns are measured already.", 5000)
            self.measureFinished.emit("done")
            return
        gt = self._gt_cache[1] if self._gt_cache and self._gt_cache[0] == key else None
        worker = MetricsWorker(self._inp, dataclasses.replace(self._eval_settings),
                               [(c.column_id, c.result) for c in todo], gt,
                               {c.column_id: c.title() for c in todo})
        worker.key = key
        worker.serial = self._mesh_serial
        worker.progress.connect(self._on_metrics_progress)
        worker.gtReady.connect(self._on_metrics_gt)
        worker.columnStarted.connect(self._on_metrics_column_started)
        worker.columnDone.connect(self._on_metrics_column_done)
        worker.columnFailed.connect(self._on_metrics_column_failed)
        worker.failed.connect(self._on_metrics_failed)
        worker.cancelled.connect(self._on_metrics_cancelled)
        worker.allDone.connect(self._on_metrics_all_done)
        worker.finished.connect(self._on_metrics_finished)
        self._metrics_worker = worker
        self._metrics_started = time.perf_counter()
        self.queue.set_blocked(True)
        self.log(f"Measuring {len(todo)} column(s) with {dataclasses.asdict(self._eval_settings)}"
                 + ("" if gt is None else " (cached ground truth)"))
        self.status_progress.setValue(0)
        self.status_progress.show()
        self._update_controls()
        worker.start()

    def _metrics_sender(self) -> MetricsWorker | None:
        w = self.sender()
        if w is not None and w is self._metrics_worker and w.serial == self._mesh_serial:
            return w
        return None

    def _on_metrics_progress(self, frac: float, msg: str) -> None:
        if self._metrics_sender() is None:
            return
        self.status_progress.setValue(int(round(1000 * frac)))
        self.statusBar().showMessage(msg)

    def _on_metrics_gt(self, gt) -> None:
        w = self._metrics_sender()
        if w is not None:
            self._gt_cache = (w.key, gt)

    def _on_metrics_column_started(self, cid: str) -> None:
        if self._metrics_sender() is not None and (col := self.column(cid)) is not None:
            col.set_measuring(True)

    def _on_metrics_column_done(self, cid: str, evaluation) -> None:
        w = self._metrics_sender()
        col = self.column(cid)
        if w is None or col is None:
            return
        col.set_evaluation(evaluation, w.key)

    def _on_metrics_column_failed(self, cid: str, tb: str) -> None:
        col = self.column(cid)
        if self._metrics_sender() is None or col is None:
            return
        col.set_measuring(False)
        self.log(f"Measuring failed:\n{tb.rstrip()}", col.title())
        self.statusBar().showMessage(f"Measuring {col.title()} failed – see Log.", 10000)

    def _clear_measuring_flags(self) -> None:
        for c in self._columns:
            c.set_measuring(False)

    def _on_metrics_failed(self, tb: str) -> None:
        if self._metrics_sender() is None:
            return
        self._clear_measuring_flags()
        self.log(f"Measuring failed:\n{tb.rstrip()}")
        self.statusBar().showMessage("Measuring failed – see Log.", 10000)

    def _on_metrics_cancelled(self) -> None:
        if self.sender() is self._metrics_worker:
            self._clear_measuring_flags()
            self.log("Measuring stopped.")

    def _on_metrics_all_done(self) -> None:
        if self._metrics_sender() is None:
            return
        self._clear_measuring_flags()
        dt = time.perf_counter() - getattr(self, "_metrics_started", time.perf_counter())
        self.log(f"Measured in {dt:.1f} s.")
        self.statusBar().showMessage(f"Measured in {dt:.1f} s.", 5000)
        self._publish_entries(True)

    def _on_metrics_finished(self) -> None:
        w = self.sender()
        if w is not self._metrics_worker:
            return
        outcome = w.outcome or "failed"
        self._metrics_worker = None
        release_thread(w)
        self.status_progress.hide()
        self.queue.set_blocked(False)
        self._update_controls()
        self.measureFinished.emit(outcome)

    def _entries(self) -> list[EvalEntry]:
        return [EvalEntry(c.column_id, c.title(), c.method_cls.id, c.color, c.result,
                          c.evaluation, dict(c.run_params or {}))
                for c in self._columns if c.result is not None and c.evaluation is not None]

    def _publish_entries(self, switch: bool) -> None:
        if self.eval_view is None:
            return
        self._eval_call("set_entries", self._entries())
        if switch:
            self.tabs.setCurrentIndex(1)

    def _schedule_publish(self) -> None:
        if self._metrics_worker is None:
            self._publish_timer.start()

    def _on_column_result_changed(self) -> None:
        self._schedule_publish()
        self._update_controls()

    def _eval_call(self, name: str, *args) -> None:
        if self.eval_view is None:
            return
        try:
            getattr(self.eval_view, name)(*args)
        except Exception:
            self.log(f"EvaluationView.{name} failed:\n{traceback.format_exc().rstrip()}")

    # ── views ────────────────────────────────────────────────────────────────
    def _views(self) -> list:
        return [self.original.view] + [c.view for c in self._columns]

    @staticmethod
    def _copy_state(state: dict) -> dict:
        out = dict(state)
        c = out.get("center")
        if isinstance(c, QtGui.QVector3D):
            out["center"] = QtGui.QVector3D(c)      # never share the mutable vector
        return out

    def _on_camera_changed(self, state: dict) -> None:
        if self._cam_syncing or not self.link_box.isChecked():
            return
        src = self.sender()
        self._cam_syncing = True
        try:
            for v in self._views():
                if v is not src:
                    v.apply_camera_state(self._copy_state(state))
        finally:
            self._cam_syncing = False

    def _on_link_toggled(self, on: bool) -> None:
        if on:
            state = self.original.view.camera_state()
            self._cam_syncing = True
            try:
                for v in self._views()[1:]:
                    v.apply_camera_state(self._copy_state(state))
            finally:
                self._cam_syncing = False

    def _on_ghost_toggled(self, on: bool) -> None:
        for c in self._columns:
            c.set_ghost_visible(on)

    def _on_up_axis_changed(self, _index: int) -> None:
        axis = self.up_combo.currentData() or "y"
        if axis == self._up_axis:
            return
        self._up_axis = axis
        self.original.set_up_axis(axis)
        for c in self._columns:
            c.set_up_axis(axis)
        self._eval_call("set_up_axis", axis)
        self._frame_all()

    def _on_vsplit_moved(self, _pos: int, _index: int) -> None:
        if self._vsplit_syncing:
            return
        src = self.sender()
        if not isinstance(src, QtWidgets.QSplitter):
            return
        sizes = src.sizes()
        self._vsizes = sizes
        self._vsplit_syncing = True
        try:
            for s in [self.original.splitter] + [c.splitter for c in self._columns]:
                if s is not src:
                    s.setSizes(sizes)
        finally:
            self._vsplit_syncing = False

    # ── controls ─────────────────────────────────────────────────────────────
    def _update_controls(self) -> None:
        if not hasattr(self, "act_run_all"):
            return
        busy = self.queue.is_busy()
        measuring = self._metrics_worker is not None
        has_mesh = self._inp is not None
        self.act_run_all.setEnabled(has_mesh and not measuring
                                    and any(c.include() for c in self._columns))
        self.act_stop.setEnabled(busy or measuring)
        self.act_measure.setEnabled(has_mesh and not busy and not measuring
                                    and any(c.result is not None for c in self._columns))
        self.gear_button.setEnabled(not measuring)
        for c in self._columns:
            c.set_run_enabled(has_mesh and not measuring)

    # ── persistence ──────────────────────────────────────────────────────────
    def _read_settings(self) -> dict | None:
        try:
            data = json.loads(self.settings_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except Exception:
            self.log(f"Could not read {self.settings_file}:\n{traceback.format_exc().rstrip()}")
            return None

    def settings_dict(self) -> dict:
        return {
            "version": SETTINGS_VERSION,
            "columns": [c.state_dict() for c in self._columns],
            "geometry": _b64(self.saveGeometry()),
            "window_state": _b64(self.saveState(SETTINGS_VERSION)),
            "column_widths": self.col_splitter.sizes(),
            "vertical_sizes": self._vsizes or self.original.splitter.sizes(),
            "link_cameras": self.link_box.isChecked(),
            "show_original": self.ghost_box.isChecked(),
            "up_axis": self._up_axis,
            "tab": self.tabs.currentIndex(),
            "eval_settings": dataclasses.asdict(self._eval_settings),
            "last_dir": self._last_dir,
        }

    def save_settings(self) -> bool:
        try:
            data = json.dumps(self.settings_dict(), indent=1, default=str)
            tmp = self.settings_file.with_suffix(self.settings_file.suffix + ".tmp")
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, self.settings_file)
            return True
        except Exception:
            self.log(f"Could not save settings:\n{traceback.format_exc().rstrip()}")
            return False

    def _restore(self, s: dict | None) -> None:
        s = s if isinstance(s, dict) else {}
        cols = s.get("columns")
        if not isinstance(cols, list):
            for mid in DEFAULT_METHODS:
                if mid in self._methods:
                    self.add_column(mid)
        else:
            for c in cols:
                if not isinstance(c, dict):
                    continue
                self.add_column(str(c.get("method", "")), title=c.get("title"),
                                include=bool(c.get("include", True)), params=c.get("params"),
                                advanced_open=bool(c.get("advanced_open", False)))

        self.link_box.setChecked(bool(s.get("link_cameras", True)))
        self.ghost_box.setChecked(bool(s.get("show_original", False)))
        idx = self.up_combo.findData(s.get("up_axis", "y"))
        self.up_combo.setCurrentIndex(max(idx, 0))
        ev = s.get("eval_settings")
        if isinstance(ev, dict):
            defaults = EvalSettings()
            kwargs = {}
            for f in dataclasses.fields(EvalSettings):
                if f.name in ev:
                    try:
                        kwargs[f.name] = type(getattr(defaults, f.name))(ev[f.name])
                    except (TypeError, ValueError):
                        pass
            self._eval_settings = EvalSettings(**kwargs)
        if isinstance(s.get("last_dir"), str) and Path(s["last_dir"]).is_dir():
            self._last_dir = s["last_dir"]

        vs = s.get("vertical_sizes")
        if isinstance(vs, list) and len(vs) == 2 and all(isinstance(v, int) and v > 0 for v in vs):
            self._vsizes = vs
        geo = _unb64(s["geometry"]) if s.get("geometry") else None
        if geo is not None and self.restoreGeometry(geo):
            self._has_saved_geometry = True
        st = _unb64(s["window_state"]) if s.get("window_state") else None
        if st is not None:
            self.restoreState(st, SETTINGS_VERSION)
        widths = s.get("column_widths")
        if isinstance(widths, list) and all(isinstance(w, int) for w in widths):
            self._pending_widths = widths
        tab = s.get("tab")
        if isinstance(tab, int) and 0 <= tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)

    @property
    def has_saved_geometry(self) -> bool:
        return self._has_saved_geometry

    def showEvent(self, ev: QtGui.QShowEvent) -> None:
        super().showEvent(ev)
        if not self._shown_once:
            self._shown_once = True
            QtCore.QTimer.singleShot(0, self._initial_layout)

    def _initial_layout(self) -> None:
        """First show: restore / equalize column widths and align the viewers."""
        widths, self._pending_widths = self._pending_widths, None
        if widths and len(widths) == self.col_splitter.count():
            self.col_splitter.setSizes([max(w, COLUMN_MIN_WIDTH) for w in widths])
        else:
            self._equalize_widths()
        self._apply_vsizes(self._vsizes)

    def _equalize_widths(self) -> None:
        n = self.col_splitter.count()
        if n == 0:
            return
        total = max(sum(self.col_splitter.sizes()), self.col_splitter.width(),
                    n * COLUMN_MIN_WIDTH)
        self.col_splitter.setSizes([total // n] * n)

    def _apply_vsizes(self, sizes: list[int] | None = None) -> None:
        """Same settings / viewer split in every column, so the viewers line up."""
        if not sizes:
            h = sum(self.original.splitter.sizes()) or self.original.splitter.height()
            top = int(min(max(0.36 * h, 180), 420)) if h > 0 else 300
            sizes = [top, max(h - top, 160)]
        self._vsplit_syncing = True
        try:
            for sp in [self.original.splitter] + [c.splitter for c in self._columns]:
                sp.setSizes(list(sizes))
        finally:
            self._vsplit_syncing = False

    # ── drag and drop / close ────────────────────────────────────────────────
    def dragEnterEvent(self, ev: QtGui.QDragEnterEvent) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev: QtGui.QDropEvent) -> None:
        for url in ev.mimeData().urls():
            if url.toLocalFile():
                self.load_mesh(url.toLocalFile())
                return

    def closeEvent(self, ev: QtGui.QCloseEvent) -> None:
        self._closing = True
        self.save_settings()
        self.queue.stop_all()
        metrics = self._metrics_worker
        if metrics is not None:
            metrics.cancel()
        if self.queue.is_running() or metrics is not None:
            self.statusBar().showMessage("Stopping …")
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                if not self.queue.wait(30000):
                    print("ApproxBench: a method did not stop within 30 s", flush=True)
                if metrics is not None and not metrics.wait(30000):
                    print("ApproxBench: measuring did not stop within 30 s", flush=True)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        for c in self._columns:
            c.detach_worker()
        super().closeEvent(ev)
