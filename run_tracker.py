"""
run_tracker.py — Auswertungs-Panel mit Live-Loss-Kurven und Run-Verwaltung.

Features:
  - Live-Plot der Loss-Kurve via pyqtgraph
  - Dropdown zur Auswahl vergangener und aktueller Runs
  - Run-Metadaten (Methode, #Ellipsoide, Schritte, …)
  - Runs können als JSON gespeichert werden
  - Gespeicherte Runs überleben die Session
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

import theme


# ── Persistence directory ─────────────────────────────────────────────────────

_DEFAULT_RUNS_DIR = Path(__file__).parent / "saved_runs"


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class RunRecord:
    """All data kept for a single optimisation run."""
    run_id: str
    name: str = ""
    mesh_name: str = ""
    method: str = "adam"
    num_ellipsoids: int = 10
    grid_n: int = 128
    started: str = ""
    finished: bool = False
    saved: bool = False

    steps: list[int] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    # Indices into ``steps`` where an independent optimisation starts (e.g. the
    # next pose of a corrective run); the curve is not connected across them.
    segment_starts: list[int] = field(default_factory=list)
    # Optional held-out curve (validation poses of the direct joint-function
    # fit), drawn dashed, and a horizontal reference level (e.g. "no morph").
    val_steps: list[int] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    reference_loss: float | None = None
    reference_label: str = ""

    # ── serialisation ─────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        safe_name = self.run_id.replace(":", "-").replace(" ", "_")
        fp = directory / f"{safe_name}.json"
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        self.saved = True
        return fp

    @classmethod
    def load(cls, fp: Path) -> "RunRecord":
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        rec = cls.from_dict(d)
        rec.saved = True
        return rec

    # ── helpers ───────────────────────────────────────────────────────

    @property
    def display_name(self) -> str:
        label = self.name if self.name else self.run_id
        status = "" if self.finished else " [running]"
        return f"{label}{status}"

    @property
    def final_loss(self) -> float | None:
        return self.losses[-1] if self.losses else None

    @property
    def best_loss(self) -> float | None:
        return min(self.losses) if self.losses else None

    @property
    def best_val_loss(self) -> float | None:
        return min(self.val_losses) if self.val_losses else None


# ── Colour cycle for plot lines ───────────────────────────────────────────────

def _plot_colors() -> list:
    """Plot-line colour cycle — brand secondary/primary first (read live)."""
    return [
        theme.YELLOW,        # brand colours first (see theme.py)
        theme.BLUE,
        (242, 100, 80),
        (80, 220, 140),
        (200, 120, 255),
        (255, 180, 60),
        (100, 200, 255),
        (220, 220, 100),
    ]


# ── Widget ────────────────────────────────────────────────────────────────────

class RunTrackerPanel(QtWidgets.QWidget):
    """Evaluation panel: loss convergence plot + run management."""

    def __init__(self, runs_dir: Path | str | None = None, parent=None):
        super().__init__(parent)
        self._runs_dir = Path(runs_dir) if runs_dir else _DEFAULT_RUNS_DIR

        self._runs: list[RunRecord] = []
        self._current_run: RunRecord | None = None
        self._plot_items: dict[str, pg.PlotDataItem] = {}
        self._val_items: dict[str, pg.PlotDataItem] = {}
        self._ref_items: dict[str, pg.InfiniteLine] = {}
        self._run_colors: dict[str, tuple] = {}

        self._build_ui()
        self._load_saved_runs()

    # ══════════════════════════════════════════════════════════════════
    # PUBLIC API  (called from MainWindow)
    # ══════════════════════════════════════════════════════════════════

    def begin_run(
        self,
        mesh_name: str = "",
        method: str = "adam",
        num_ellipsoids: int = 10,
        grid_n: int = 128,
        label: str = "",
    ) -> RunRecord:
        """Start tracking a new run (*label*, e.g. the plotted quantity, follows the run id)."""
        run_id = time.strftime("%Y-%m-%d_%H-%M-%S")
        rec = RunRecord(
            run_id=run_id,
            name=f"{run_id} · {label}" if label else "",
            mesh_name=mesh_name,
            method=method,
            num_ellipsoids=num_ellipsoids,
            grid_n=grid_n,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._runs.append(rec)
        self._current_run = rec
        self._add_run_to_combo(rec)
        self._run_combo.setCurrentIndex(self._run_combo.count() - 1)
        self._ensure_plot_curve(rec)
        self._update_info()
        self._refresh_plot_visibility()
        return rec

    def record_step(self, step: int, loss: float) -> None:
        """Append a (step, loss) data point to the current run.

        Only a running run accepts points, and steps must advance: a frame
        re-emitted at an earlier step (e.g. the restored best checkpoint) would
        otherwise draw the curve backwards.
        """
        rec = self._current_run
        if rec is None or rec.finished:
            return
        if rec.steps and int(step) <= rec.steps[-1]:
            return
        rec.steps.append(int(step))
        rec.losses.append(float(loss))
        self._update_plot_curve(rec)

    def record_validation(self, step: int, loss: float) -> None:
        """Append a held-out (step, loss) point to the current run's dashed curve."""
        rec = self._current_run
        if rec is None or rec.finished or not np.isfinite(loss):
            return
        if rec.val_steps and int(step) <= rec.val_steps[-1]:
            return
        rec.val_steps.append(int(step))
        rec.val_losses.append(float(loss))
        self._update_val_curve(rec)
        self._update_info()

    def set_reference(self, loss: float, label: str = "") -> None:
        """Draw a horizontal reference level for the current run (e.g. the error without morph)."""
        rec = self._current_run
        if rec is None or rec.finished or not np.isfinite(loss):
            return
        rec.reference_loss, rec.reference_label = float(loss), str(label)
        self._update_reference(rec)
        self._update_info()

    def begin_segment(self) -> None:
        """Start an independent part of the current run (no connecting line)."""
        rec = self._current_run
        if rec is None or rec.finished or not rec.steps:
            return
        if not rec.segment_starts or rec.segment_starts[-1] != len(rec.steps):
            rec.segment_starts.append(len(rec.steps))

    def finish_run(self, rec: RunRecord | None = None) -> None:
        """Mark ``rec`` (default: the current run) as finished."""
        rec = rec if rec is not None else self._current_run
        if rec is not None:
            rec.finished = True
            idx = self._find_combo_index(rec.run_id)
            if idx >= 0:
                self._run_combo.setItemText(idx, rec.display_name)
            self._update_info()
            self._refresh_plot_visibility()

    # ══════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        title = QtWidgets.QLabel("Analysis")
        title.setStyleSheet(
            "font-weight: bold; font-size: 14px; color: palette(window-text);")
        layout.addWidget(title)

        # ── Run selector ──────────────────────────────────────────────
        row_sel = QtWidgets.QHBoxLayout()
        row_sel.addWidget(QtWidgets.QLabel("Run:"))
        self._run_combo = QtWidgets.QComboBox()
        self._run_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed,
        )
        self._run_combo.currentIndexChanged.connect(self._on_run_changed)
        row_sel.addWidget(self._run_combo)
        layout.addLayout(row_sel)

        # ── Plot ──────────────────────────────────────────────────────
        self._plot = pg.PlotWidget(title="Loss")
        self._plot.setLabel("bottom", "Step")
        self._plot.setLabel("left", "Loss")
        self._plot.showGrid(x=True, y=True, alpha=0.3)
        self._plot.addLegend(offset=(10, 10))
        # The curve is the primary content of this tab; let it consume all
        # vertical space that is not needed by the compact controls below.
        layout.addWidget(self._plot, stretch=1)

        # ── Show-all checkbox ─────────────────────────────────────────
        self._chk_show_all = QtWidgets.QCheckBox("Show all runs")
        self._chk_show_all.setChecked(True)
        self._chk_show_all.toggled.connect(self._refresh_plot_visibility)
        layout.addWidget(self._chk_show_all)

        # ── Info area ─────────────────────────────────────────────────
        self._info_text = QtWidgets.QTextEdit()
        self._info_text.setReadOnly(True)
        self._info_text.setMaximumHeight(118)
        self._info_text.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum,
        )
        layout.addWidget(self._info_text)

        # Background / foreground colours follow light/dark mode.
        self.apply_theme()

        # ── Action buttons ────────────────────────────────────────────
        row_actions = QtWidgets.QHBoxLayout()

        self._btn_save = QtWidgets.QPushButton("💾 Save")
        self._btn_save.setToolTip("Save run permanently as JSON")
        self._btn_save.clicked.connect(self._on_save)
        row_actions.addWidget(self._btn_save)

        self._btn_delete = QtWidgets.QPushButton("🗑 Delete")
        self._btn_delete.setToolTip("Delete run")
        self._btn_delete.clicked.connect(self._on_delete)
        row_actions.addWidget(self._btn_delete)

        self._btn_export = QtWidgets.QPushButton("📋 Copy CSV")
        self._btn_export.setToolTip("Copy loss data to clipboard")
        self._btn_export.clicked.connect(self._on_copy_csv)
        row_actions.addWidget(self._btn_export)

        row_actions.addStretch()
        layout.addLayout(row_actions)

    def apply_theme(self):
        """Re-colour the loss plot + info box for the current light/dark mode."""
        fg = theme.pg_fg()
        self._plot.setBackground(theme.bg((2, 11, 13)))
        for ax_name in ("left", "bottom"):
            axis = self._plot.getAxis(ax_name)
            axis.setPen(fg)
            axis.setTextPen(fg)
        self._plot.setTitle("Loss", color=fg)
        legend = self._plot.plotItem.legend
        if legend is not None:
            for _sample, label in legend.items:
                try:
                    label.setText(label.text, color=fg)
                except Exception:
                    pass
        if theme.is_dark_mode():
            self._info_text.setStyleSheet(
                "background-color: #0a1520; color: #ccc; "
                "font-family: monospace; font-size: 12px;")
        else:
            self._info_text.setStyleSheet(
                "background-color: #f3f5f8; color: #222; "
                "font-family: monospace; font-size: 12px;")

    # ══════════════════════════════════════════════════════════════════
    # RUN COMBO / SELECTION
    # ══════════════════════════════════════════════════════════════════

    def _add_run_to_combo(self, rec: RunRecord):
        self._run_combo.addItem(rec.display_name, rec.run_id)

    def _find_combo_index(self, run_id: str) -> int:
        for i in range(self._run_combo.count()):
            if self._run_combo.itemData(i) == run_id:
                return i
        return -1

    def _selected_run(self) -> RunRecord | None:
        idx = self._run_combo.currentIndex()
        if idx < 0:
            return None
        run_id = self._run_combo.itemData(idx)
        for r in self._runs:
            if r.run_id == run_id:
                return r
        return None

    def _on_run_changed(self, _idx: int):
        self._update_info()
        self._refresh_plot_visibility()

    # ══════════════════════════════════════════════════════════════════
    # PLOT MANAGEMENT
    # ══════════════════════════════════════════════════════════════════

    def _get_run_color(self, rec: RunRecord) -> tuple:
        if rec.run_id not in self._run_colors:
            palette = _plot_colors()
            self._run_colors[rec.run_id] = palette[len(self._run_colors) % len(palette)]
        return self._run_colors[rec.run_id]

    def _ensure_plot_curve(self, rec: RunRecord) -> pg.PlotDataItem:
        if rec.run_id in self._plot_items:
            return self._plot_items[rec.run_id]
        color = self._get_run_color(rec)
        pen = pg.mkPen(color=color, width=2)
        label = rec.name if rec.name else rec.run_id
        curve = self._plot.plot([], [], pen=pen, name=label)
        self._plot_items[rec.run_id] = curve
        return curve

    @staticmethod
    def _set_curve_data(curve: pg.PlotDataItem, rec: RunRecord) -> None:
        connect = "auto"
        if rec.segment_starts:
            connect = np.ones(len(rec.steps), dtype=bool)
            for start in rec.segment_starts:
                if 0 < start <= len(rec.steps):
                    connect[start - 1] = False
        curve.setData(rec.steps, rec.losses, connect=connect)

    def _update_plot_curve(self, rec: RunRecord):
        curve = self._ensure_plot_curve(rec)
        if rec.steps and rec.losses:
            self._set_curve_data(curve, rec)
        self._refresh_plot_visibility()

    def _update_val_curve(self, rec: RunRecord):
        """Dashed held-out curve with point markers (validations are sparse)."""
        curve = self._val_items.get(rec.run_id)
        if curve is None:
            label = rec.name if rec.name else rec.run_id
            color = self._get_run_color(rec)
            curve = self._plot.plot([], [], name=f"{label} (validation)",
                                    pen=pg.mkPen(color=color, width=2, style=QtCore.Qt.DashLine),
                                    symbol="o", symbolSize=5, symbolPen=None,
                                    symbolBrush=pg.mkBrush(color))
            self._val_items[rec.run_id] = curve
        curve.setData(rec.val_steps, rec.val_losses)
        self._refresh_plot_visibility()

    def _update_reference(self, rec: RunRecord):
        line = self._ref_items.get(rec.run_id)
        if rec.reference_loss is None:
            return
        if line is None:
            line = pg.InfiniteLine(angle=0, movable=False, label=rec.reference_label or None,
                                   labelOpts={"position": 0.04, "color": self._get_run_color(rec),
                                              "anchors": [(0, 1), (0, 1)]})
            self._plot.addItem(line)
            self._ref_items[rec.run_id] = line
        line.setValue(rec.reference_loss)
        self._refresh_plot_visibility()

    def _refresh_plot_visibility(self):
        show_all = self._chk_show_all.isChecked()
        selected = self._selected_run()
        selected_id = selected.run_id if selected is not None else None
        active_id = None
        if self._current_run is not None and not self._current_run.finished:
            active_id = self._current_run.run_id

        for run_id, curve in self._plot_items.items():
            # The live curve remains visible even while an older run is selected.
            visible = show_all or run_id in (selected_id, active_id)
            curve.setVisible(visible)

            color = self._run_colors.get(run_id, theme.YELLOW)
            if run_id == active_id:
                # Current optimisation: saturated, thicker and drawn on top.
                opacity, width, z_value = 1.0, 3.0, 20.0
            elif active_id is not None and run_id == selected_id:
                # An explicitly inspected historic run remains readable without
                # competing visually with the live result.
                opacity, width, z_value = 0.60, 2.0, 10.0
            elif active_id is None and run_id == selected_id:
                opacity, width, z_value = 1.0, 2.5, 20.0
            else:
                opacity, width, z_value = 0.26, 1.25, 0.0
            curve.setOpacity(opacity)
            curve.setPen(pg.mkPen(color=color, width=width))
            curve.setZValue(z_value)
            extras = ((self._val_items.get(run_id), QtCore.Qt.DashLine, width),
                      (self._ref_items.get(run_id), QtCore.Qt.DotLine, max(1.0, width - 1.0)))
            for item, style, item_width in extras:
                if item is None:
                    continue
                item.setVisible(visible)
                item.setOpacity(opacity)
                item.setPen(pg.mkPen(color=color, width=item_width, style=style))
                item.setZValue(z_value)

    # ══════════════════════════════════════════════════════════════════
    # INFO PANEL
    # ══════════════════════════════════════════════════════════════════

    def _update_info(self):
        rec = self._selected_run()
        if rec is None:
            self._info_text.setPlainText("No run selected.")
            return

        status = "Completed" if rec.finished else "Running …"
        lines = [
            f"Status:         {status}",
            f"Mesh:           {rec.mesh_name or '—'}",
            f"Method:         {rec.method}",
            f"Ellipsoids:     {rec.num_ellipsoids}",
            f"Grid N:         {rec.grid_n or '—'}",
            f"Started:        {rec.started}",
            f"Steps:          {len(rec.steps)}",
        ]
        if rec.final_loss is not None:
            lines.append(f"Last loss:      {rec.final_loss:.6f}")
        if rec.best_loss is not None:
            lines.append(f"Best loss:      {rec.best_loss:.6f}")
        if rec.val_losses:
            lines.append(f"Last val:       {rec.val_losses[-1]:.6f}")
            lines.append(f"Best val:       {rec.best_val_loss:.6f}")
        if rec.reference_loss is not None:
            label = rec.reference_label or "Reference"
            lines.append(f"{label + ':':<16}{rec.reference_loss:.6f}")
        if rec.saved:
            lines.append("Saved:          ✓")

        self._info_text.setPlainText("\n".join(lines))

    # ══════════════════════════════════════════════════════════════════
    # ACTIONS: save, delete, export
    # ══════════════════════════════════════════════════════════════════

    def _on_save(self):
        rec = self._selected_run()
        if rec is None:
            return
        try:
            fp = rec.save(self._runs_dir)
            self._update_info()
            QtWidgets.QMessageBox.information(
                self, "Saved", f"Run saved:\n{fp}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "Error", f"Save failed:\n{e}")

    def _on_delete(self):
        rec = self._selected_run()
        if rec is None:
            return
        reply = QtWidgets.QMessageBox.question(
            self, "Delete",
            f"Really delete run '{rec.display_name}'?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return

        if rec.saved:
            safe_name = rec.run_id.replace(":", "-").replace(" ", "_")
            fp = self._runs_dir / f"{safe_name}.json"
            if fp.exists():
                fp.unlink()

        for items in (self._plot_items, self._val_items, self._ref_items):
            if rec.run_id in items:
                self._plot.removeItem(items.pop(rec.run_id))
        self._run_colors.pop(rec.run_id, None)

        self._runs = [r for r in self._runs if r.run_id != rec.run_id]
        idx = self._find_combo_index(rec.run_id)
        if idx >= 0:
            self._run_combo.removeItem(idx)

        if rec is self._current_run:
            self._current_run = None
        self._update_info()
        self._refresh_plot_visibility()

    def _on_copy_csv(self):
        rec = self._selected_run()
        if rec is None or not rec.steps:
            return
        QtWidgets.QApplication.clipboard().setText(self.csv_text(rec))

    @staticmethod
    def csv_text(rec: RunRecord) -> str:
        """``step,loss`` rows; runs with validation get a third column (empty where not validated)."""
        if not rec.val_steps:
            return "\n".join(["step,loss"] + [f"{s},{l:.8f}" for s, l in zip(rec.steps, rec.losses)])
        train = dict(zip(rec.steps, rec.losses))
        val = dict(zip(rec.val_steps, rec.val_losses))
        cell = lambda table, s: f"{table[s]:.8f}" if s in table else ""  # noqa: E731
        return "\n".join(["step,loss,validation"] + [f"{s},{cell(train, s)},{cell(val, s)}"
                                                     for s in sorted(set(train) | set(val))])

    # ══════════════════════════════════════════════════════════════════
    # PERSISTENCE — load saved runs on startup
    # ══════════════════════════════════════════════════════════════════

    def _load_saved_runs(self):
        if not self._runs_dir.is_dir():
            return
        for fp in sorted(self._runs_dir.glob("*.json")):
            try:
                rec = RunRecord.load(fp)
                self._runs.append(rec)
                self._add_run_to_combo(rec)
                curve = self._ensure_plot_curve(rec)
                if rec.steps and rec.losses:
                    self._set_curve_data(curve, rec)
                    curve.setVisible(False)
                if rec.val_steps:
                    self._update_val_curve(rec)
                self._update_reference(rec)
            except Exception as e:
                print(f"[RunTracker] Could not load {fp.name}: {e}")
        self._refresh_plot_visibility()
