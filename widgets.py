"""
widgets.py — Reusable Qt widgets for the SDF viewer application.

  - DropGLView:  GLViewWidget that accepts file drag-and-drop.
  - SdfSlicePanel: Right-side panel showing an XY SDF or fit-error slice.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl

import theme
import sdf_slice as slice_module
from sdf_blowup import apply_thickness_relative_blowup
from sdf_colormap import (
    make_sdf_lut,
    colorize_sdf_slice,
    SLICE_EXTERIOR_BAND_VOXELS,
)


# ── wheel-scroll guard ───────────────────────────────────────────────────────

class WheelGuard(QtCore.QObject):
    """Application-wide event filter that stops the mouse wheel from editing
    value widgets (spin boxes, combo boxes, sliders).

    Scrolling a settings panel would otherwise accidentally change whatever
    field the cursor happens to be over.  Instead the wheel event is forwarded
    to the enclosing scroll area so the panel keeps scrolling, while the
    widget's value is left untouched.  Open combo-box pop-ups are unaffected
    (their list view is a separate widget), and so are the scroll bars
    themselves (``QScrollBar`` is not in the target list).
    """

    # QSlider, not QAbstractSlider, so we never swallow QScrollBar wheel events.
    _TARGETS = (QtWidgets.QAbstractSpinBox,
                QtWidgets.QComboBox,
                QtWidgets.QSlider)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.Wheel and isinstance(obj, self._TARGETS):
            area = self._scroll_area(obj)
            if area is not None:
                # Re-dispatch the scroll to the panel so it still scrolls.
                QtWidgets.QApplication.sendEvent(area.viewport(), ev)
            return True  # swallow it for the value widget itself
        return False

    @staticmethod
    def _scroll_area(widget):
        p = widget.parentWidget()
        while p is not None:
            if isinstance(p, QtWidgets.QAbstractScrollArea):
                return p
            p = p.parentWidget()
        return None


# ── 3-D viewport with drag-and-drop ──────────────────────────────────────────

class DropGLView(gl.GLViewWidget):
    """GLViewWidget that emits *fileDropped(str)* when a file is dropped on it.

    Also supports floating *corner overlays*: child widgets pinned to a corner
    of the viewport that stay anchored while the view is resized.  Used for the
    in-viewport display/render menus.
    """

    fileDropped = QtCore.Signal(str)

    # Continuous-motion steps per ~60 fps tick.  WASD and the arrow keys share
    # the same actions: zoom (W/S, ↑/↓) and pan (A/D, ←/→).
    _PAN_PIXELS = 12.0       # screen pixels — pan() scales px → world
    _ZOOM_FACTOR = 0.97      # distance multiplier per tick

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setAcceptDrops(True)
        # (widget, corner, margin) — corner ∈ {'tl','tr','bl','br'}
        self._overlays: list = []

        # ── keyboard navigation (WASD = move, arrows = orbit) ──
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self._nav_keys: set = set()
        self._nav_timer = QtCore.QTimer(self)
        self._nav_timer.setInterval(16)        # ~60 fps
        self._nav_timer.timeout.connect(self._nav_step)

    # ── keyboard navigation ─────────────────────────────────────────────────

    @property
    def _nav_set(self):
        Q = QtCore.Qt
        return {Q.Key_W, Q.Key_A, Q.Key_S, Q.Key_D,
                Q.Key_Up, Q.Key_Down, Q.Key_Left, Q.Key_Right}

    def keyPressEvent(self, ev):
        if ev.key() in self._nav_set:
            if not ev.isAutoRepeat():
                self._nav_keys.add(ev.key())
                if not self._nav_timer.isActive():
                    self._nav_timer.start()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() in self._nav_set:
            if not ev.isAutoRepeat():
                self._nav_keys.discard(ev.key())
                if not self._nav_keys:
                    self._nav_timer.stop()
            ev.accept()
            return
        super().keyReleaseEvent(ev)

    def focusOutEvent(self, ev):
        # Drop held keys when focus leaves so motion doesn't get stuck.
        self._nav_keys.clear()
        self._nav_timer.stop()
        super().focusOutEvent(ev)

    def mouseMoveEvent(self, ev):
        # pyqtgraph pans the middle mouse button in ``view-upright`` space by
        # default.  That keeps vertical dragging tied to the world's up axis.
        # Use the camera's right/up basis instead so both drag axes stay in the
        # plane parallel to the viewport at every orbit angle.
        if ev.buttons() == QtCore.Qt.MiddleButton:
            lpos = ev.position() if hasattr(ev, "position") else ev.localPos()
            if not hasattr(self, "mousePos"):
                self.mousePos = lpos
            diff = lpos - self.mousePos
            self.mousePos = lpos
            self.pan(diff.x(), diff.y(), 0.0, relative="view")
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def _nav_step(self):
        keys = self._nav_keys
        if not keys:
            self._nav_timer.stop()
            return
        Q = QtCore.Qt

        # Arrow keys mirror WASD: ↑/↓ = W/S, ←/→ = A/D.
        zoom_in = Q.Key_W in keys or Q.Key_Up in keys
        zoom_out = Q.Key_S in keys or Q.Key_Down in keys
        pan_right = Q.Key_D in keys or Q.Key_Right in keys
        pan_left = Q.Key_A in keys or Q.Key_Left in keys

        # W / S (or ↑/↓) → dolly (zoom in/out by scaling the camera distance).
        dist = float(self.opts.get('distance', 10.0))
        new_dist = dist
        if zoom_in:
            new_dist *= self._ZOOM_FACTOR
        if zoom_out:
            new_dist /= self._ZOOM_FACTOR
        if new_dist != dist:
            self.setCameraPosition(distance=max(new_dist, 1e-3))

        # A / D (or ←/→) → pan the target horizontally (pan() interprets dx in
        # pixels and scales to world units by the current distance internally).
        # A/← pan the view left, D/→ pan right.
        px = (self._PAN_PIXELS if pan_left else 0.0) \
            - (self._PAN_PIXELS if pan_right else 0.0)
        if px:
            self.pan(px, 0.0, 0.0, relative='view-upright')

    # ── corner overlays ─────────────────────────────────────────────────────

    def add_corner_widget(self, widget, corner: str = "tl", margin=8) -> None:
        """Pin *widget* to a corner of the viewport as a floating overlay.

        ``margin`` is one distance for both edges or an ``(x, y)`` pair.
        """
        widget.setParent(self)
        widget.raise_()
        widget.show()
        self._overlays.append((widget, corner, margin))
        self._reposition_overlays()

    def _reposition_overlays(self) -> None:
        w, h = self.width(), self.height()
        for widget, corner, margin in self._overlays:
            mx, my = margin if isinstance(margin, tuple) else (margin, margin)
            sz = widget.sizeHint()
            ww, wh = sz.width(), sz.height()
            if corner == "fill":
                # Cover the whole viewport (e.g. the raymarch image overlay).
                widget.resize(w, h)
                widget.move(0, 0)
                continue
            if corner == "bottom":
                # Stretch across the bottom edge (e.g. the slice position slider).
                ww = max(ww, w - 2 * mx)
                widget.resize(ww, wh)
                widget.move(mx, max(my, h - wh - my))
                continue
            x = mx if corner in ("tl", "bl") else max(mx, w - ww - mx)
            y = my if corner in ("tl", "tr") else max(my, h - wh - my)
            widget.resize(sz)
            widget.move(x, y)

    # Qt overrides ─────────────────────────────────────────────────────────

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._reposition_overlays()

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev):
        urls = ev.mimeData().urls()
        if not urls:
            return
        path = urls[0].toLocalFile()
        if path:
            self.fileDropped.emit(path)


# ── slice panel ──────────────────────────────────────────────────────────────

class SdfSlicePanel(QtWidgets.QWidget):
    """
    Panel that displays an XY SDF or color-coded fit-error slice.

    Signals:
        computeRequested(int)  – emitted when the user clicks Compute.
                                 Carries the requested grid resolution *n*.
    """

    computeRequested = QtCore.Signal(int)

    def __init__(self, parent=None, default_n: int = 512):
        super().__init__(parent)
        self._lut = make_sdf_lut()
        self._sdf_grid: Optional[np.ndarray] = None
        self._blowup_thickness: Optional[np.ndarray] = None
        self._blowup_thickness_max: float = 0.0
        self._sdf_blowup_fraction: float = 0.0
        self._raw_sdf_depth: float = 1.0e-4
        self._sdf_origin = np.zeros(3, dtype=np.float32)
        self._dx: float = 1.0                 # voxel size (for the exterior band)
        self._sparse_points: Optional[np.ndarray] = None
        self._sparse_values: Optional[np.ndarray] = None
        self._sparse_scatter: Optional[pg.ScatterPlotItem] = None
        self._max_sparse_points_per_slice = 20_000
        self._error_source_provider: Optional[
            Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray] | None]
        ] = None
        # Default grid resolution.  The host lowers this on CPU-only systems;
        # MainWindow then restores the user's saved choice before loading a mesh.
        self._default_n = int(default_n)
        self._build_ui()

    # ── public API ────────────────────────────────────────────────────────

    def set_sdf(
        self,
        grid: np.ndarray,
        dx: float | None = None,
        origin: np.ndarray | None = None,
        blowup_thickness: np.ndarray | None = None,
    ) -> None:
        """
        Provide a new SDF volume (nz, ny, nx) and refresh the view.
        The Z slider is automatically adjusted.  ``dx`` (voxel size) sets the
        exterior fade band so the colouring matches the 3-D slice.
        """
        self._sdf_grid = np.asarray(grid, dtype=np.float32)
        self._raw_sdf_depth = max(
            -float(np.min(self._sdf_grid)), 1.0e-4)
        if blowup_thickness is None:
            self._blowup_thickness = None
            self._blowup_thickness_max = 0.0
        else:
            local_thickness = np.asarray(
                blowup_thickness, dtype=np.float32)
            if local_thickness.shape != self._sdf_grid.shape:
                raise ValueError(
                    "blowup_thickness must have the same shape as grid")
            # Keep the SdfResult-owned array by reference; copying a 512³
            # carrier just for the 2-D panel would waste hundreds of MiB.
            self._blowup_thickness = local_thickness
            self._blowup_thickness_max = (
                float(np.max(local_thickness))
                if local_thickness.size else 0.0)
        if dx is not None:
            self._dx = max(float(dx), 1e-9)
        if origin is not None:
            self._sdf_origin = np.asarray(origin, dtype=np.float32).reshape(3)
        self.set_sparse_samples(None, update=False)
        n = grid.shape[0]

        self.slider_z.blockSignals(True)
        self.slider_z.setRange(0, n - 1)
        self.slider_z.setValue(n // 2)
        self.slider_z.setSingleStep(1)
        self.slider_z.setPageStep(max(1, n // 32))
        self.slider_z.blockSignals(False)
        self._slice_play_button.setEnabled(n > 1)
        if n <= 1:
            self._stop_slice_animation()

        self._update_slice()

    def set_sdf_blowup(self, thickness_fraction: float) -> None:
        """Set the signed local-thickness fraction and redraw the slice."""
        requested = float(thickness_fraction)
        if requested == self._sdf_blowup_fraction:
            return
        self._sdf_blowup_fraction = requested
        self._update_slice()

    def set_blowup_thickness(
        self,
        blowup_thickness: np.ndarray | None,
        *,
        update: bool = True,
    ) -> None:
        """Attach a lazily-built carrier without replacing the raw SDF grid."""
        if blowup_thickness is self._blowup_thickness:
            return
        if blowup_thickness is None:
            self._blowup_thickness = None
            self._blowup_thickness_max = 0.0
        else:
            local_thickness = np.asarray(
                blowup_thickness, dtype=np.float32)
            if (self._sdf_grid is None
                    or local_thickness.shape != self._sdf_grid.shape):
                raise ValueError(
                    "blowup_thickness must have the same shape as grid")
            self._blowup_thickness = local_thickness
            self._blowup_thickness_max = (
                float(np.max(local_thickness))
                if local_thickness.size else 0.0)
        if update:
            self._update_slice()

    def set_sparse_samples(self, samples, update: bool = True) -> None:
        """Overlay sparse SDF training samples on the current XY slice."""
        if samples is None:
            self._sparse_points = None
            self._sparse_values = None
            if self._sparse_scatter is not None:
                self._sparse_scatter.setData(x=[], y=[])
            if update:
                self._update_slice()
            return

        pts = np.asarray(getattr(samples, "points", samples), dtype=np.float32)
        self._sparse_points = np.ascontiguousarray(pts.reshape(-1, 3))
        vals = getattr(samples, "values", None)
        self._sparse_values = (
            None if vals is None
            else np.ascontiguousarray(np.asarray(vals, dtype=np.float32).reshape(-1))
        )
        if update:
            self._update_slice()

    @property
    def requested_n(self) -> int:
        return int(self.spin_n.value())

    def set_error_source_provider(
        self,
        provider: Callable[
            [], tuple[np.ndarray, np.ndarray, np.ndarray] | None
        ] | None,
    ) -> None:
        """Supply the latest fitted ellipsoids without duplicating their state."""
        self._error_source_provider = provider
        self.refresh_error_slice()

    def refresh_error_slice(self) -> None:
        """Refresh only when the visible mode depends on fitted ellipsoids."""
        if self.slice_mode() == "error":
            self._update_slice()

    def slice_mode(self) -> str:
        return str(self._combo_slice_mode.currentData())

    # ── internal ──────────────────────────────────────────────────────────

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        title = QtWidgets.QLabel("Slice")
        # Inherit the theme's text colour (palette) so the heading stays legible
        # in dark mode — a bare stylesheet without a colour falls back to black.
        title.setStyleSheet(
            "font-weight: bold; font-size: 14px; color: palette(window-text);")
        layout.addWidget(title)

        # Grid resolution + recompute: a widget of its own so the main window
        # can show it with the mesh settings instead of beside the slice.
        self.grid_controls = QtWidgets.QWidget(self)
        grid_form = QtWidgets.QFormLayout(self.grid_controls)
        grid_form.setContentsMargins(0, 0, 0, 0)
        grid_form.setLabelAlignment(QtCore.Qt.AlignLeft)

        self.spin_n = QtWidgets.QSpinBox()
        self.spin_n.setRange(16, 2_000_000_000)   # no practical upper cap
        self.spin_n.setValue(self._default_n)
        self.spin_n.setSingleStep(16)

        self.btn_compute = QtWidgets.QPushButton("Compute (G)")
        self.btn_compute.clicked.connect(self._on_compute_clicked)

        grid_form.addRow("Grid n:", self.spin_n)
        grid_form.addRow("", self.btn_compute)
        layout.addWidget(self.grid_controls)

        # Controls
        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignLeft)

        self._combo_slice_mode = QtWidgets.QComboBox()
        self._combo_slice_mode.addItem("SDF", "sdf")
        self._combo_slice_mode.addItem(
            "Error (Color Coded)", "error")
        self._combo_slice_mode.setToolTip(
            "SDF shows the mesh distance field. Error shows the signed SDF\n"
            "residual of the ellipsoid fit across the full cross-section.")
        self._combo_slice_mode.currentIndexChanged.connect(
            self._on_slice_mode_changed)
        form.addRow("Mode:", self._combo_slice_mode)

        self._slice_mode_hint = QtWidgets.QLabel()
        self._slice_mode_hint.setWordWrap(True)
        self._slice_mode_hint.setVisible(False)
        form.addRow("", self._slice_mode_hint)
        layout.addLayout(form)

        # Image view
        self.img_xy = pg.ImageView()
        self.img_xy.ui.roiBtn.hide()
        self.img_xy.ui.menuBtn.hide()
        self.img_xy.ui.histogram.hide()          # we pre-colour; no histogram
        self.img_xy.getImageItem().setAutoDownsample(True)
        # Hidden is not enough: HistogramLUTItem remains connected to the
        # ImageItem and still recomputes histograms on every RGBA update.  With
        # large uint8 RGBA slices this can recurse deep inside pyqtgraph/numpy.
        # We show pre-coloured pixels, so detach that machinery completely.
        try:
            self.img_xy.getImageItem().sigImageChanged.disconnect(
                self.img_xy.ui.histogram.imageChanged)
        except (TypeError, RuntimeError):
            pass

        layout.addWidget(QtWidgets.QLabel("XY (Z fixed)"))
        layout.addWidget(self.img_xy, 1)
        self._sparse_scatter = pg.ScatterPlotItem(
            size=4,
            pxMode=True,
            pen=pg.mkPen(0, 0, 0, 180, width=1),
            brush=pg.mkBrush(255, 255, 255, 190),
        )
        self._sparse_scatter.setZValue(10)
        try:
            self.img_xy.getView().addItem(self._sparse_scatter)
        except Exception:
            self.img_xy.addItem(self._sparse_scatter)

        # Playback + Z slider
        slice_navigation = QtWidgets.QHBoxLayout()
        slice_navigation.setContentsMargins(0, 0, 0, 0)
        slice_navigation.setSpacing(6)

        self._slice_play_button = QtWidgets.QToolButton()
        self._slice_play_button.setObjectName("SlicePanelPlayButton")
        self._slice_play_button.setAutoRaise(True)
        self._slice_play_button.setIconSize(QtCore.QSize(18, 18))
        self._slice_play_button.setFixedSize(28, 28)
        self._slice_play_button.clicked.connect(self._toggle_slice_animation)
        self._slice_play_button.setEnabled(False)
        slice_navigation.addWidget(self._slice_play_button)

        self.slider_z = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_z.setRange(0, 127)
        self.slider_z.setValue(64)
        self.slider_z.valueChanged.connect(self._update_slice)
        slice_navigation.addWidget(self.slider_z, 1)
        layout.addLayout(slice_navigation)

        self._slice_animation_timer = QtCore.QTimer(self)
        self._slice_animation_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._slice_animation_timer.setInterval(33)  # smooth ~30 FPS playback
        self._slice_animation_timer.timeout.connect(
            self._advance_slice_animation)
        self._update_slice_play_button()

        self.apply_theme()

    def _on_slice_mode_changed(self, _index: int) -> None:
        self._update_slice()

    def _toggle_slice_animation(self) -> None:
        if self._slice_animation_timer.isActive():
            self._stop_slice_animation()
            return
        if self.slider_z.maximum() <= self.slider_z.minimum():
            return
        if self.slider_z.value() >= self.slider_z.maximum():
            self.slider_z.setValue(self.slider_z.minimum())
        self._slice_animation_timer.start()
        self._update_slice_play_button()

    def _stop_slice_animation(self) -> None:
        self._slice_animation_timer.stop()
        self._update_slice_play_button()

    def _advance_slice_animation(self) -> None:
        minimum = self.slider_z.minimum()
        maximum = self.slider_z.maximum()
        if maximum <= minimum:
            self._stop_slice_animation()
            return
        value = self.slider_z.value() + 1
        if value > maximum:
            value = minimum
        self.slider_z.setValue(value)

    def _update_slice_play_button(self) -> None:
        playing = self._slice_animation_timer.isActive()
        icon = (
            QtWidgets.QStyle.StandardPixmap.SP_MediaPause
            if playing
            else QtWidgets.QStyle.StandardPixmap.SP_MediaPlay
        )
        self._slice_play_button.setIcon(
            self._slice_play_button.style().standardIcon(icon))
        self._slice_play_button.setToolTip(
            "Pause slice animation" if playing else "Play slice animation")
        self._slice_play_button.setAccessibleName(
            "Pause slice animation" if playing else "Play slice animation")

    def hideEvent(self, event) -> None:
        self._stop_slice_animation()
        super().hideEvent(event)

    def apply_theme(self):
        """Recolour the current slice for the current theme.

        Rebuilds the colormap LUT (its dark/light extreme and brand colours
        follow the theme) and re-renders; the slice is pre-coloured into an RGBA
        image (see _update_slice), so no ImageView LUT/levels are involved.
        """
        self.img_xy.ui.graphicsView.setBackground(theme.bg((0, 0, 0)))
        self._lut = make_sdf_lut()
        self._update_slice()

    def _update_slice(self):
        if self._sdf_grid is None:
            self._set_slice_mode_hint("")
            return
        n = self._sdf_grid.shape[0]
        iz = max(0, min(n - 1, int(self.slider_z.value())))
        raw_slice = self._sdf_grid[iz, :, :]
        thickness_slice = (
            None if self._blowup_thickness is None
            else self._blowup_thickness[iz, :, :]
        )
        adjusted_slice = apply_thickness_relative_blowup(
            raw_slice,
            self._sdf_blowup_fraction,
            thickness_slice,
        )
        slice2d = np.ascontiguousarray(adjusted_slice.T)   # [a0, a1]

        if self.slice_mode() == "error":
            params = (
                None if self._error_source_provider is None
                else self._error_source_provider()
            )
            if params is None or len(params[0]) == 0:
                self._set_slice_mode_hint(
                    "Error becomes available when fitted ellipsoids exist.")
                rgba = np.empty(slice2d.shape + (4,), dtype=np.uint8)
                rgba[..., :3] = np.asarray((128, 128, 138), dtype=np.uint8)
                rgba[..., 3] = 255
            else:
                self._set_slice_mode_hint(
                    f"<span style='color:{theme.BLUE_HEX}'>■</span> "
                    "Under-coverage &nbsp; "
                    f"<span style='color:{theme.YELLOW_HEX}'>■</span> "
                    "Over-coverage &nbsp; "
                    "Gray: close match &nbsp; Stronger color: larger error")
                centers, radii, rotations = params
                width, height = slice2d.shape
                points = slice_module.slice_points(
                    self._sdf_origin, 2, iz, width, height,
                    self._dx, self._dx)
                ellipsoid_sdf = slice_module.ellipsoid_slice_sdf(
                    centers, radii, rotations, points).reshape(width, height)
                rgba = slice_module.slice_rgba_error(
                    ellipsoid_sdf, slice2d, theme.BLUE, theme.YELLOW,
                    dx=self._dx)
        else:
            self._set_slice_mode_hint("")
            # Colour exactly like the 3-D slice: a clearly filled interior plus
            # a transparent exterior distance band for spatial context.
            requested = (
                self._sdf_blowup_fraction * self._blowup_thickness_max)
            depth = max(
                self._raw_sdf_depth + max(-requested, 0.0),
                1.0e-4,
            )
            out_band = SLICE_EXTERIOR_BAND_VOXELS * float(self._dx)
            rgba = colorize_sdf_slice(slice2d, self._lut, depth, out_band)
        # Pre-coloured RGBA → must be shown RAW.  ImageView otherwise applies a
        # LUT and (worse) levels=[0,1] to the uint8 image, scaling every channel
        # value >=1 up to 255 == washed-out white.  Use an identity 0..255 level
        # so the colours come through exactly as computed.  (levels=None would
        # crash newer pyqtgraph once autoDownsample turns the uint8 image into
        # float on render: makeARGB demands levels for float input.)
        item = self.img_xy.getImageItem()
        item.setLookupTable(None)
        self.img_xy.setImage(rgba, autoLevels=False, autoHistogramRange=False,
                             levels=(0, 255))
        self._update_sparse_overlay(iz)

    def _set_slice_mode_hint(self, text: str) -> None:
        self._slice_mode_hint.setText(text)
        self._slice_mode_hint.setVisible(bool(text))

    def _update_sparse_overlay(self, iz: int) -> None:
        if self._sparse_scatter is None:
            return
        if self._sparse_points is None or self._sdf_grid is None:
            self._sparse_scatter.setData(x=[], y=[])
            return

        nz, ny, nx = self._sdf_grid.shape
        q = (self._sparse_points - self._sdf_origin[None, :]) / float(self._dx) - 0.5
        slab = np.abs(q[:, 2] - float(iz)) <= 0.75
        bounds = (
            (q[:, 0] >= -0.5) & (q[:, 0] <= nx - 0.5)
            & (q[:, 1] >= -0.5) & (q[:, 1] <= ny - 0.5)
        )
        idx = np.flatnonzero(slab & bounds)
        if idx.size == 0:
            self._sparse_scatter.setData(x=[], y=[])
            return

        if idx.size > self._max_sparse_points_per_slice:
            take = np.linspace(
                0, idx.size - 1, self._max_sparse_points_per_slice
            ).astype(np.int64)
            idx = idx[take]

        pts = q[idx]
        self._sparse_scatter.setData(
            x=pts[:, 0],
            y=pts[:, 1],
            symbol="o",
            size=4,
            pen=pg.mkPen(0, 0, 0, 180, width=1),
            brush=pg.mkBrush(255, 255, 255, 190),
        )

    def _on_compute_clicked(self):
        self.computeRequested.emit(self.requested_n)


# ── two-handle range slider ───────────────────────────────────────────────────

class RangeSlider(QtWidgets.QWidget):
    """A horizontal slider with **two** handles selecting a [low, high] span.

    Integer-valued like ``QSlider`` (default range 0…100, read as percent by the
    caller).  The two handles cannot cross; the highlighted track between them is
    the selected window.  Emits ``valueChanged(low, high)`` continuously while
    either handle is dragged.

    Public API mirrors ``QSlider`` where it makes sense: ``setRange`` /
    ``minimum`` / ``maximum`` plus ``setValues`` / ``values`` for the pair.
    """

    valueChanged = QtCore.Signal(int, int)   # (low, high)

    _HANDLE_R = 7          # handle radius (px)
    _GROOVE_H = 4          # groove thickness (px)

    def __init__(self, minimum: int = 0, maximum: int = 100, parent=None):
        super().__init__(parent)
        self._min = int(minimum)
        self._max = int(max(maximum, minimum + 1))
        self._low = self._min
        self._high = self._max
        self._drag: str | None = None     # 'low' | 'high' | None
        self.setMinimumHeight(2 * self._HANDLE_R + 8)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                           QtWidgets.QSizePolicy.Fixed)
        self.setFocusPolicy(QtCore.Qt.NoFocus)

    # ── public API ──
    def minimum(self) -> int:
        return self._min

    def maximum(self) -> int:
        return self._max

    def setRange(self, minimum: int, maximum: int) -> None:
        self._min = int(minimum)
        self._max = int(max(maximum, minimum + 1))
        self._low = max(self._min, min(self._low, self._max))
        self._high = max(self._low, min(self._high, self._max))
        self.update()

    def values(self) -> tuple[int, int]:
        return self._low, self._high

    def setValues(self, low: int, high: int, *, emit: bool = False) -> None:
        low = int(round(low)); high = int(round(high))
        low = max(self._min, min(low, self._max))
        high = max(self._min, min(high, self._max))
        if high < low:
            low, high = high, low
        changed = (low != self._low or high != self._high)
        self._low, self._high = low, high
        self.update()
        if emit and changed:
            self.valueChanged.emit(self._low, self._high)

    def low(self) -> int:
        return self._low

    def high(self) -> int:
        return self._high

    # ── geometry helpers ──
    def _track_rect(self) -> QtCore.QRect:
        m = self._HANDLE_R + 1
        return QtCore.QRect(m, self.height() // 2 - self._GROOVE_H // 2,
                            max(1, self.width() - 2 * m), self._GROOVE_H)

    def _value_to_x(self, value: int) -> float:
        tr = self._track_rect()
        span = max(1, self._max - self._min)
        return tr.left() + (value - self._min) / span * tr.width()

    def _x_to_value(self, x: float) -> int:
        tr = self._track_rect()
        span = max(1, self._max - self._min)
        frac = (x - tr.left()) / max(1, tr.width())
        return int(round(self._min + frac * span))

    def _handle_center(self, which: str) -> QtCore.QPointF:
        v = self._low if which == 'low' else self._high
        return QtCore.QPointF(self._value_to_x(v), self.height() / 2.0)

    # ── interaction ──
    def mousePressEvent(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        pos = ev.position() if hasattr(ev, "position") else QtCore.QPointF(ev.pos())
        d_low = abs(pos.x() - self._handle_center('low').x())
        d_high = abs(pos.x() - self._handle_center('high').x())
        # Pick the nearer handle; on a tie favour the one the click is toward.
        if d_low < d_high or (d_low == d_high and pos.x() < self._handle_center('low').x()):
            self._drag = 'low'
        else:
            self._drag = 'high'
        self._move_to(pos.x())
        ev.accept()

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        pos = ev.position() if hasattr(ev, "position") else QtCore.QPointF(ev.pos())
        self._move_to(pos.x())
        ev.accept()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        ev.accept()

    def _move_to(self, x: float) -> None:
        v = max(self._min, min(self._x_to_value(x), self._max))
        if self._drag == 'low':
            self._low = min(v, self._high)
        elif self._drag == 'high':
            self._high = max(v, self._low)
        else:
            return
        self.update()
        self.valueChanged.emit(self._low, self._high)

    # ── painting ──
    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pal = self.palette()
        tr = self._track_rect()

        # groove
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(pal.color(QtGui.QPalette.Mid))
        p.drawRoundedRect(tr, self._GROOVE_H / 2.0, self._GROOVE_H / 2.0)

        # selected span
        x_lo = self._value_to_x(self._low)
        x_hi = self._value_to_x(self._high)
        span = QtCore.QRectF(x_lo, tr.top(), max(0.0, x_hi - x_lo), tr.height())
        p.setBrush(pal.color(QtGui.QPalette.Highlight))
        p.drawRoundedRect(span, self._GROOVE_H / 2.0, self._GROOVE_H / 2.0)

        # handles
        p.setBrush(pal.color(QtGui.QPalette.Button).lighter(115)
                   if self.isEnabled() else pal.color(QtGui.QPalette.Button))
        p.setPen(QtGui.QPen(pal.color(QtGui.QPalette.Dark), 1))
        r = self._HANDLE_R
        for which in ('low', 'high'):
            c = self._handle_center(which)
            p.drawEllipse(c, r, r)
        p.end()
