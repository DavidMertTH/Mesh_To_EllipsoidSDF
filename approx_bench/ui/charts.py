"""Chart building blocks for the evaluation view.

Small, data-agnostic pieces: theme colours that follow the app's pyqtgraph
configuration, number formatting, the error colour maps, a colour-bar widget,
a flow layout for legends and the per-metric bar-chart card of the overview.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..metrics.definitions import MetricDef, is_better
from .viewer import is_dark

Qt = QtCore.Qt


# ── theme ────────────────────────────────────────────────────────────────────

def plot_colors() -> tuple[QtGui.QColor, QtGui.QColor]:
    """(background, foreground) for plots.

    Uses the pyqtgraph defaults the app configured; if they do not match the
    current light/dark palette (e.g. the app never set them), falls back to
    EllipSDF's scheme for that mode.
    """
    bg = pg.mkColor(pg.getConfigOption("background"))
    fg = pg.mkColor(pg.getConfigOption("foreground"))
    dark = is_dark()
    if (bg.lightness() < 128) != dark:
        bg = pg.mkColor("k" if dark else "w")
        fg = pg.mkColor("d" if dark else "k")
    return bg, fg


def mix(a: QtGui.QColor, b: QtGui.QColor, t: float) -> QtGui.QColor:
    """``a`` blended towards ``b`` by ``t`` (0 = a, 1 = b)."""
    return QtGui.QColor(round(a.red() + (b.red() - a.red()) * t),
                        round(a.green() + (b.green() - a.green()) * t),
                        round(a.blue() + (b.blue() - a.blue()) * t))


def text_color() -> QtGui.QColor:
    """Strongest plot text colour (value labels, titles)."""
    bg, fg = plot_colors()
    # pyqtgraph's dark-mode foreground "d" is a mid grey; lift it a little for text.
    return mix(fg, QtGui.QColor(235, 235, 235), 0.45) if bg.lightness() < 128 else fg


def muted_color() -> QtGui.QColor:
    bg, fg = plot_colors()
    return mix(fg, bg, 0.4)


def hairline_color() -> QtGui.QColor:
    bg, fg = plot_colors()
    return mix(fg, bg, 0.75)


def card_text_color() -> QtGui.QColor:
    """Text colour on the window surface (overview cards)."""
    return QtWidgets.QApplication.palette().color(QtGui.QPalette.WindowText)


def ui_muted_color() -> QtGui.QColor:
    """Secondary text colour for Qt labels (not plots)."""
    pal = QtWidgets.QApplication.palette()
    return mix(pal.color(QtGui.QPalette.WindowText), pal.color(QtGui.QPalette.Window), 0.42)


def css(color: QtGui.QColor) -> str:
    return color.name()


def style_plot(pw: pg.PlotWidget, axis_text: bool = True) -> None:
    """Apply the current light/dark plot colours to a plot widget."""
    bg, _fg = plot_colors()
    pw.setBackground(bg)
    item = pw.getPlotItem()
    for name in ("left", "bottom", "right", "top"):
        axis = item.getAxis(name)
        axis.setPen(pg.mkPen(muted_color()))
        axis.setTextPen(pg.mkPen(text_color() if axis_text else muted_color()))
        if axis.labelText:
            axis.setLabel(axis.labelText, color=css(text_color()), siPrefixEnableRanges=())
        _no_si_prefix(axis)
    if item.titleLabel is not None and item.titleLabel.text:
        item.setTitle(item.titleLabel.text, color=css(text_color()))
    legend = item.legend
    if legend is not None:
        legend.setLabelTextColor(text_color())
        legend.setBrush(pg.mkBrush(_with_alpha(bg, 200)))
        legend.setPen(pg.mkPen(hairline_color()))
        for _sample, label in legend.items:
            label.setText(label.text, color=css(text_color()))


def _no_si_prefix(axis: pg.AxisItem) -> None:
    """Units are part of the label text, so never rescale the tick values.

    (pyqtgraph 0.14 applies its SI scale to labelled axes even with the
    auto-prefix switched off, and then hides the factor; an empty range list
    disables the scaling itself.)
    """
    axis.enableAutoSIPrefix(False)
    axis.setSIPrefixEnableRanges(())
    axis.updateAutoSIPrefix()


def set_axis_label(pw: pg.PlotWidget, side: str, text: str) -> None:
    axis = pw.getPlotItem().getAxis(side)
    axis.setLabel(text, color=css(text_color()), siPrefixEnableRanges=())
    _no_si_prefix(axis)


def _with_alpha(c: QtGui.QColor, alpha: int) -> QtGui.QColor:
    c = QtGui.QColor(c)
    c.setAlpha(alpha)
    return c


# ── numbers ──────────────────────────────────────────────────────────────────

def fmt_number(v, sig: int = 3) -> str:
    """Compact number with ``sig`` significant digits (thousands separated)."""
    if v is None or not np.isfinite(v):
        return "–"
    v = float(v)
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 10 ** sig:
        s = f"{v:,.0f}"
    elif a < 1e-4:
        s = f"{v:.{max(sig - 1, 0)}e}"
    else:
        decimals = max(0, sig - 1 - int(math.floor(math.log10(a))))
        s = f"{v:.{decimals}f}"
    return s.replace("-", "−")


def fmt_scale(values, vmax: float) -> list[str]:
    """Numbers of one scale (colour bar) with the same decimals, 3 significant
    digits at ``vmax``."""
    vmax = abs(float(vmax))
    if not np.isfinite(vmax) or vmax == 0:
        return [fmt_number(v) for v in values]
    if vmax < 1e-4 or vmax >= 1e6:
        return [fmt_number(v) for v in values]
    decimals = max(0, 2 - int(math.floor(math.log10(vmax))))
    return [("0" if v == 0 else f"{v:,.{decimals}f}").replace("-", "−") for v in values]


def fmt_tick(v: float) -> str:
    """Axis tick label: shortest exact form (0.005, 0.2, 1, 500, 20,000)."""
    a = abs(v)
    if a == 0:
        return "0"
    if a < 1e-4 or a >= 1e7:
        s = f"{v:.0e}"
    elif a >= 1000:
        s = f"{v:,.0f}"
    else:
        s = f"{v:.6g}"
    return s.replace("-", "−")


def format_metric(v, metric: MetricDef, sig: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    if metric.integer:
        return f"{int(round(v)):,}"
    return fmt_number(v, sig)


BETTER_TEXT = {"low": "lower is better", "high": "higher is better",
               "zero": "closer to 0 is better", "one": "closer to 1 is better"}


def better_text(metric: MetricDef) -> str:
    return BETTER_TEXT.get(metric.better, "")


def best_indices(metric: MetricDef, values) -> set[int]:
    """Indices of the best finite value(s); empty if fewer than two values
    are finite or all of them tie."""
    valid = [i for i, v in enumerate(values) if v is not None and np.isfinite(v)]
    if len(valid) < 2:
        return set()
    best = valid[0]
    for i in valid[1:]:
        if is_better(metric, values[i], values[best]):
            best = i
    ties = {i for i in valid
            if not is_better(metric, values[best], values[i])}
    return set() if len(ties) == len(valid) else ties


# ── colour maps ──────────────────────────────────────────────────────────────

# ColorBrewer RdBu (reversed): blue = negative, near-white = 0, red = positive.
_DIVERGING_STOPS = [(33, 102, 172), (103, 169, 207), (209, 229, 240), (236, 236, 236),
                    (253, 219, 199), (239, 138, 98), (178, 24, 43)]
# Coarse viridis, used if pyqtgraph's bundled map cannot be loaded.
_VIRIDIS_STOPS = [(68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142),
                  (31, 158, 137), (53, 183, 121), (110, 206, 88), (181, 222, 43), (253, 231, 37)]
_LUTS: dict[str, np.ndarray] = {}


def _lut_from_stops(stops, n: int = 256) -> np.ndarray:
    stops = np.asarray(stops, np.float64)
    pos = np.linspace(0.0, 1.0, len(stops))
    t = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(t, pos, stops[:, k]) for k in range(3)], 1).round().astype(np.uint8)


def colormap_lut(mode: str) -> np.ndarray:
    """(256, 3) uint8 LUT: ``"signed"`` diverging, ``"absolute"`` viridis."""
    if mode not in _LUTS:
        if mode == "signed":
            _LUTS[mode] = _lut_from_stops(_DIVERGING_STOPS)
        else:
            try:
                lut = pg.colormap.get("viridis").getLookupTable(0.0, 1.0, 256, alpha=False)
                _LUTS[mode] = np.asarray(lut, np.uint8)[:, :3]
            except Exception:
                _LUTS[mode] = _lut_from_stops(_VIRIDIS_STOPS)
    return _LUTS[mode]


NAN_COLOR = np.array([0.55, 0.55, 0.55, 1.0], np.float32)


def error_colors(err: np.ndarray, vmax: float, mode: str) -> np.ndarray:
    """Per-vertex RGBA floats for signed errors ``err`` with range ``vmax``."""
    err = np.asarray(err, np.float64)
    vmax = max(float(vmax), 1e-12)
    if mode == "signed":
        t = 0.5 + 0.5 * np.clip(err / vmax, -1.0, 1.0)
    else:
        t = np.clip(np.abs(err) / vmax, 0.0, 1.0)
    finite = np.isfinite(t)
    idx = np.round(np.where(finite, t, 0.0) * 255).astype(np.int64)
    rgba = np.ones((len(err), 4), np.float32)
    rgba[:, :3] = colormap_lut(mode)[idx] / 255.0
    rgba[~finite] = NAN_COLOR
    return rgba


# ── colour bar ───────────────────────────────────────────────────────────────

class ColorBar(QtWidgets.QWidget):
    """Horizontal colour bar with tick labels, a caption and end notes."""

    MAX_BAR_WIDTH = 760

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lut = colormap_lut("signed")
        self._ticks: list[tuple[float, str]] = []
        self._caption = ""
        self._notes = ("", "")
        self.setMinimumHeight(78)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(600, 78)

    def set_scale(self, lut: np.ndarray, ticks: list[tuple[float, str]], caption: str,
                  notes: tuple[str, str] = ("", "")) -> None:
        """``ticks`` are (position 0..1, text) pairs."""
        self._lut = np.ascontiguousarray(lut, np.uint8)
        self._ticks = list(ticks)
        self._caption = caption
        self._notes = notes
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        text = pal.color(QtGui.QPalette.WindowText)
        muted = ui_muted_color()
        fm = QtGui.QFontMetrics(self.font())
        lh = fm.height()
        w = min(self.width() - 40, self.MAX_BAR_WIDTH)
        x0 = (self.width() - w) // 2
        y = 2
        # caption
        p.setPen(text)
        p.drawText(QtCore.QRect(x0, y, w, lh), Qt.AlignHCenter | Qt.AlignVCenter,
                   fm.elidedText(self._caption, Qt.ElideRight, w))
        y += lh + 3
        # gradient
        bar_h = 14
        img = QtGui.QImage(self._lut.tobytes(), len(self._lut), 1, 3 * len(self._lut),
                           QtGui.QImage.Format_RGB888).copy()
        p.drawImage(QtCore.QRect(x0, y, w, bar_h), img)
        p.setPen(QtGui.QPen(muted, 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QtCore.QRectF(x0 + 0.5, y + 0.5, w - 1, bar_h - 1))
        y += bar_h
        # ticks + labels
        for pos, label in self._ticks:
            x = x0 + pos * (w - 1)
            p.setPen(QtGui.QPen(muted, 1))
            p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y + 4))
            tw = fm.horizontalAdvance(label)
            left = min(max(x - tw / 2, x0 - 16), x0 + w + 16 - tw)
            p.setPen(text)
            p.drawText(QtCore.QRectF(left, y + 5, tw + 2, lh), Qt.AlignLeft | Qt.AlignVCenter, label)
        y += 5 + lh + 1
        # end notes
        left_note, right_note = self._notes
        p.setPen(muted)
        half = w // 2 - 6
        if left_note:
            p.drawText(QtCore.QRect(x0, y, half, lh), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(left_note, Qt.ElideRight, half))
        if right_note:
            p.drawText(QtCore.QRect(x0 + w - half, y, half, lh), Qt.AlignRight | Qt.AlignVCenter,
                       fm.elidedText(right_note, Qt.ElideLeft, half))
        p.end()


# ── flow layout (legend strips) ──────────────────────────────────────────────

class FlowLayout(QtWidgets.QLayout):
    """Left-to-right layout that wraps into new rows (Qt's flow-layout example)."""

    def __init__(self, parent=None, h_spacing: int = 14, v_spacing: int = 4):
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self._h, self._v = h_spacing, v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QtCore.QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QtCore.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect, test_only: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = r.x(), r.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h
            if next_x - self._h > r.right() + 1 and line_h > 0:
                x = r.x()
                y += line_h + self._v
                next_x = x + hint.width() + self._h
                line_h = 0
            if not test_only:
                item.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x = next_x
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


def color_swatch(rgb, size: int = 12) -> QtGui.QPixmap:
    pm = QtGui.QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(*rgb))
    p.drawRoundedRect(QtCore.QRectF(0, 0, size, size), 2.5, 2.5)
    p.end()
    return pm


class LegendStrip(QtWidgets.QWidget):
    """Wrapping row of ``■ 1 label`` items."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = FlowLayout(self)

    def set_items(self, items: list[tuple[str, tuple[int, int, int]]], numbered: bool = True) -> None:
        while self._layout.count():
            w = self._layout.takeAt(0).widget()
            if w is not None:
                w.hide()                 # gone now, not only when deleteLater runs
                w.setParent(None)
                w.deleteLater()
        for i, (label, rgb) in enumerate(items):
            box = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(5)
            sw = QtWidgets.QLabel()
            sw.setPixmap(color_swatch(rgb))
            h.addWidget(sw)
            text = QtWidgets.QLabel(f"<b>{i + 1}</b>&nbsp;&nbsp;{html_escape(label)}"
                                    if numbered else html_escape(label))
            h.addWidget(text)
            self._layout.addWidget(box)
            box.show()               # layouts show new children only via a queued call
        self.updateGeometry()


def html_escape(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


# ── plots ────────────────────────────────────────────────────────────────────

class NiceLogAxis(pg.AxisItem):
    """Axis whose log-mode labels are plain numbers on a 1-2-5 grid.

    pyqtgraph labels every minor log tick (0.004 0.005 0.006 ... collide) or
    uses ``2·10²``; this keeps all tick marks but labels only the mantissas
    that fit the visible number of decades.
    """

    def logTickStrings(self, values, scale, spacing):
        lo, hi = sorted(float(r) for r in self.range)
        decades = hi - lo
        if decades < 1.1:
            keep = {1, 2, 3, 4, 5, 6, 7, 8, 9}
        elif decades < 3.5:
            keep = {1, 2, 5}
        else:
            keep = {1}
        out = []
        for v in values:
            x = 10.0 ** float(v) * float(scale)
            if not np.isfinite(x) or x <= 0:
                out.append("")
                continue
            e = math.floor(math.log10(x) + 1e-9)
            mant = int(round(x / 10.0 ** e))
            if abs(x / 10.0 ** e - mant) > 1e-6 or mant not in keep:
                out.append("")
            else:
                out.append(fmt_tick(x))
        return out


def make_plot(parent=None) -> pg.PlotWidget:
    """Interactive plot with a 1-2-5 log axis at the bottom."""
    return pg.PlotWidget(parent, axisItems={"bottom": NiceLogAxis("bottom")})


class StaticPlot(pg.PlotWidget):
    """Plot without mouse interaction whose wheel events scroll the parent."""

    def __init__(self, parent=None, **kw):
        super().__init__(parent, **kw)
        item = self.getPlotItem()
        item.getViewBox().setMouseEnabled(x=False, y=False)
        item.hideButtons()
        item.setMenuEnabled(False)
        self.setFocusPolicy(Qt.NoFocus)

    def wheelEvent(self, ev):
        ev.ignore()


class BarChartCard(QtWidgets.QFrame):
    """One metric of the overview: a titled bar chart, one bar per entry."""

    PLOT_HEIGHT = 150

    def __init__(self, metric: MetricDef, parent=None):
        super().__init__(parent)
        self.metric_def = metric
        self.setObjectName("metricCard")
        self._labels: list[str] = []
        self._values: list[float] = []
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 4)
        lay.setSpacing(0)
        self._title = QtWidgets.QLabel(metric.label)
        f = self._title.font()
        f.setBold(True)
        self._title.setFont(f)
        self._subtitle = QtWidgets.QLabel("")
        sf = self._subtitle.font()
        sf.setPointSizeF(max(sf.pointSizeF() - 0.5, 7.0))
        self._subtitle.setFont(sf)
        lay.addWidget(self._title)
        lay.addWidget(self._subtitle)
        self.plot = StaticPlot()
        self.plot.setMinimumHeight(self.PLOT_HEIGHT)
        self.plot.setMaximumHeight(self.PLOT_HEIGHT)
        item = self.plot.getPlotItem()
        item.hideAxis("left")
        item.getViewBox().setDefaultPadding(0.0)
        item.layout.setContentsMargins(2, 4, 2, 0)
        axis = item.getAxis("bottom")
        axis.setStyle(tickLength=0, tickTextOffset=4)
        lay.addWidget(self.plot)
        self.setMinimumWidth(240)
        self.apply_theme()

    def apply_theme(self) -> None:
        style_plot(self.plot)
        pal = QtWidgets.QApplication.palette()
        # Small multiples sit on the card's own surface rather than a plot box.
        self._bg = pal.color(QtGui.QPalette.Window)
        self.plot.setBackground(self._bg)
        axis = self.plot.getPlotItem().getAxis("bottom")
        axis.setTextPen(pg.mkPen(card_text_color()))
        axis.setPen(pg.mkPen(mix(card_text_color(), self._bg, 0.6)))
        border = mix(pal.color(QtGui.QPalette.WindowText), pal.color(QtGui.QPalette.Window), 0.82)
        self.setStyleSheet(f"QFrame#metricCard {{ border: 1px solid {border.name()};"
                           " border-radius: 6px; }}")
        self._subtitle.setStyleSheet(f"color: {ui_muted_color().name()};")

    def set_data(self, labels: list[str], colors: list[tuple[int, int, int]], values: list[float],
                 best: set[int], unit_text: str, raw_note: str = "") -> None:
        """Draw the bars.  ``values`` are already converted to the display unit."""
        m = self.metric_def
        self._labels = list(labels)
        self._values = list(values)
        sub = " · ".join(t for t in (unit_text, better_text(m)) if t)
        self._subtitle.setText(sub)
        self._update_title()
        pi = self.plot.getPlotItem()
        pi.clear()
        n = len(values)
        if n == 0:
            return
        v = np.array([x if x is not None else np.nan for x in values], np.float64)
        finite = np.isfinite(v)
        bg = self._bg
        tc = card_text_color()
        # baseline and reference line
        pi.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(mix(tc, bg, 0.55), width=1)))
        ref = 1.0 if m.better == "one" else None
        if ref is not None:
            line = pg.InfiniteLine(pos=ref, angle=0,
                                   pen=pg.mkPen(mix(tc, bg, 0.45), width=1, style=Qt.DashLine))
            pi.addItem(line)
        xs = np.arange(n, dtype=np.float64)
        heights = np.where(finite, v, 0.0)
        brushes = [pg.mkBrush(*c) for c in colors]
        pens = [pg.mkPen(tc, width=2.5) if i in best else pg.mkPen(bg, width=1)
                for i in range(n)]
        pi.addItem(pg.BarGraphItem(x=xs, height=heights, width=0.56, brushes=brushes, pens=pens))
        # value labels
        font = QtGui.QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 0.5, 7.0))
        bold = QtGui.QFont(font)
        bold.setBold(True)
        for i in range(n):
            text = format_metric(v[i], m) if finite[i] else "n/a"
            is_best = i in best
            if is_best:
                text = "★ " + text
            neg = finite[i] and v[i] < 0
            ti = pg.TextItem(text, color=tc, anchor=(0.5, 0.0 if neg else 1.0))
            ti.setFont(bold if is_best else font)
            ti.setPos(float(i), float(heights[i]))
            pi.addItem(ti)
        # ranges: always include 0 (and the reference) and leave room for labels
        lo = min(0.0, float(np.min(heights)), ref if ref is not None else 0.0)
        hi = max(0.0, float(np.max(heights)), ref if ref is not None else 0.0)
        span = hi - lo if hi > lo else 1.0
        pad_top = 0.24 * span if hi > 0 or lo == 0 else 0.04 * span
        pad_bot = 0.24 * span if lo < 0 else 0.0
        pi.setYRange(lo - pad_bot, hi + pad_top, padding=0)
        pi.setXRange(-0.55, n - 0.45, padding=0)
        # tooltip with all values
        rows = "".join(
            f"<tr><td>{html_escape(lab)}</td><td align='right'>&nbsp;&nbsp;"
            f"{'★ ' if i in best else ''}{format_metric(v[i], m, 4) if finite[i] else 'n/a'}"
            f"</td></tr>" for i, lab in enumerate(labels))
        desc = html_escape(m.description)
        tip = (f"<b>{html_escape(m.label)}</b>"
               + (f"<br>{desc}" if desc else "")
               + f"<br><i>{better_text(m)}</i>"
               + (f" · {html_escape(unit_text)}" if unit_text else "")
               + (f"<br>{raw_note}" if raw_note else "")
               + f"<table>{rows}</table>")
        pi.setToolTip(tip)
        self.setToolTip(tip)
        self._update_ticks()

    # ── layout-dependent parts ────────────────────────────────────────────────
    def _update_title(self) -> None:
        fm = QtGui.QFontMetrics(self._title.font())
        width = max(self._title.width(), 60)
        self._title.setText(fm.elidedText(self.metric_def.label, Qt.ElideRight, width))

    def tick_mode(self) -> str:
        return getattr(self, "_tick_mode", "labels")

    def _update_ticks(self) -> None:
        axis = self.plot.getPlotItem().getAxis("bottom")
        n = len(self._labels)
        if n == 0:
            axis.setTicks([[], []])
            return
        fm = QtGui.QFontMetrics(axis.style.get("tickFont") or self.plot.font())
        slot = max((self.plot.width() - 8) / n - 8, 10)
        widths = [fm.horizontalAdvance(s) for s in self._labels]
        if max(widths) <= slot:
            ticks = list(self._labels)
            self._tick_mode = "labels"
        else:
            elided = [fm.elidedText(s, Qt.ElideRight, int(slot)) for s in self._labels]
            if all(len(e.rstrip("…")) >= min(6, len(s)) for e, s in zip(elided, self._labels)):
                ticks = elided
                self._tick_mode = "elided"
            else:
                ticks = [str(i + 1) for i in range(n)]
                self._tick_mode = "numbers"
        axis.setTicks([[(float(i), t) for i, t in enumerate(ticks)], []])

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._update_title()
        self._update_ticks()


class CardGrid(QtWidgets.QWidget):
    """Grid of equally wide cards whose column count follows the width.

    All grids of the overview share :attr:`card_width`, so groups with fewer
    cards than columns keep the same card size (empty cells are padded).
    """

    def __init__(self, card_width: int = 320, parent=None):
        super().__init__(parent)
        self._grid = QtWidgets.QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(10)
        self._card_width = card_width
        self._widgets: list[QtWidgets.QWidget] = []
        self._fillers: list[QtWidgets.QWidget] = []
        self._cols = 0

    def set_widgets(self, widgets: list[QtWidgets.QWidget]) -> None:
        self._widgets = list(widgets)
        self._cols = 0
        self._relayout()

    def _columns(self) -> int:
        sp = self._grid.horizontalSpacing()
        return max(1, (self.width() + sp) // (self._card_width + sp))

    def _relayout(self) -> None:
        cols = self._columns()
        if cols == self._cols:
            return
        self._cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for f in self._fillers:
            f.hide()
            f.setParent(None)
            f.deleteLater()
        self._fillers = []
        for i, w in enumerate(self._widgets):
            self._grid.addWidget(w, i // cols, i % cols)
        n = len(self._widgets)
        for i in range(n, max(cols, n)):        # pad the first row only
            if i >= cols:
                break
            filler = QtWidgets.QWidget()
            self._fillers.append(filler)
            self._grid.addWidget(filler, 0, i)
        for c in range(cols):
            self._grid.setColumnStretch(c, 1)
        for c in range(cols, 16):
            self._grid.setColumnStretch(c, 0)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._relayout()
