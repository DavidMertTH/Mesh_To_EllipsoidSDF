"""Workflow workspace widgets for the main window.

The main window is organised along the fitting workflow instead of free docks:

* :class:`StepBar` — the steps (Mesh → Fit → Motion → Export) in the top bar;
  each step shows its own inspector page.
* :class:`SegmentedControl` — a row of exclusive buttons for choices with few
  options (presets, function form, …); :func:`segmented_for_combo` mirrors an
  existing ``QComboBox`` so the combo stays the persisted source of truth.
* :class:`CollapsibleSection` — the "Advanced" part of a page, collapsed by
  default, so expert knobs stay reachable without crowding the essentials.
* :class:`AnalysisDrawer` — the diagnostic panels (progress graphs, SDF slice,
  runs, morph curves, pose error) as tabs in a drawer along the bottom.
* :class:`LiveFitStatus` — one compact line + thin bar for the running fit.

Colours follow the existing workspace look (the former dock-tab palette and
the theme's primary colour), re-applied through ``apply_theme``.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

import theme

QWIDGETSIZE_MAX = 16777215


def workspace_colors() -> dict:
    """Neutral surface colours shared by the workspace widgets (light/dark)."""
    if theme.is_dark_mode():
        return {
            "bar": "#252830", "hover": "#303540", "active": "#383e4b",
            "fg": "#9da5b4", "fg_active": "#f3f5f8", "border": "#3a3f4b",
            "muted": "#8a93a8",
        }
    return {
        "bar": "#e3e6eb", "hover": "#edf0f4", "active": "#ffffff",
        "fg": "#5e6673", "fg_active": "#171a20", "border": "#c3c8d0",
        "muted": "#6b7280",
    }


# ── segmented control ─────────────────────────────────────────────────────


class SegmentedControl(QtWidgets.QFrame):
    """Exclusive buttons in one rounded row; ``currentIndex`` -1 = none."""

    currentIndexChanged = QtCore.Signal(int)

    def __init__(self, items=(), parent=None):
        super().__init__(parent)
        self.setObjectName("SegmentedControl")
        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self._on_clicked)
        self._layout = QtWidgets.QHBoxLayout(self)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setSpacing(2)
        self._data: list = []
        for item in items:
            if isinstance(item, (tuple, list)):
                self.add_segment(*item)
            else:
                self.add_segment(str(item))
        self.apply_theme()

    def add_segment(self, text: str, data=None,
                    tooltip: str = "") -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton(self)
        button.setText(text)
        button.setCheckable(True)
        button.setAutoRaise(True)
        button.setCursor(QtCore.Qt.PointingHandCursor)
        button.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        if tooltip:
            button.setToolTip(tooltip)
        index = len(self._data)
        self._group.addButton(button, index)
        self._layout.addWidget(button)
        self._data.append(data if data is not None else text)
        return button

    def button(self, index: int) -> QtWidgets.QAbstractButton | None:
        return self._group.button(index)

    def count(self) -> int:
        return len(self._data)

    def currentIndex(self) -> int:  # noqa: N802 - Qt-style API
        return self._group.checkedId()

    def currentData(self):  # noqa: N802 - Qt-style API
        index = self.currentIndex()
        return self._data[index] if 0 <= index < len(self._data) else None

    def findData(self, data) -> int:  # noqa: N802 - Qt-style API
        for index, value in enumerate(self._data):
            if value == data:
                return index
        return -1

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802 - Qt-style API
        """Select *index* without emitting; -1 clears the selection."""
        button = self._group.button(index)
        if button is not None:
            button.setChecked(True)
            return
        checked = self._group.checkedButton()
        if checked is not None:
            self._group.setExclusive(False)
            checked.setChecked(False)
            self._group.setExclusive(True)

    def _on_clicked(self, index: int) -> None:
        self.currentIndexChanged.emit(index)

    def apply_theme(self) -> None:
        c = workspace_colors()
        self.setStyleSheet(
            "QFrame#SegmentedControl {"
            f" background: {c['bar']}; border: 1px solid {c['border']};"
            " border-radius: 6px; }"
            "QFrame#SegmentedControl QToolButton {"
            f" color: {c['fg']}; background: transparent; border: none;"
            " border-radius: 4px; padding: 3px 6px; }"
            "QFrame#SegmentedControl QToolButton:hover:!checked {"
            f" background: {c['hover']}; }}"
            "QFrame#SegmentedControl QToolButton:checked {"
            f" color: {c['fg_active']}; background: {c['active']};"
            f" border-bottom: 2px solid {theme.BLUE_HEX}; font-weight: 600; }}"
            "QFrame#SegmentedControl QToolButton:disabled {"
            f" color: {c['border']}; }}"
        )


def segmented_for_combo(combo: QtWidgets.QComboBox,
                        labels: list[str] | None = None) -> SegmentedControl:
    """A segmented control that mirrors *combo* in both directions.

    The combo keeps owning the value (settings persistence, other code reads
    it); the segments only display and set it.  Disabled combo items become
    disabled segments.
    """
    seg = SegmentedControl()
    model = combo.model()
    for index in range(combo.count()):
        text = labels[index] if labels and index < len(labels) \
            else combo.itemText(index)
        tip = combo.itemData(index, QtCore.Qt.ToolTipRole) or ""
        button = seg.add_segment(text, combo.itemData(index), str(tip))
        item = model.item(index) if hasattr(model, "item") else None
        if item is not None and not item.isEnabled():
            button.setEnabled(False)
    if combo.toolTip():
        seg.setToolTip(combo.toolTip())
    seg.setCurrentIndex(combo.currentIndex())
    seg.currentIndexChanged.connect(
        lambda index: combo.setCurrentIndex(index) if index >= 0 else None)
    combo.currentIndexChanged.connect(seg.setCurrentIndex)
    return seg


class PresetControl(SegmentedControl):
    """Segments that each stand for one value of a numeric widget.

    Clicking a preset writes its value into *target* (a spin box); editing the
    target elsewhere re-selects the matching preset, or none for a custom
    value.  ``hint`` (optional label) shows what the current value means.
    """

    def __init__(self, target, presets, hint: QtWidgets.QLabel | None = None,
                 describe=None, parent=None):
        super().__init__(parent=parent)
        self._target = target
        self._hint = hint
        self._describe = describe or (lambda value, name: str(value))
        for name, value, tooltip in presets:
            self.add_segment(name, value, tooltip)
        self.currentIndexChanged.connect(self._on_preset)
        target.valueChanged.connect(self.sync_from_target)
        self.sync_from_target()

    def _on_preset(self, index: int) -> None:
        value = self._data[index]
        if self._target.value() != value:
            self._target.setValue(value)
        self.sync_from_target()

    def sync_from_target(self, *_args) -> None:
        value = self._target.value()
        index = self.findData(value)
        self.setCurrentIndex(index)
        if self._hint is not None:
            name = self.button(index).text() if index >= 0 else "Custom"
            self._hint.setText(self._describe(value, name))


# ── collapsible "Advanced" section ────────────────────────────────────────


class CollapsibleSection(QtWidgets.QWidget):
    """A header button that shows/hides its body (collapsed by default)."""

    toggled = QtCore.Signal(bool)

    def __init__(self, title: str, parent=None, expanded: bool = False):
        super().__init__(parent)
        self._title = title
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self._header = QtWidgets.QToolButton(self)
        self._header.setObjectName("CollapsibleHeader")
        self._header.setCheckable(True)
        self._header.setAutoRaise(True)
        self._header.setCursor(QtCore.Qt.PointingHandCursor)
        self._header.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._header.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self._header.toggled.connect(self.set_expanded)
        outer.addWidget(self._header)
        self._body = QtWidgets.QWidget(self)
        self._body_layout = QtWidgets.QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(8)
        outer.addWidget(self._body)
        self.set_expanded(expanded)
        self.apply_theme()

    @property
    def body_layout(self) -> QtWidgets.QVBoxLayout:
        return self._body_layout

    def add_widget(self, widget: QtWidgets.QWidget, stretch: int = 0) -> None:
        self._body_layout.addWidget(widget, stretch)

    def set_title(self, title: str) -> None:
        self._title = title
        self._header.setText(title)

    def is_expanded(self) -> bool:
        return self._header.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if self._header.isChecked() != expanded:
            self._header.setChecked(expanded)   # re-enters via toggled
            return
        self._header.setArrowType(
            QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self._header.setText(self._title)
        self._body.setVisible(expanded)
        self.toggled.emit(expanded)

    def apply_theme(self) -> None:
        c = workspace_colors()
        self._header.setStyleSheet(
            "QToolButton#CollapsibleHeader {"
            f" color: {c['fg']}; border: 1px dashed {c['border']};"
            " border-radius: 6px; padding: 4px 6px; text-align: left; }"
            "QToolButton#CollapsibleHeader:hover {"
            f" background: {c['hover']}; }}"
            "QToolButton#CollapsibleHeader:checked {"
            f" color: {c['fg_active']}; border-style: solid; }}"
        )


# ── step bar ──────────────────────────────────────────────────────────────


class StepBar(QtWidgets.QWidget):
    """Workflow steps as exclusive buttons; hidden steps are not numbered."""

    stepSelected = QtCore.Signal(str)

    def __init__(self, steps, parent=None):
        super().__init__(parent)
        self.setObjectName("StepBar")
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QtWidgets.QToolButton] = {}
        self._titles: dict[str, str] = {}
        self._done: dict[str, bool] = {}
        self._hidden: set[str] = set()
        for key, title, tooltip in steps:
            button = QtWidgets.QToolButton(self)
            button.setCheckable(True)
            button.setAutoRaise(True)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.setToolTip(tooltip)
            button.clicked.connect(
                lambda _checked=False, k=key: self._on_clicked(k))
            self._group.addButton(button)
            layout.addWidget(button)
            self._buttons[key] = button
            self._titles[key] = title
            self._done[key] = False
        self._relabel()
        self.apply_theme()

    def keys(self) -> list[str]:
        return list(self._buttons)

    def visible_keys(self) -> list[str]:
        return [key for key in self._buttons if key not in self._hidden]

    def current(self) -> str | None:
        for key, button in self._buttons.items():
            if button.isChecked():
                return key
        return None

    def set_current(self, key: str, emit: bool = False) -> None:
        button = self._buttons.get(key)
        if button is None or key in self._hidden:
            return
        button.setChecked(True)
        if emit:
            self.stepSelected.emit(key)

    def set_step_visible(self, key: str, visible: bool) -> None:
        if key not in self._buttons:
            return
        if visible:
            self._hidden.discard(key)
        else:
            self._hidden.add(key)
        self._buttons[key].setVisible(bool(visible))
        self._relabel()

    def is_step_visible(self, key: str) -> bool:
        return key in self._buttons and key not in self._hidden

    def set_done(self, key: str, done: bool) -> None:
        if key in self._done and self._done[key] != bool(done):
            self._done[key] = bool(done)
            self._relabel()

    def is_done(self, key: str) -> bool:
        return bool(self._done.get(key))

    def step_text(self, key: str) -> str:
        return self._buttons[key].text()

    def _on_clicked(self, key: str) -> None:
        self.stepSelected.emit(key)

    def _relabel(self) -> None:
        number = 0
        for key, button in self._buttons.items():
            if key in self._hidden:
                continue
            number += 1
            mark = "✓" if self._done[key] else str(number)
            button.setText(f"{mark}  {self._titles[key]}")

    def apply_theme(self) -> None:
        c = workspace_colors()
        self.setStyleSheet(
            "QWidget#StepBar QToolButton {"
            f" color: {c['fg']}; background: transparent;"
            " border: 1px solid transparent; border-radius: 6px;"
            " padding: 4px 12px; }"
            "QWidget#StepBar QToolButton:hover:!checked {"
            f" background: {c['hover']}; }}"
            "QWidget#StepBar QToolButton:checked {"
            f" color: {c['fg_active']}; background: {c['active']};"
            f" border: 1px solid {c['border']};"
            f" border-bottom: 2px solid {theme.BLUE_HEX}; font-weight: 600; }}"
        )


# ── analysis drawer ───────────────────────────────────────────────────────


class AnalysisDrawer(QtWidgets.QWidget):
    """Diagnostic panels as tabs in a drawer that folds down to its tab row."""

    openChanged = QtCore.Signal(bool)

    def __init__(self, title: str = "Analysis", parent=None):
        super().__init__(parent)
        self.setObjectName("AnalysisDrawer")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._header = QtWidgets.QFrame(self)
        self._header.setObjectName("AnalysisDrawerHeader")
        header = QtWidgets.QHBoxLayout(self._header)
        header.setContentsMargins(6, 0, 6, 0)
        header.setSpacing(6)
        self._toggle = QtWidgets.QToolButton(self._header)
        self._toggle.setObjectName("AnalysisDrawerToggle")
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setAutoRaise(True)
        self._toggle.setCursor(QtCore.Qt.PointingHandCursor)
        self._toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._toggle.setToolTip("Show or hide the analysis panels")
        self._toggle.toggled.connect(self.set_open)
        header.addWidget(self._toggle)
        self._tabs = QtWidgets.QTabBar(self._header)
        self._tabs.setDrawBase(False)
        self._tabs.setExpanding(False)
        self._tabs.setDocumentMode(True)
        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._tabs.tabBarClicked.connect(self._on_tab_clicked)
        header.addWidget(self._tabs)
        header.addStretch(1)
        layout.addWidget(self._header)

        self._stack = QtWidgets.QStackedWidget(self)
        layout.addWidget(self._stack, 1)
        self._keys: list[str] = []
        self._open = True
        self.set_open(False)
        self.apply_theme()

    def add_page(self, key: str, widget: QtWidgets.QWidget,
                 title: str) -> None:
        self._keys.append(key)
        # Scrollable, so the drawer may be shorter than a page's minimum.
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(widget)
        self._stack.addWidget(scroll)
        self._tabs.addTab(title)
        self._update_height_limit()

    def keys(self) -> list[str]:
        return list(self._keys)

    def current_key(self) -> str | None:
        index = self._tabs.currentIndex()
        return self._keys[index] if 0 <= index < len(self._keys) else None

    def show_page(self, key: str, open_drawer: bool | None = None) -> None:
        """Select *key*'s tab; ``open_drawer`` True/False also opens/closes."""
        if key in self._keys:
            self._tabs.setCurrentIndex(self._keys.index(key))
        if open_drawer is not None:
            self.set_open(open_drawer)

    def is_open(self) -> bool:
        return self._open

    def header_height(self) -> int:
        return self._header.sizeHint().height()

    def set_open(self, open_: bool) -> None:
        open_ = bool(open_)
        if self._toggle.isChecked() != open_:
            self._toggle.setChecked(open_)      # re-enters via toggled
            return
        self._toggle.setArrowType(
            QtCore.Qt.DownArrow if open_ else QtCore.Qt.UpArrow)
        if open_ == self._open:
            return
        self._open = open_
        self._stack.setVisible(open_)
        self._update_height_limit()
        self.openChanged.emit(open_)

    def _update_height_limit(self) -> None:
        """Folded, the drawer is exactly as tall as its tab row."""
        self.setMaximumHeight(
            QWIDGETSIZE_MAX if self._open else self.header_height())

    def _on_tab_changed(self, index: int) -> None:
        if 0 <= index < self._stack.count():
            self._stack.setCurrentIndex(index)

    def _on_tab_clicked(self, index: int) -> None:
        if index >= 0 and not self._open:
            self.set_open(True)

    def apply_theme(self) -> None:
        c = workspace_colors()
        self._header.setStyleSheet(
            "QFrame#AnalysisDrawerHeader {"
            f" background: {c['bar']}; border-top: 1px solid {c['border']}; }}"
            "QToolButton#AnalysisDrawerToggle {"
            f" color: {c['fg_active']}; font-weight: 600; border: none;"
            " padding: 4px 6px; }"
            "QTabBar::tab {"
            f" color: {c['fg']}; background: transparent; border: 0;"
            " padding: 5px 12px; border-bottom: 2px solid transparent; }"
            "QTabBar::tab:hover:!selected {"
            f" background: {c['hover']}; }}"
            "QTabBar::tab:selected {"
            f" color: {c['fg_active']}; background: {c['active']};"
            f" border-bottom: 2px solid {theme.BLUE_HEX}; }}"
        )
        self._update_height_limit()


# ── live fit status (top bar) ─────────────────────────────────────────────


class LiveFitStatus(QtWidgets.QWidget):
    """One line of fit status above a thin progress bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._label = QtWidgets.QLabel("")
        self._label.setObjectName("LiveFitStatusLabel")
        layout.addWidget(self._label)
        self._bar = QtWidgets.QProgressBar(self)
        self._bar.setRange(0, 1000)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(4)
        layout.addWidget(self._bar)
        self.setMinimumWidth(200)
        self.setVisible(False)
        self.apply_theme()

    def text(self) -> str:
        return self._label.text()

    def set_status(self, text: str, fraction: float | None = None) -> None:
        """Show *text*; ``fraction`` 0..1 fills the bar, None hides it."""
        self._label.setText(text)
        self._bar.setVisible(fraction is not None)
        if fraction is not None:
            self._bar.setValue(int(round(max(0.0, min(1.0, fraction)) * 1000)))
        self.setVisible(bool(text))

    def apply_theme(self) -> None:
        c = workspace_colors()
        self._label.setStyleSheet(f"color: {c['fg']}; font-size: 11px;")
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: {c['bar']}; border: none;"
            " border-radius: 2px; }"
            f"QProgressBar::chunk {{ background: {theme.BLUE_HEX};"
            " border-radius: 2px; }")


def reveal_in_file_manager(path) -> None:
    """Open the file manager with *path* selected (its folder on other systems)."""
    import subprocess
    import sys
    from pathlib import Path
    path = Path(path)
    try:
        if sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", str(path)])
            return
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
            return
    except OSError:
        pass
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.parent)))


class FileDragChip(QtWidgets.QFrame):
    """An exported file the user can drag out of the app (into Unity, Blender, a folder).

    Hidden until :meth:`set_file`; double-click shows the file in the file manager.
    """

    def __init__(self, hint: str = "", parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("FileDragChip")
        self._path = None
        self._press = None
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 5, 6, 5)
        layout.setSpacing(8)
        self._grip = QtWidgets.QLabel("⠿")
        self._grip.setStyleSheet("font-size: 16px;")
        layout.addWidget(self._grip)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(0)
        self._name = QtWidgets.QLabel("")
        self._name.setStyleSheet("font-weight: 600;")
        self._hint = QtWidgets.QLabel(hint)
        self._hint.setWordWrap(True)
        texts.addWidget(self._name)
        texts.addWidget(self._hint)
        layout.addLayout(texts, 1)
        self._btn_show = QtWidgets.QToolButton()
        self._btn_show.setText("Show")
        self._btn_show.setToolTip("Show the file in its folder")
        self._btn_show.setAutoRaise(True)
        self._btn_show.clicked.connect(self.reveal)
        layout.addWidget(self._btn_show)
        self.setCursor(QtCore.Qt.OpenHandCursor)
        self.apply_theme()
        self.hide()

    def path(self):
        return self._path

    def set_file(self, path) -> None:
        from pathlib import Path
        self._path = Path(path)
        self._name.setText(self._path.name)
        self.setToolTip(f"{self._path}\nDrag it where you need it; double-click shows it in its folder.")
        self.show()

    def reveal(self) -> None:
        if self._path is not None:
            reveal_in_file_manager(self._path)

    def mime_data(self) -> QtCore.QMimeData:
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(self._path))])
        return mime

    def mousePressEvent(self, event):  # noqa: N802 - Qt override
        if event.button() == QtCore.Qt.LeftButton:
            self._press = event.position().toPoint()
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt override
        self._press = None
        self.setCursor(QtCore.Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt override
        if (self._press is not None and self._path is not None and self._path.exists()
                and (event.position().toPoint() - self._press).manhattanLength()
                >= QtWidgets.QApplication.startDragDistance()):
            self._press = None
            drag = QtGui.QDrag(self)
            drag.setMimeData(self.mime_data())
            drag.setPixmap(self.grab())
            drag.exec(QtCore.Qt.CopyAction)
            self.setCursor(QtCore.Qt.OpenHandCursor)
            return
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt override
        self.reveal()
        super().mouseDoubleClickEvent(event)

    def apply_theme(self) -> None:
        c = workspace_colors()
        self.setStyleSheet(
            "QFrame#FileDragChip {"
            f" background: {c['bar']}; border: 1px dashed {c['muted']}; border-radius: 6px; }}"
            f"QFrame#FileDragChip:hover {{ border-color: {theme.BLUE_HEX}; }}")
        self._hint.setStyleSheet(f"color: {c['muted']}; font-size: 11px;")
        self._grip.setStyleSheet(f"color: {c['muted']}; font-size: 16px;")


def muted_label(text: str = "", word_wrap: bool = True) -> QtWidgets.QLabel:
    """Small grey helper text in the workspace style."""
    label = QtWidgets.QLabel(text)
    label.setWordWrap(word_wrap)
    label.setObjectName("WorkspaceHint")
    label.setStyleSheet("font-size: 11px; color: gray;")
    return label


def section_label(text: str) -> QtWidgets.QLabel:
    """Small bold caption above a group of controls on an inspector page."""
    label = QtWidgets.QLabel(text)
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    return label


def card_frame() -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    """A softly tinted box for status/result text on an inspector page."""
    frame = QtWidgets.QFrame()
    frame.setObjectName("WorkspaceCard")
    layout = QtWidgets.QVBoxLayout(frame)
    layout.setContentsMargins(8, 6, 8, 6)
    layout.setSpacing(2)
    return frame, layout


def style_cards(root: QtWidgets.QWidget) -> None:
    """Theme every ``WorkspaceCard`` below *root*."""
    c = workspace_colors()
    for frame in root.findChildren(QtWidgets.QFrame, "WorkspaceCard"):
        frame.setStyleSheet(
            "QFrame#WorkspaceCard {"
            f" background: {c['bar']}; border: 1px solid {c['border']};"
            " border-radius: 6px; }")


def primary_button_style() -> str:
    """The one prominent action of the current step, in the theme colour."""
    rgb = theme.BLUE
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    fg = "#111318" if luminance > 150 else "#ffffff"
    hover = theme.hex_str(theme.scaled(rgb, 0.9))
    return (
        "QPushButton {"
        f" background: {theme.BLUE_HEX}; color: {fg}; border: none;"
        " border-radius: 6px; padding: 6px 16px; font-weight: 600; }"
        f"QPushButton:hover {{ background: {hover}; }}"
        "QPushButton:disabled { background: palette(midlight);"
        " color: palette(mid); }"
    )


def secondary_button_style() -> str:
    """A second prominent action next to the primary one: outlined in the theme colour."""
    hover = theme.hex_str(theme.scaled(theme.BLUE, 0.9))
    return (
        "QPushButton {"
        f" background: transparent; color: {theme.BLUE_HEX}; border: 1.5px solid {theme.BLUE_HEX};"
        " border-radius: 6px; padding: 5px 14px; font-weight: 600; }"
        f"QPushButton:hover {{ color: {hover}; border-color: {hover}; }}"
        "QPushButton:disabled { color: palette(mid); border-color: palette(midlight); }"
    )


def stop_button_style() -> str:
    return (
        "QPushButton { background: #c0392b; color: white; border: none;"
        " border-radius: 6px; padding: 6px 14px; font-weight: 600; }"
        "QPushButton:hover { background: #a93226; }"
    )


__all__ = [
    "AnalysisDrawer", "CollapsibleSection", "LiveFitStatus", "PresetControl",
    "SegmentedControl", "StepBar", "card_frame", "muted_label",
    "primary_button_style", "secondary_button_style", "section_label", "segmented_for_combo",
    "stop_button_style", "style_cards", "workspace_colors",
]


if __name__ == "__main__":  # pragma: no cover - manual preview
    app = QtWidgets.QApplication([])
    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)
    bar = StepBar([("a", "Mesh", ""), ("b", "Fit", ""), ("c", "Motion", "")])
    bar.set_current("b")
    bar.set_done("a", True)
    v.addWidget(bar)
    v.addWidget(SegmentedControl(["Fast", "Balanced", "Best"]))
    sec = CollapsibleSection("Advanced")
    sec.add_widget(QtWidgets.QLabel("hidden knob"))
    v.addWidget(sec)
    w.show()
    app.exec()
