"""Settings panel built automatically from a method's :class:`Param` list.

``int`` -> QSpinBox, ``float`` -> QDoubleSpinBox, ``bool`` -> QCheckBox,
``choice`` -> QComboBox, ``str`` -> QLineEdit.  ``advanced`` parameters go into
a collapsible section (collapsed by default).  Editing a value asks the method
for dependent changes (:meth:`ApproxMethod.param_updates`, e.g. a preset that
sets loss weights) and applies them without re-triggering itself.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6 import QtCore, QtWidgets

from ..methods.base import ApproxMethod, Param

_INT_MIN, _INT_MAX = -2**31, 2**31 - 1
_FLOAT_LIMIT = 1e12


def _decimals_for(p: Param) -> int:
    """At least ``p.decimals``, more if the default would otherwise round away."""
    decimals = int(p.decimals)
    try:
        v = abs(float(p.default))
    except (TypeError, ValueError):
        v = 0.0
    if 0.0 < v < 1.0:
        decimals = max(decimals, -int(math.floor(math.log10(v))) + 2)
    return int(min(max(decimals, 0), 10))


def coerce_param(p: Param, value) -> Any:
    """``Param.coerce`` that falls back to the default instead of raising."""
    try:
        v = p.coerce(value)
    except (TypeError, ValueError, OverflowError):
        return p.default
    if p.kind in ("int", "float"):
        if isinstance(v, float) and not math.isfinite(v):
            return p.default
        if p.minimum is not None:
            v = max(v, type(v)(p.minimum))
        if p.maximum is not None:
            v = min(v, type(v)(p.maximum))
    return v


def sanitize_params(method_cls: type[ApproxMethod], saved: dict | None) -> dict:
    """Saved values -> a complete, valid parameter dict for ``method_cls``.

    Unknown keys are dropped, missing keys get their defaults, values are
    coerced (``Param.coerce``) and clamped to the declared range.
    """
    saved = saved if isinstance(saved, dict) else {}
    out = {}
    for p in method_cls.params():
        out[p.key] = coerce_param(p, saved[p.key]) if p.key in saved else p.default
    return out


class _CollapsibleSection(QtWidgets.QWidget):
    """A header button that shows / hides a body widget."""

    def __init__(self, title: str, body: QtWidgets.QWidget, parent=None):
        super().__init__(parent)
        self.button = QtWidgets.QToolButton(self)
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setChecked(False)
        self.button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.button.setArrowType(QtCore.Qt.RightArrow)
        self.button.setAutoRaise(True)
        self.button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.body = body
        self.body.setVisible(False)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.button)
        lay.addWidget(self.body)
        self.button.toggled.connect(self.set_expanded)

    def set_expanded(self, expanded: bool) -> None:
        if self.button.isChecked() != expanded:
            self.button.setChecked(expanded)
            return
        self.button.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.body.setVisible(expanded)

    def is_expanded(self) -> bool:
        return self.button.isChecked()


class ParamPanel(QtWidgets.QWidget):
    """Editable form for one method's settings.

    Signals
    -------
    changed()   a value changed (by the user, a dependent update, reset or
                :meth:`set_values`); emitted once per edit.
    """

    changed = QtCore.Signal()

    def __init__(self, method: ApproxMethod | type[ApproxMethod], parent=None):
        super().__init__(parent)
        self._method = method() if isinstance(method, type) else method
        self._params: list[Param] = list(type(self._method).params())
        self._by_key: dict[str, Param] = {p.key: p for p in self._params}
        self._editors: dict[str, QtWidgets.QWidget] = {}
        self._applying = False          # True while values are set programmatically

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        basic = [p for p in self._params if not p.advanced]
        advanced = [p for p in self._params if p.advanced]

        if basic:
            root.addLayout(self._build_form(basic))
        self.advanced_section: _CollapsibleSection | None = None
        if advanced:
            body = QtWidgets.QWidget(self)
            body.setLayout(self._build_form(advanced))
            body.layout().setContentsMargins(12, 0, 0, 0)
            self.advanced_section = _CollapsibleSection(f"Advanced ({len(advanced)})", body, self)
            root.addWidget(self.advanced_section)
        if not self._params:
            note = QtWidgets.QLabel("This method has no settings.", self)
            note.setEnabled(False)
            root.addWidget(note)

        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.reset_button = QtWidgets.QPushButton("Reset to defaults", self)
        self.reset_button.setToolTip("Set every setting of this column back to the method's default.")
        self.reset_button.clicked.connect(self.reset_defaults)
        self.reset_button.setEnabled(bool(self._params))
        row.addWidget(self.reset_button)
        root.addLayout(row)
        root.addStretch(1)

    # ── construction ─────────────────────────────────────────────────────────
    def _build_form(self, params: list[Param]) -> QtWidgets.QFormLayout:
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(3)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.DontWrapRows)
        form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        for p in params:
            editor = self._make_editor(p)
            self._editors[p.key] = editor
            tip = p.tooltip or ""
            if tip:
                editor.setToolTip(tip)
            if p.kind == "bool":
                form.addRow(editor)
            else:
                label = QtWidgets.QLabel(p.label, self)
                label.setToolTip(tip or p.key)
                label.setBuddy(editor)
                form.addRow(label, editor)
        return form

    def _make_editor(self, p: Param) -> QtWidgets.QWidget:
        kind = p.kind
        if kind == "int":
            w = QtWidgets.QSpinBox(self)
            lo = _INT_MIN if p.minimum is None else int(max(_INT_MIN, math.ceil(p.minimum)))
            hi = _INT_MAX if p.maximum is None else int(min(_INT_MAX, math.floor(p.maximum)))
            w.setRange(lo, max(lo, hi))
            if p.step:
                w.setSingleStep(max(1, int(round(p.step))))
            elif hi - lo > 1000:
                w.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
            w.setValue(int(coerce_param(p, p.default)))
            w.valueChanged.connect(lambda _v, k=p.key: self._on_edited(k))
        elif kind == "float":
            w = QtWidgets.QDoubleSpinBox(self)
            w.setDecimals(_decimals_for(p))
            lo = -_FLOAT_LIMIT if p.minimum is None else float(p.minimum)
            hi = _FLOAT_LIMIT if p.maximum is None else float(p.maximum)
            w.setRange(lo, max(lo, hi))
            if p.step:
                w.setSingleStep(float(p.step))
            else:
                w.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
            w.setValue(float(coerce_param(p, p.default)))
            w.valueChanged.connect(lambda _v, k=p.key: self._on_edited(k))
        elif kind == "bool":
            w = QtWidgets.QCheckBox(p.label, self)
            w.setChecked(bool(p.default))
            w.toggled.connect(lambda _v, k=p.key: self._on_edited(k))
        elif kind == "choice":
            w = QtWidgets.QComboBox(self)
            for value, label in (p.choices or []):
                w.addItem(str(label), value)
            idx = self._choice_index(w, p.default)
            if idx >= 0:
                w.setCurrentIndex(idx)
            w.currentIndexChanged.connect(lambda _i, k=p.key: self._on_edited(k))
        else:
            w = QtWidgets.QLineEdit(self)
            w.setText("" if p.default is None else str(p.default))
            w.editingFinished.connect(lambda k=p.key: self._on_text_edited(k))
            w.setProperty("_last_text", w.text())
        if kind in ("int", "float", "choice"):
            w.setMinimumWidth(60)
            w.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        if kind == "choice":
            w.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(8)
        return w

    @staticmethod
    def _choice_index(combo: QtWidgets.QComboBox, value) -> int:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                return i
        return -1

    # ── values ───────────────────────────────────────────────────────────────
    @property
    def method(self) -> ApproxMethod:
        return self._method

    def params(self) -> list[Param]:
        return list(self._params)

    def editor(self, key: str) -> QtWidgets.QWidget | None:
        return self._editors.get(key)

    def _read(self, key: str):
        p, w = self._by_key[key], self._editors[key]
        if p.kind == "int":
            return int(w.value())
        if p.kind == "float":
            return float(w.value())
        if p.kind == "bool":
            return bool(w.isChecked())
        if p.kind == "choice":
            data = w.currentData()
            return p.default if data is None and w.currentIndex() < 0 else data
        return str(w.text())

    def _write(self, key: str, value) -> bool:
        """Set one editor without emitting; returns True if the value changed."""
        p, w = self._by_key[key], self._editors[key]
        value = coerce_param(p, value)
        before = self._read(key)
        blocker = QtCore.QSignalBlocker(w)
        try:
            if p.kind == "int":
                w.setValue(int(value))
            elif p.kind == "float":
                w.setValue(float(value))
            elif p.kind == "bool":
                w.setChecked(bool(value))
            elif p.kind == "choice":
                idx = self._choice_index(w, value)
                if idx >= 0:
                    w.setCurrentIndex(idx)
            else:
                w.setText(str(value))
                w.setProperty("_last_text", w.text())
        finally:
            del blocker
        return self._read(key) != before

    def values(self) -> dict:
        """Current values of all parameters (``{key: value}``)."""
        return {p.key: self._read(p.key) for p in self._params}

    def set_values(self, values: dict) -> None:
        """Set several values; unknown keys are ignored, values are coerced.

        Dependent updates (``param_updates``) are *not* applied: the given dict
        is taken as a complete, consistent state (e.g. restored settings).
        Emits :attr:`changed` once if anything changed.
        """
        if not isinstance(values, dict):
            return
        changed = False
        self._applying = True
        try:
            for key, value in values.items():
                if key in self._by_key:
                    changed |= self._write(key, value)
        finally:
            self._applying = False
        if changed:
            self.changed.emit()

    def reset_defaults(self) -> None:
        self.set_values(type(self._method).default_params())

    # ── edits ────────────────────────────────────────────────────────────────
    def _on_text_edited(self, key: str) -> None:
        w = self._editors[key]
        if w.text() == w.property("_last_text"):
            return
        w.setProperty("_last_text", w.text())
        self._on_edited(key)

    def _on_edited(self, key: str) -> None:
        if self._applying:
            return
        self._applying = True
        try:
            try:
                updates = self._method.param_updates(key, self.values()) or {}
            except Exception:  # a buggy method must not break the panel
                import traceback
                traceback.print_exc()
                updates = {}
            for k, v in updates.items():
                if k in self._by_key and k != key:
                    self._write(k, v)
        finally:
            self._applying = False
        self.changed.emit()

    # ── misc ─────────────────────────────────────────────────────────────────
    def advanced_expanded(self) -> bool:
        return bool(self.advanced_section and self.advanced_section.is_expanded())

    def set_advanced_expanded(self, expanded: bool) -> None:
        if self.advanced_section is not None:
            self.advanced_section.set_expanded(bool(expanded))
