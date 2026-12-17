"""Detail-zone preview: see the zones before the fit and switch single zones off.

``compute_preview`` runs the same detection and budget split as the next
full-object fit (``detail_zone_stage.detect_window_zones`` /
``allocate_window_zones``) without fitting anything.  Mirror pairs are one
row, as they are fitted once.

The user's choice is kept on the window as ``_detail_zone_excluded``: the
core-box centres of the switched-off zones.  ``plan_full_fit`` drops every
zone whose core box contains one of them, so the choice survives a new
detection with other thresholds; it is cleared when another mesh is loaded.

``ZonePreviewPanel`` is the list in the fit panel; the viewport shows the
core boxes and the faces inside them in the row's colour (grey = off or left
to the main fit, white = selected row).
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import detail_zone_stage as stage
import detail_zones as dz

PALETTE = [(0.98, 0.55, 0.20), (0.25, 0.80, 0.45), (0.95, 0.35, 0.65), (0.30, 0.65, 1.00),
           (0.95, 0.85, 0.25), (0.65, 0.45, 1.00), (0.20, 0.85, 0.85), (1.00, 0.45, 0.40)]
OFF_RGB = (0.55, 0.55, 0.58)
SELECTED_RGB = (1.0, 1.0, 1.0)


@dataclass
class PreviewGroup:
    """One row: a zone and the zones mirrored from it."""

    zones: list
    label: str
    enabled: bool = True
    reserve: int = 0                 # primitives per zone of the group; 0 = left to the main fit
    area_share: float = 0.0          # of the whole surface, all zones of the group
    diameter_share: float = 0.0      # median feature diameter / mesh height
    color: tuple = (1.0, 1.0, 1.0)
    core_ratio: float = 0.0          # largest core thickness ratio of the group
    thick: bool = False              # left to the main fit: the core cuts through a thicker body

    @property
    def keys(self) -> list:
        return [0.5 * (np.asarray(z.core_lo, np.float32) + np.asarray(z.core_hi, np.float32))
                for z in self.zones]

    @property
    def fitted(self) -> bool:
        return self.enabled and not self.thick and self.reserve > 0

    def status(self, min_useful: int) -> str:
        if not self.enabled:
            return "off: the main fit covers it"
        if self.thick:
            return f"left to the main fit (cuts through a {self.core_ratio:.0f}x thicker body)"
        if self.reserve <= 0:
            return f"left to the main fit (share below {min_useful} SQ)"
        count = len(self.zones)
        return f"{self.reserve} SQ" + (f" × {count}" if count > 1 else "")


@dataclass
class ZonePreview:
    groups: list = field(default_factory=list)
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    main_num: int = 0
    main_max: int = 0
    total_max: int = 0
    min_useful: int = 0
    message: str = ""


# ── labels ────────────────────────────────────────────────────────────────

def _pretty_bone(name: str) -> str:
    name = name.split(":")[-1].split("|")[-1]
    name = re.sub(r"^mixamorig\d*", "", name)
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ").split()
    return " ".join(w.lower() if i else w for i, w in enumerate(words)) or "Zone"


def _rig_labels(window, vertex_count: int):
    """Dominant bone name per vertex of the displayed mesh, or None without a rig."""
    panel = getattr(window, "_rig_panel", None)
    rig = getattr(panel, "rigged_mesh", None) if panel is not None else None
    if rig is None:
        return None
    joints = np.asarray(getattr(rig, "skin_joints", None))
    weights = np.asarray(getattr(rig, "skin_weights", None))
    if joints.ndim != 2 or len(joints) != vertex_count or weights.shape != joints.shape:
        return None
    dominant = joints[np.arange(len(joints)), np.argmax(weights, axis=1)]
    names = [b.name for b in rig.skeleton.bones]
    return dominant, names


def zone_label(zone, labels, number: int) -> str:
    if labels is None:
        return f"Zone {number}"
    dominant, names = labels
    counts = Counter(int(b) for b in dominant[np.asarray(zone.vertex_indices, np.int64)])
    if not counts:
        return f"Zone {number}"
    return _pretty_bone(names[counts.most_common(1)[0][0]])


def group_label(zones, labels, number: int) -> str:
    parts = [zone_label(z, labels, number) for z in zones]
    if len(parts) == 2:
        a, b = (re.sub(r"^(Left|Right|L|R)\s*", "", p, flags=re.I) for p in parts)
        if a and a == b and parts[0] != parts[1]:
            return f"{a[0].upper()}{a[1:]} (left + right)"
    return " + ".join(dict.fromkeys(parts))


# ── preview ───────────────────────────────────────────────────────────────

def compute_preview(window, num: int, max_count: int) -> ZonePreview:
    """Zones and budget the next full-object fit would use (nothing is fitted)."""
    settings = getattr(window, "_settings", {}) or {}
    min_useful = int(stage._setting(settings, "detail_zone_min_primitives",
                                    stage.DEFAULT_MIN_PRIMITIVES))
    found, reason = stage.detect_window_zones(window)
    if found is None:
        return ZonePreview(message=f"No preview: {reason}.", total_max=int(max_count),
                           min_useful=min_useful)
    preview = ZonePreview(vertices=found.vertices, faces=found.faces, total_max=int(max_count),
                          min_useful=min_useful, main_num=int(num), main_max=int(max_count))
    if not found.zones:
        preview.message = "No region of this mesh is thin enough for a detail zone."
        return preview
    labels = _rig_labels(window, len(found.vertices))
    height = float(np.ptp(found.vertices[:, 1])) or 1.0
    area = float(dz.vertex_areas(found.vertices, found.faces).sum()) or 1.0
    excluded = stage.excluded_zone_points(window, found.vertices)
    for k, group in enumerate(dz.zone_groups(found.zones)):
        preview.groups.append(PreviewGroup(
            zones=group, label=group_label(group, labels, k + 1),
            enabled=not any(dz.zone_matches(z, excluded) for z in group),
            area_share=float(sum(z.area for z in group)) / area,
            diameter_share=float(group[0].median_diameter) / height,
            color=PALETTE[k % len(PALETTE)],
            core_ratio=max(float(z.core_ratio) for z in group)))
    limit = stage.max_core_ratio(window)
    for g in preview.groups:
        g.thick = bool(limit > 0.0 and g.core_ratio > limit)
    # Budget split with the switched-off zones dropped, as plan_full_fit does it.
    active = [z for g in preview.groups if g.enabled and not g.thick for z in g.zones]
    if active:
        order = {id(z): i for i, z in enumerate(found.zones)}
        active.sort(key=lambda z: order[id(z)])
        copies = copy.deepcopy(active)
        for i, z in enumerate(copies):        # re-index like drop_zones
            z.index = i
        remap = {active[i].index: i for i in range(len(active))}
        for z, original in zip(copies, active):
            z.mirror_of = remap.get(original.mirror_of) if original.mirror_of is not None else None
        plan = stage.allocate_window_zones(window, found, copies, num, max_count)
        reserve = {id(original): int(z.reserve) for z, original in zip(copies, active)}
        for g in preview.groups:
            if g.enabled and not g.thick:
                g.reserve = max(reserve.get(id(z), 0) for z in g.zones)
        preview.main_num, preview.main_max = int(plan.global_num), int(plan.global_max)
    fitted = sum(g.reserve * len(g.zones) for g in preview.groups if g.fitted)
    preview.message = (f"{sum(g.fitted for g in preview.groups)} of {len(preview.groups)} zone(s) "
                       f"fitted with {fitted} SQ; main fit {preview.main_num}/{preview.main_max} SQ.")
    return preview


def overlay(preview: ZonePreview, selected: int | None):
    """Viewport overlay: ``(boxes, mesh)`` for ``SceneViewer3D.show_detail_zones``.

    ``boxes``: [(lo, hi, rgba, width)]; ``mesh``: (vertices, faces, face_rgba)
    of the faces inside each core box, or None.
    """
    boxes, faces, colors = [], [], []
    if preview.vertices is None:
        return boxes, None
    for k, group in enumerate(preview.groups):
        rgb = SELECTED_RGB if k == selected else (group.color if group.fitted else OFF_RGB)
        width = 3.0 if k == selected else 1.5
        alpha = 0.95 if (group.fitted or k == selected) else 0.55
        for zone in group.zones:
            boxes.append((zone.core_lo, zone.core_hi, (*rgb, alpha), width))
            idx = dz.face_indices_in_box(preview.vertices, preview.faces, zone.core_lo, zone.core_hi)
            faces.append(preview.faces[idx])
            colors.append(np.tile(np.asarray((*rgb, 0.55), np.float32), (len(idx), 1)))
    if not faces or not sum(len(f) for f in faces):
        return boxes, None
    return boxes, (preview.vertices, np.concatenate(faces).astype(np.int32),
                   np.concatenate(colors).astype(np.float32))


# ── panel ─────────────────────────────────────────────────────────────────

class ZonePreviewPanel(QtWidgets.QWidget):
    """'Preview zones' toggle + checkable zone list (fit panel).

    ``compute()`` returns a :class:`ZonePreview`; ``get_excluded(vertices)``
    / ``set_excluded(points, vertices)`` hold the switched-off zone keys on
    the window; ``show(boxes, mesh)`` / ``clear()`` draw and remove the
    viewport overlay.
    """

    excludedChanged = QtCore.Signal()

    def __init__(self, compute, get_excluded, set_excluded, show, clear, parent=None):
        super().__init__(parent)
        self._compute = compute
        self._get_excluded = get_excluded
        self._set_excluded = set_excluded
        self._show = show
        self._clear = clear
        self._preview: ZonePreview | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 0, 0, 0)
        layout.setSpacing(4)
        self.button = QtWidgets.QPushButton("Preview zones")
        self.button.setCheckable(True)
        self.button.setToolTip(
            "Show the detail zones the next fit will use, before fitting.\n"
            "Untick a zone to leave it to the main fit; select a row to highlight it.")
        self.button.toggled.connect(self._on_toggled)
        layout.addWidget(self.button)
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.list.setUniformItemSizes(True)
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.currentRowChanged.connect(lambda _row: self._draw())
        layout.addWidget(self.list)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("font-size: 11px; color: gray;")
        layout.addWidget(self.info)
        self.reset = QtWidgets.QPushButton("Switch all zones on")
        self.reset.clicked.connect(self._on_reset)
        layout.addWidget(self.reset)
        self._set_body_visible(False)

    @property
    def active(self) -> bool:
        return self.button.isChecked()

    def _set_body_visible(self, on: bool) -> None:
        for w in (self.list, self.info, self.reset):
            w.setVisible(on)

    def _on_toggled(self, on: bool) -> None:
        self._set_body_visible(on)
        if on:
            self.refresh()
        else:
            self._clear()

    def refresh(self) -> None:
        """Detect again (settings, budget or mesh changed) and redraw."""
        if not self.active:
            return
        try:
            self._preview = self._compute()
        except Exception as exc:        # a preview must never break the window
            self._preview = ZonePreview(message=f"No preview: {exc}")
        self._fill()
        self._draw()

    def invalidate(self) -> None:
        """The mesh changed: drop the overlay until the next refresh."""
        self._preview = None
        self.list.clear()
        self.info.setText("")
        self._clear()

    def _fill(self) -> None:
        row = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        preview = self._preview
        for group in (preview.groups if preview else []):
            item = QtWidgets.QListWidgetItem(
                f"{group.label} — {group.status(preview.min_useful)}")
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if group.enabled else QtCore.Qt.Unchecked)
            rgb = group.color if group.fitted else OFF_RGB
            pix = QtGui.QPixmap(12, 12)
            pix.fill(QtGui.QColor.fromRgbF(*rgb))
            item.setIcon(QtGui.QIcon(pix))
            item.setToolTip(
                f"{100 * group.area_share:.2f} % of the surface, median thickness "
                f"{100 * group.diameter_share:.2f} % of the height, core thickness "
                f"{group.core_ratio:.1f}x the features (limit: Settings → Zone max. core thickness)"
                + (f"; {len(group.zones)} mirrored zones fitted once" if len(group.zones) > 1 else ""))
            self.list.addItem(item)
        if 0 <= row < self.list.count():
            self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        rows = self.list.count()
        self.list.setFixedHeight(min(8, max(rows, 1)) * 20 + 6)
        self.info.setText(preview.message if preview else "")
        self.reset.setEnabled(bool(self._get_excluded(self._vertices())))

    def _draw(self) -> None:
        if not self.active or self._preview is None:
            self._clear()
            return
        row = self.list.currentRow()
        boxes, mesh = overlay(self._preview, row if row >= 0 else None)
        self._show(boxes, mesh)

    def _on_item_changed(self, item) -> None:
        preview = self._preview
        row = self.list.row(item)
        if preview is None or not 0 <= row < len(preview.groups):
            return
        group = preview.groups[row]
        on = item.checkState() == QtCore.Qt.Checked
        excluded = [p for p in self._get_excluded(preview.vertices)
                    if not any(dz.zone_matches(z, [p]) for z in group.zones)]
        if not on:
            excluded += group.keys
        self._set_excluded(excluded, preview.vertices)
        self.excludedChanged.emit()
        QtCore.QTimer.singleShot(0, self.refresh)    # budgets change with the selection

    def _vertices(self):
        return self._preview.vertices if self._preview is not None else None

    def _on_reset(self) -> None:
        self._set_excluded([], self._vertices())
        self.excludedChanged.emit()
        self.refresh()
