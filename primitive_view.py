"""Click selection of displayed primitives.

``pick_primitive`` casts the click ray against exactly the surfaces the
vertex shader draws (``primitive_gpu.surface_reference`` on the shared unit
icosphere), so superquadrics, bends and capsules are picked where they appear
on screen.  ``PrimitiveSelectionOverlay`` paints the selection outline (the
silhouette edges of the selected surface) and the assigned bone above every
render mode; ``PrimitiveInfoPanel`` lists the selected primitive's data.
"""

from __future__ import annotations

import html
import math
from typing import Callable, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import primitive_gpu
from primitive_gpu import CENTER, INSTANCE_FLOATS, RADII, ROTATION
import theme


OUTLINE_COLOR = "#ff9f1a"       # selection orange
BONE_COLOR = "#2fd3ff"          # assigned bone (cyan)
_PICK_CHUNK = 64                # primitives intersected per vectorised batch


# ── geometry ─────────────────────────────────────────────────────────────────

def edge_faces(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges (E, 2) of a closed triangle mesh and their two faces (E, 2)."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(len(faces)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    if len(key) % 2 or not np.array_equal(key[0::2], key[1::2]):
        raise ValueError("faces must form a closed two-manifold")
    return key[0::2], np.stack([owner[0::2], owner[1::2]], axis=1)


def view_projection(view) -> Optional[np.ndarray]:
    """Row-major world → clip matrix of a ``GLViewWidget`` (logical pixels)."""
    viewport = view.getViewport()
    if viewport[2] <= 0 or viewport[3] <= 0:
        return None
    transform = view.projectionMatrix(viewport, viewport) * view.viewMatrix()
    # QMatrix4x4.data() is column-major; NumPy uses row-major.
    return np.asarray(transform.data(), dtype=np.float64).reshape(4, 4).T


def project_points(points: np.ndarray, matrix: np.ndarray, width: float,
                   height: float) -> tuple[np.ndarray, np.ndarray]:
    """Project to Qt pixels; unlike joint projection, off-screen points stay
    valid (QPainter clips them) and only points behind the camera are dropped."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    clip = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    front = np.all(np.isfinite(clip), axis=1) & (clip[:, 3] > 1e-9)
    w = np.where(front, clip[:, 3], 1.0)
    ndc = clip[:, :2] / w[:, None]
    pixels = np.column_stack(((ndc[:, 0] + 1.0) * width * 0.5,
                              (1.0 - ndc[:, 1]) * height * 0.5))
    return pixels, front


def pixel_ray(matrix: np.ndarray, x: float, y: float, width: float,
              height: float) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """World-space ray (origin on the near plane, unit direction) through a pixel."""
    try:
        inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    nx = 2.0 * float(x) / max(float(width), 1.0) - 1.0
    ny = 1.0 - 2.0 * float(y) / max(float(height), 1.0)
    ends = np.array([[nx, ny, -1.0, 1.0], [nx, ny, 1.0, 1.0]]) @ inverse.T
    if not np.all(np.isfinite(ends)) or np.any(np.abs(ends[:, 3]) < 1e-12):
        return None
    ends = ends[:, :3] / ends[:, 3:4]
    direction = ends[1] - ends[0]
    length = float(np.linalg.norm(direction))
    if not np.isfinite(length) or length < 1e-12:
        return None
    return ends[0], direction / length


def bounding_radii(instances: np.ndarray, capsule: bool = False) -> np.ndarray:
    """Conservative bounding-sphere radius per instance around its centre."""
    inst = np.asarray(instances, dtype=np.float64).reshape(-1, INSTANCE_FLOATS)
    radii = np.abs(inst[:, RADII])
    if capsule:
        return radii[:, 0] + radii[:, 2]
    # |p| <= |radii| for every superquadric exponent in (0, 2]; the bend moves
    # x, y by at most |k| z^2 / 2 with |z| <= r_z.
    bend = np.linalg.norm(inst[:, 12:14], axis=1)
    return np.linalg.norm(radii, axis=1) * 1.001 + 0.5 * bend * radii[:, 2] ** 2


def ray_triangle_distances(origin: np.ndarray, direction: np.ndarray,
                           triangles: np.ndarray) -> np.ndarray:
    """Möller–Trumbore along a ray; ``inf`` where a triangle (…, 3, 3) is missed."""
    tri = np.asarray(triangles, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    v0 = tri[..., 0, :]
    e1 = tri[..., 1, :] - v0
    e2 = tri[..., 2, :] - v0
    p = np.cross(d, e2)
    det = np.sum(e1 * p, axis=-1)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = np.sum(s * p, axis=-1) * inv
    q = np.cross(s, e1)
    v = np.sum(d * q, axis=-1) * inv
    t = np.sum(e2 * q, axis=-1) * inv
    hit = ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.0)
    return np.where(hit, t, np.inf)


def pick_primitive(origin: np.ndarray, direction: np.ndarray, instances: np.ndarray,
                   directions: np.ndarray, faces: np.ndarray,
                   capsule: bool = False) -> Optional[tuple[int, float]]:
    """Nearest primitive hit by the ray as ``(index, distance)``, or ``None``."""
    inst = np.asarray(instances, dtype=np.float32).reshape(-1, INSTANCE_FLOATS)
    if not len(inst):
        return None
    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    radius = bounding_radii(inst, capsule)
    relative = inst[:, CENTER].astype(np.float64) - origin
    along = relative @ direction
    miss = np.einsum("ij,ij->i", relative, relative) - along * along
    finite = np.all(np.isfinite(inst[:, :14]), axis=1)
    candidates = np.flatnonzero(finite & (miss <= radius * radius) & (along + radius >= 0.0))
    if not len(candidates):
        return None
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    best, best_t = None, np.inf
    # Nearest bounding spheres first, so later batches rarely need checking.
    candidates = candidates[np.argsort(along[candidates] - radius[candidates])]
    for start in range(0, len(candidates), _PICK_CHUNK):
        chunk = candidates[start:start + _PICK_CHUNK]
        if along[chunk[0]] - radius[chunk[0]] > best_t:
            break
        points, _normals = primitive_gpu.surface_reference(directions, inst[chunk], capsule)
        distances = ray_triangle_distances(origin, direction, points[:, faces]).min(axis=1)
        k = int(np.argmin(distances))
        if distances[k] < best_t:
            best, best_t = int(chunk[k]), float(distances[k])
    return None if best is None else (best, best_t)


def silhouette_edges(pixels: np.ndarray, front: np.ndarray, faces: np.ndarray,
                     edges: np.ndarray, adjacent: np.ndarray) -> np.ndarray:
    """Screen-space contour (S, 2, 2): edges whose two faces face opposite ways."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    a, b, c = (pixels[faces[:, i]] for i in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    facing = area > 0.0
    contour = facing[adjacent[:, 0]] != facing[adjacent[:, 1]]
    contour &= front[edges[:, 0]] & front[edges[:, 1]]
    return pixels[edges[contour]]


def primitive_volume(radii, eps=None, capsule: bool = False) -> float:
    """Volume of one primitive (bending is volume preserving)."""
    r = np.abs(np.asarray(radii, dtype=np.float64).reshape(3))
    if capsule:
        return math.pi * r[0] ** 2 * (2.0 * r[2] + 4.0 / 3.0 * r[0])
    e1, e2 = (1.0, 1.0) if eps is None else (float(eps[0]), float(eps[1]))
    if not (e1 > 0 and e2 > 0):
        return float("nan")

    def beta(x, y):
        return math.exp(math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y))

    # Superquadric volume (Jaklič et al.); e1 = e2 = 1 gives 4/3 pi abc.
    return float(2.0 * r.prod() * e1 * e2 * beta(e1 / 2.0 + 1.0, e1) * beta(e2 / 2.0, e2 / 2.0))


# ── selection overlay ────────────────────────────────────────────────────────

class PrimitiveSelectionOverlay(QtWidgets.QWidget):
    """Mouse-transparent layer: click picking, selection outline and bone.

    A left click (press and release without dragging) selects the primitive
    under the cursor; clicking empty space or pressing Esc clears it.  A drag
    still orbits the camera.  ``click_blocker`` lets other overlays (joints)
    claim a click first.
    """

    selectionChanged = QtCore.Signal(int)       # -1 when cleared

    def __init__(self, view, directions: np.ndarray, faces: np.ndarray):
        super().__init__()
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self._view = view
        self._directions = np.ascontiguousarray(directions, dtype=np.float32)
        self._faces = np.ascontiguousarray(faces, dtype=np.int64).reshape(-1, 3)
        self._edges, self._adjacent = edge_faces(self._faces)
        self.instances = np.zeros((0, INSTANCE_FLOATS), dtype=np.float32)
        self.capsule = False
        self.selected: Optional[int] = None
        self.pick_enabled = True
        self.click_blocker: Optional[Callable[[QtCore.QPointF], bool]] = None
        # Assigned bone drawn with the outline: joint, child joints, label.
        self._bone_joint: Optional[np.ndarray] = None
        self._bone_children = np.empty((0, 3), dtype=np.float64)
        self._bone_label = ""
        self._press: Optional[QtCore.QPointF] = None
        self._press_blocked = False
        self._dragged = False
        self._signature = None
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._camera_changed)
        view.installEventFilter(self)

    # ── state ──
    def set_population(self, instances: np.ndarray, capsule: bool = False) -> None:
        """Replace the pickable population; a changed count drops the selection
        (indices no longer name the same primitives)."""
        instances = np.ascontiguousarray(instances, dtype=np.float32).reshape(-1, INSTANCE_FLOATS)
        changed_count = len(instances) != len(self.instances)
        self.instances = instances
        self.capsule = bool(capsule)
        if self.selected is not None and (changed_count or self.selected >= len(instances)):
            self.clear_selection()
        elif self.selected is not None:
            self.update()

    def set_pick_enabled(self, enabled: bool) -> None:
        self.pick_enabled = bool(enabled)
        if not self.pick_enabled:
            self.clear_selection()

    def set_bone(self, joint=None, children=None, label: str = "") -> None:
        self._bone_joint = None if joint is None else np.asarray(joint, dtype=np.float64).reshape(3)
        self._bone_children = (np.empty((0, 3)) if children is None
                               else np.asarray(children, dtype=np.float64).reshape(-1, 3))
        self._bone_label = str(label or "")
        self.update()

    def select(self, index: int) -> None:
        index = int(index)
        if not 0 <= index < len(self.instances):
            return
        self.selected = index
        self._signature = None
        self._timer.start()
        self.update()
        self.selectionChanged.emit(index)

    def clear_selection(self) -> None:
        if self.selected is None:
            return
        self.selected = None
        self._timer.stop()
        self.set_bone(None)
        self.selectionChanged.emit(-1)

    # ── picking ──
    def pick(self, position: QtCore.QPointF) -> Optional[int]:
        if not self.pick_enabled or not len(self.instances):
            return None
        matrix = view_projection(self._view)
        if matrix is None:
            return None
        ray = pixel_ray(matrix, position.x(), position.y(),
                        self._view.width(), self._view.height())
        if ray is None:
            return None
        hit = pick_primitive(ray[0], ray[1], self.instances, self._directions,
                             self._faces, self.capsule)
        return None if hit is None else hit[0]

    def eventFilter(self, obj, event):
        if obj is not self._view:
            return False
        kind = event.type()
        if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick):
            if event.button() == QtCore.Qt.LeftButton:
                self._press = event.position()
                self._dragged = False
                blocker = self.click_blocker
                self._press_blocked = bool(blocker is not None and blocker(self._press))
        elif kind == QtCore.QEvent.MouseMove:
            if self._press is not None and event.buttons() & QtCore.Qt.LeftButton:
                self._dragged |= ((event.position() - self._press).manhattanLength()
                                  >= QtWidgets.QApplication.startDragDistance())
        elif kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
            press, self._press = self._press, None
            if press is not None and not self._press_blocked and not self._dragged and (
                    (event.position() - press).manhattanLength()
                    < QtWidgets.QApplication.startDragDistance()):
                if self.pick_enabled:
                    index = self.pick(event.position())
                    if index is None:
                        self.clear_selection()
                    else:
                        self.select(index)
        elif kind == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape:
            # Not consumed: an open joint editor releases on the same key.
            self.clear_selection()
        return False

    def _camera_changed(self):
        matrix = view_projection(self._view)
        if matrix is None:
            return
        signature = (self._view.width(), self._view.height(), matrix.tobytes())
        if signature != self._signature:
            self._signature = signature
            self.update()

    # ── painting ──
    def outline_segments(self, matrix=None) -> np.ndarray:
        """Screen segments (S, 2, 2) of the selected primitive's outline."""
        if self.selected is None or self.selected >= len(self.instances):
            return np.empty((0, 2, 2))
        matrix = view_projection(self._view) if matrix is None else matrix
        if matrix is None:
            return np.empty((0, 2, 2))
        points, _normals = primitive_gpu.surface_reference(
            self._directions, self.instances[self.selected:self.selected + 1], self.capsule)
        pixels, front = project_points(points[0], matrix, self._view.width(), self._view.height())
        return silhouette_edges(pixels, front, self._faces, self._edges, self._adjacent)

    @staticmethod
    def _lines(segments) -> list:
        return [QtCore.QLineF(float(a[0]), float(a[1]), float(b[0]), float(b[1]))
                for a, b in segments]

    def _stroke(self, painter, lines, color, width, halo=True, style=QtCore.Qt.SolidLine):
        if not lines:
            return
        if halo:
            pen = QtGui.QPen(QtGui.QColor(10, 12, 18, 170), width + 2.6)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            pen.setJoinStyle(QtCore.Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLines(lines)
        pen = QtGui.QPen(QtGui.QColor(color), width, style)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawLines(lines)

    def paintEvent(self, event):
        if self.selected is None or self.selected >= len(self.instances):
            return
        matrix = view_projection(self._view)
        if matrix is None:
            return
        width, height = self._view.width(), self._view.height()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        center = self.instances[self.selected, CENTER].astype(np.float64)

        if self._bone_joint is not None:
            anchors = np.vstack([self._bone_joint, center, self._bone_children])
            pixels, front = project_points(anchors, matrix, width, height)
            joint_px, center_px, child_px = pixels[0], pixels[1], pixels[2:]
            if front[0]:
                bone = [(joint_px, p) for p, ok in zip(child_px, front[2:]) if ok]
                self._stroke(painter, self._lines(bone), BONE_COLOR, 3.0)
                if front[1]:
                    self._stroke(painter, self._lines([(center_px, joint_px)]), BONE_COLOR,
                                 1.3, halo=False, style=QtCore.Qt.DashLine)

        self._stroke(painter, self._lines(self.outline_segments(matrix)), OUTLINE_COLOR, 2.2)

        center_px, center_front = project_points(center[None], matrix, width, height)
        if center_front[0]:
            point = QtCore.QPointF(*map(float, center_px[0]))
            painter.setPen(QtGui.QPen(QtGui.QColor(10, 12, 18, 200), 1.2))
            painter.setBrush(QtGui.QColor(OUTLINE_COLOR))
            painter.drawEllipse(point, 3.0, 3.0)

        if self._bone_joint is not None:
            joint_px, joint_front = project_points(self._bone_joint[None], matrix, width, height)
            if joint_front[0]:
                point = QtCore.QPointF(*map(float, joint_px[0]))
                painter.setPen(QtGui.QPen(QtGui.QColor("#f9fafc"), 1.5))
                painter.setBrush(QtGui.QColor(BONE_COLOR))
                painter.drawEllipse(point, 6.0, 6.0)
                if self._bone_label:
                    self._draw_label(painter, self._bone_label, point, width, height)
        painter.end()

    @staticmethod
    def _draw_label(painter, label, point, width, height):
        metrics = QtGui.QFontMetrics(painter.font())
        label = metrics.elidedText(label, QtCore.Qt.ElideMiddle, 220)
        box = metrics.boundingRect(label)
        x = np.clip(point.x() + 12, 4, max(4, width - box.width() - 16))
        y = np.clip(point.y() + 8, 4, max(4, height - box.height() - 8))
        rect = QtCore.QRectF(float(x), float(y), box.width() + 12, box.height() + 6)
        painter.setPen(QtGui.QPen(QtGui.QColor(BONE_COLOR), 1.0))
        painter.setBrush(QtGui.QColor(24, 27, 35, 225))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QtGui.QColor("#f9fafc"))
        painter.drawText(rect, QtCore.Qt.AlignCenter, label)


# ── info panel ───────────────────────────────────────────────────────────────

class PrimitiveInfoPanel(QtWidgets.QFrame):
    """Floating read-only summary of the selected primitive."""

    closed = QtCore.Signal()
    WIDTH = 300

    def __init__(self):
        super().__init__()
        self.setObjectName("PrimitiveInfo")
        self.setFixedWidth(self.WIDTH)
        # Clicks on the panel must never reach the viewport (picking/orbit).
        self.setAttribute(QtCore.Qt.WA_NoMousePropagation, True)
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(10, 7, 8, 9)
        layout.setHorizontalSpacing(4)
        layout.setVerticalSpacing(4)
        self._title = QtWidgets.QLabel()
        self._title.setObjectName("PrimitiveInfoTitle")
        self._title.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self._title, 0, 0)
        close = QtWidgets.QToolButton()
        close.setText("×")
        close.setToolTip("Clear the primitive selection (Esc)")
        close.setAutoRaise(True)
        close.clicked.connect(self.closed)
        layout.addWidget(close, 0, 1, alignment=QtCore.Qt.AlignRight)
        self._body = QtWidgets.QLabel()
        self._body.setTextFormat(QtCore.Qt.RichText)
        self._body.setWordWrap(True)
        self._body.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self._body, 1, 0, 1, 2)
        layout.setColumnStretch(0, 1)
        self._sections: list = []
        self.apply_theme()

    def sizeHint(self):
        layout = self.layout()
        height = (layout.heightForWidth(self.WIDTH) if layout.hasHeightForWidth()
                  else layout.sizeHint().height())
        return QtCore.QSize(self.WIDTH, max(int(height), 40))

    def apply_theme(self) -> None:
        dark = theme.is_dark_mode()
        bg = "rgba(20,22,30,235)" if dark else "rgba(245,247,250,245)"
        self._text = "#dde2ee" if dark else "#1a1e28"
        self._muted = "#8c95aa" if dark else "#5d6576"
        self.setStyleSheet(
            "QFrame#PrimitiveInfo {"
            f"background: {bg}; border: 1px solid {OUTLINE_COLOR}; border-radius: 6px; }}"
            f"QLabel, QToolButton {{ color: {self._text}; background: transparent;"
            " border: none; font-size: 11px; }"
            "QLabel#PrimitiveInfoTitle { font-weight: bold; }"
        )
        if self._sections:
            self.set_content(self._title.text(), self._sections)

    def set_content(self, title: str, sections: list) -> None:
        """``sections``: ``[(heading, [(label, value), …]), …]`` (plain text)."""
        self._sections = list(sections)
        self._title.setText(title)
        parts = ["<table cellspacing='0' cellpadding='1' width='100%'>"]
        for heading, rows in self._sections:
            if not rows:
                continue
            parts.append(
                f"<tr><td colspan='2' style='padding-top:5px; color:{OUTLINE_COLOR};"
                f" font-weight:bold;'>{html.escape(heading)}</td></tr>")
            for label, value in rows:
                parts.append(
                    f"<tr><td width='34%' style='color:{self._muted}; padding-right:6px;'>"
                    f"{html.escape(str(label))}</td>"
                    f"<td style='color:{self._text};'>{html.escape(str(value))}</td></tr>")
        parts.append("</table>")
        self._body.setText("".join(parts))
        self.updateGeometry()

    def section_rows(self) -> dict:
        """Current content as ``{heading: {label: value}}`` (tests, tooltips)."""
        return {heading: dict(rows) for heading, rows in self._sections}


# ── description ──────────────────────────────────────────────────────────────

def _fmt(value: float) -> str:
    value = float(value)
    if not np.isfinite(value):
        return "–"
    return f"{value:.4g}" if abs(value) >= 1e-3 or value == 0 else f"{value:.3e}"


def _vec(values) -> str:
    return ", ".join(_fmt(v) for v in np.asarray(values, dtype=np.float64).reshape(-1))


def primitive_kind(radii, eps=None, bend=None, capsule: bool = False) -> str:
    if capsule:
        return "Capsule"
    if bend is not None and np.any(np.abs(np.asarray(bend)) > 1e-6):
        return "Bent superquadric"
    if eps is not None:
        return "Superquadric"
    r = np.abs(np.asarray(radii, dtype=np.float64))
    if np.ptp(r) <= 1e-6 * max(float(r.max()), 1e-12):
        return "Sphere"
    return "Ellipsoid"


def describe_primitive(index: int, count: int, *, center, radii, rotation,
                       eps=None, bend=None, capsule: bool = False,
                       base_radii=None, metrics: Optional[dict] = None,
                       metric_labels: Optional[dict] = None,
                       bone: Optional[dict] = None,
                       joint_distance: Optional[float] = None,
                       nearest_joint: Optional[tuple[str, float]] = None) -> tuple[str, list]:
    """Title and ``[(heading, rows)]`` sections for the info panel.

    ``bone`` is the rig's description of the assignment (see
    ``SceneViewer3D.set_primitive_info_provider``); ``joint_distance`` is the
    world distance from the primitive centre to the assigned joint.
    """
    kind = primitive_kind(radii, eps, bend, capsule)
    title = f"{kind} #{index}  ·  {index + 1} of {count}"

    bone_rows = []
    if bone and bone.get("bone_name") is not None:
        bone_index = bone.get("bone_index")
        name = str(bone["bone_name"])
        bone_rows.append(("Bone", name if bone_index is None else f"{name}  (#{bone_index})"))
        if bone.get("parent_name"):
            bone_rows.append(("Parent", str(bone["parent_name"])))
        attachments = bone.get("attachments") or []
        if len(attachments) > 1 or (attachments and attachments[0][0] != name):
            bone_rows.append(("Weights", "  ·  ".join(
                f"{n} {100.0 * w:.0f} %" for n, w in attachments)))
        if bone.get("bone_primitive_count"):
            rank = bone.get("bone_primitive_rank")
            count_on_bone = int(bone["bone_primitive_count"])
            bone_rows.append(("Primitives", f"{count_on_bone} on this bone" if rank is None
                              else f"{rank + 1} of {count_on_bone} on this bone"))
        if joint_distance is not None:
            bone_rows.append(("Joint distance", _fmt(joint_distance)))
        if bone.get("local_center") is not None:
            bone_rows.append(("Local center", _vec(bone["local_center"])))
    else:
        note = (bone or {}).get("note") or "No rig loaded"
        bone_rows.append(("Bone", note))
        if nearest_joint is not None:
            bone_rows.append(("Nearest joint", f"{nearest_joint[0]}  ({_fmt(nearest_joint[1])})"))

    r = np.asarray(radii, dtype=np.float64).reshape(3)
    geometry = [("Center", _vec(center))]
    if capsule:
        geometry.append(("Radius", _fmt(r[0])))
        geometry.append(("Half length", _fmt(r[2])))
    else:
        geometry.append(("Semi-axes", _vec(r)))
        longest, shortest = float(np.max(np.abs(r))), float(np.min(np.abs(r)))
        if shortest > 0:
            geometry.append(("Aspect", f"{longest / shortest:.2f} : 1"))
    if eps is not None and not capsule:
        geometry.append(("Exponents ε", _vec(eps)))
    if bend is not None and not capsule and np.any(np.abs(np.asarray(bend)) > 1e-6):
        geometry.append(("Bend", _vec(bend)))
    volume = primitive_volume(r, eps, capsule)
    geometry.append(("Volume", _fmt(volume)))
    if base_radii is not None and not capsule:
        base = np.abs(np.asarray(base_radii, dtype=np.float64).reshape(3))
        if np.all(base > 0) and np.all(np.abs(r) > 0):
            change = float(np.prod(np.abs(r) / base)) - 1.0
            geometry.append(("Volume vs base", f"{100.0 * change:+.1f} %"))
    q = np.asarray(rotation, dtype=np.float64).reshape(4)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    geometry.append(("Rotation (xyzw)", _vec(q)))

    metric_rows = []
    labels = metric_labels or {}
    for key, values in (metrics or {}).items():
        values = np.asarray(values).reshape(-1)
        if len(values) == count and 0 <= index < count:
            metric_rows.append((labels.get(key, key.replace("_", " ").title()), _fmt(values[index])))

    sections = [("Bone", bone_rows), ("Geometry", geometry)]
    if metric_rows:
        sections.append(("Metrics", metric_rows))
    return title, sections
