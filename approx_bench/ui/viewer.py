"""3-D view used by the method columns and the error heat maps.

A thin ``pyqtgraph.opengl.GLViewWidget`` (the viewport library EllipSDF uses)
with named mesh layers, a text overlay, camera sync between views, an up-axis
switch (meshes are usually Y-up, pyqtgraph is Z-up) and file drag-and-drop.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.mesh import TriMesh

_SHADER = "approx_bench_lit"


def _ensure_shader() -> str:
    """Two-sided multi-light shader (same look as EllipSDF's lit viewport)."""
    from pyqtgraph.opengl.shaders import FragmentShader, ShaderProgram, VertexShader
    if _SHADER in ShaderProgram.names:
        return _SHADER
    ShaderProgram(_SHADER, [
        VertexShader("""
            uniform mat4 u_mvp;
            uniform mat3 u_normal;
            attribute vec4 a_position;
            attribute vec3 a_normal;
            attribute vec4 a_color;
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                v_normal = normalize(u_normal * a_normal);
                v_color = a_color;
                gl_Position = u_mvp * a_position;
            }
        """),
        FragmentShader("""
            #ifdef GL_ES
            precision mediump float;
            #endif
            varying vec4 v_color;
            varying vec3 v_normal;
            void main() {
                vec3 n = normalize(v_normal);
                vec3 V = vec3(0.0, 0.0, 1.0);
                vec3 nf = (dot(n, V) < 0.0) ? -n : n;
                vec3 l0 = normalize(vec3( 1.0, -1.0, -1.0));
                vec3 l1 = normalize(vec3(-1.0, -0.3,  0.6));
                vec3 l2 = normalize(vec3( 0.2,  1.0,  0.5));
                vec3 l3 = normalize(vec3( 0.0,  0.0,  1.0));
                float diff = abs(dot(n, l0)) * 0.55 + abs(dot(n, l1)) * 0.38
                           + abs(dot(n, l2)) * 0.34 + abs(dot(n, l3)) * 0.22;
                vec3 rgb = v_color.rgb * (0.32 + diff);
                float spec = pow(max(dot(nf, normalize(l0 + V)), 0.0), 64.0)
                           + 0.5 * pow(max(dot(nf, normalize(l2 + V)), 0.0), 64.0);
                rgb += 0.35 * spec * vec3(1.0);
                gl_FragColor = vec4(min(rgb, vec3(1.0)), v_color.a);
            }
        """),
    ])
    return _SHADER


def is_dark() -> bool:
    app = QtWidgets.QApplication.instance()
    if app is None:
        return True
    return app.palette().color(QtGui.QPalette.Window).lightness() < 128


_TRANSLUCENT = {
    GL.GL_DEPTH_TEST: True,
    GL.GL_BLEND: True,
    GL.GL_CULL_FACE: False,
    "glBlendFuncSeparate": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA,
                            GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA),
}
_OPAQUE = {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False, GL.GL_CULL_FACE: False}


class MeshView(gl.GLViewWidget):
    """Viewport with named mesh layers.

    Signals
    -------
    cameraChanged(dict)  after the user moved the camera (for syncing views)
    fileDropped(str)     a file was dropped on the view
    """

    cameraChanged = QtCore.Signal(object)
    fileDropped = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(160, 160)
        self._layers: dict[str, gl.GLMeshItem] = {}
        self._up = "y"
        self._overlay = QtWidgets.QLabel(self)
        self._overlay.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._overlay.setStyleSheet(
            "QLabel { background: rgba(0,0,0,110); color: white; padding: 3px 6px;"
            " border-radius: 4px; font-size: 11px; }")
        self._overlay.hide()
        self.opts["fov"] = 40
        self.setCameraPosition(distance=4.2, elevation=12, azimuth=-90)
        self.apply_theme()

    # ── appearance ───────────────────────────────────────────────────────────
    def apply_theme(self) -> None:
        self.setBackgroundColor((30, 31, 36) if is_dark() else (250, 250, 252))

    def set_overlay_text(self, text: str) -> None:
        self._overlay.setText(text)
        self._overlay.setVisible(bool(text))
        self._overlay.adjustSize()
        self._overlay.move(8, 8)

    # ── layers ───────────────────────────────────────────────────────────────
    def set_up_axis(self, axis: str) -> None:
        """``"y"``: the mesh's +Y is drawn up (rotated into pyqtgraph's Z-up)."""
        self._up = axis
        for item in self._layers.values():
            self._apply_transform(item)
        self.update()

    def _apply_transform(self, item) -> None:
        item.resetTransform()
        if self._up == "y":
            item.rotate(90, 1, 0, 0)

    def set_layer(self, name: str, mesh: TriMesh | None, colors: np.ndarray | None = None,
                  color=(0.75, 0.78, 0.85, 1.0), opacity: float = 1.0, smooth: bool = True,
                  draw_edges: bool = False, depth: float = 0.0) -> None:
        """Show ``mesh`` as layer ``name`` (replacing it).  ``colors`` are
        per-vertex RGBA floats; otherwise the single ``color`` is used."""
        self.clear_layer(name)
        if mesh is None or mesh.n_faces == 0:
            return
        if colors is None:
            colors = np.tile(np.asarray(color, np.float32), (mesh.n_vertices, 1))
        colors = np.array(colors, np.float32, copy=True)
        if opacity < 1.0:
            colors[:, 3] = opacity
        md = gl.MeshData(vertexes=mesh.vertices, faces=mesh.faces, vertexColors=colors)
        item = gl.GLMeshItem(meshdata=md, smooth=smooth, shader=_ensure_shader(),
                             glOptions=_TRANSLUCENT if opacity < 1.0 else _OPAQUE,
                             drawEdges=draw_edges, edgeColor=(0, 0, 0, 0.25))
        item.setDepthValue(depth)
        self._apply_transform(item)
        self._layers[name] = item
        self.addItem(item)

    def set_layer_visible(self, name: str, visible: bool) -> None:
        if name in self._layers:
            self._layers[name].setVisible(visible)

    def clear_layer(self, name: str) -> None:
        item = self._layers.pop(name, None)
        if item is not None:
            self.removeItem(item)

    def clear_layers(self) -> None:
        for name in list(self._layers):
            self.clear_layer(name)

    def has_layer(self, name: str) -> bool:
        return name in self._layers

    # ── camera ───────────────────────────────────────────────────────────────
    def frame(self, lo: np.ndarray, hi: np.ndarray) -> None:
        """Centre the camera on a box given in mesh coordinates."""
        c = 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
        if self._up == "y":
            c = np.array([c[0], -c[2], c[1]])
        radius = 0.5 * float(np.linalg.norm(np.asarray(hi, float) - np.asarray(lo, float)))
        dist = radius / np.tan(np.radians(self.opts["fov"] * 0.5)) * 1.1
        self.setCameraPosition(pos=QtGui.QVector3D(*c), distance=max(dist, 1e-3))

    def camera_state(self) -> dict:
        center = self.opts["center"]
        return {"center": QtGui.QVector3D(center.x(), center.y(), center.z()),
                "distance": self.opts["distance"], "elevation": self.opts["elevation"],
                "azimuth": self.opts["azimuth"], "fov": self.opts["fov"]}

    def apply_camera_state(self, state: dict) -> None:
        self.setCameraParams(**state)
        self.update()

    def _emit_camera(self) -> None:
        self.cameraChanged.emit(self.camera_state())

    def mouseMoveEvent(self, ev):
        super().mouseMoveEvent(ev)
        if ev.buttons():
            self._emit_camera()

    def wheelEvent(self, ev):
        super().wheelEvent(ev)
        self._emit_camera()

    # ── image export ─────────────────────────────────────────────────────────
    def grab_image(self) -> QtGui.QImage:
        return self.grabFramebuffer()

    # ── drag and drop ────────────────────────────────────────────────────────
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev):
        urls = ev.mimeData().urls()
        if urls and urls[0].toLocalFile():
            self.fileDropped.emit(urls[0].toLocalFile())

    def changeEvent(self, ev):
        if ev.type() == QtCore.QEvent.ApplicationPaletteChange:
            self.apply_theme()
        super().changeEvent(ev)
