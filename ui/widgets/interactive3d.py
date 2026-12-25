"""Built-in interactive 3D mesh viewer (pure Qt, no OpenGL required).

Renders a triangulated wing mesh (``geometry.mesh3d.TriMesh``) with painter's
algorithm depth sorting and simple Lambert shading, using an orthographic orbit
camera.  Mouse controls: left-drag rotate, right/middle-drag (or Shift+left)
pan, wheel zoom, double-click reset.  Works on any Windows machine with or
without PyVista / OpenGL drivers.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ui import theme

_PRESETS: dict[str, tuple[float, float]] = {
    "iso": (-40.0, 24.0),
    "iso_back": (140.0, 24.0),
    "top": (-90.0, 89.0),
    "front": (0.0, 0.0),
    "side": (90.0, 0.0),
    "side_other": (-90.0, 0.0),
}


class Interactive3DView(QWidget):
    """Orthographic orbit viewer for triangle meshes."""

    view_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(False)
        self._verts: np.ndarray | None = None
        self._faces: np.ndarray | None = None
        self._center = np.zeros(3)
        self._radius = 1.0
        self._base_rgb = np.array([0.30, 0.79, 0.94])
        self._yaw = _PRESETS["iso"][0]
        self._pitch = _PRESETS["iso"][1]
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._drag_mode: str | None = None
        self._last_pos: QPointF | None = None
        self._info = ""
        self._hint = "Drag: rotate\u2003\u2022\u2003Right-drag: pan\u2003\u2022\u2003Wheel: zoom\u2003\u2022\u2003Double-click: reset"
        self._wireframe = False
        self._show_axes = True
        self._empty_msg = "No mesh loaded. Apply the wing design to build the 3D model."

    # ------------------------------------------------------------------
    # Mesh & view control
    # ------------------------------------------------------------------
    def set_mesh(self, mesh: Any | None, info: str = "", base_color: tuple[float, float, float] | None = None,
                 keep_view: bool = True) -> None:
        """Load a TriMesh (or object with .vertices/.faces arrays)."""
        if mesh is None:
            self.clear_mesh(info)
            return
        verts = np.asarray(getattr(mesh, "vertices", mesh[0] if isinstance(mesh, tuple) else []), dtype=float)
        faces = np.asarray(getattr(mesh, "faces", mesh[1] if isinstance(mesh, tuple) else []), dtype=int)
        if verts.size == 0 or faces.size == 0:
            self.clear_mesh("Mesh is empty.")
            return
        self._verts = verts
        self._faces = faces
        self._center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        self._radius = float(np.max(np.linalg.norm(verts - self._center, axis=1))) or 1.0
        self._info = info
        if base_color is not None:
            self._base_rgb = np.array(base_color, dtype=float)
        if not keep_view:
            self.reset_view(emit=False)
        self.update()

    def clear_mesh(self, message: str = "No mesh loaded.") -> None:
        self._verts = None
        self._faces = None
        self._empty_msg = message
        self._info = ""
        self.update()

    def set_wireframe(self, enabled: bool) -> None:
        self._wireframe = bool(enabled)
        self.update()

    def set_show_axes(self, enabled: bool) -> None:
        self._show_axes = bool(enabled)
        self.update()

    def reset_view(self, emit: bool = True) -> None:
        self._yaw, self._pitch = _PRESETS["iso"]
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()
        if emit:
            self.view_changed.emit()

    def set_preset(self, name: str) -> None:
        if name in _PRESETS:
            self._yaw, self._pitch = _PRESETS[name]
            self._pan = QPointF(0.0, 0.0)
            self.update()
            self.view_changed.emit()

    # ------------------------------------------------------------------
    # Camera helpers
    # ------------------------------------------------------------------
    def _camera_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        d = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        up = np.cross(d, right)
        n = np.linalg.norm(up)
        up = up / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
        return right, up, d

    def _view_matrix(self) -> tuple[np.ndarray, float]:
        w, h = max(self.width(), 1), max(self.height(), 1)
        scale = 0.74 * min(w, h) / self._radius * self._zoom
        return np.array([self._yaw, self._pitch, self._zoom]), scale

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor("#0c1426"))
        grad.setColorAt(1.0, QColor("#080d19"))
        p.fillRect(0, 0, w, h, QBrush(grad))
        # subtle ground grid ellipse under the model
        if self._verts is None or self._faces is None:
            p.setPen(QPen(QColor(theme.MUTED)))
            f = QFont(theme.FONT_FAMILY, 10)
            p.setFont(f)
            p.drawText(self.rect().adjusted(24, 24, -24, -24), Qt.AlignCenter | Qt.TextWordWrap, self._empty_msg)
            p.end()
            return

        right, up, d = self._camera_basis()
        cx, cy = w * 0.5 + self._pan.x(), h * 0.5 + self._pan.y()
        _, scale = self._view_matrix()
        rel = self._verts - self._center
        sx = rel @ right
        sy = rel @ up
        sz = rel @ d
        px = cx + sx * scale
        py = cy - sy * scale

        faces = self._faces
        # Depth sort: farther triangles first (smaller camera-depth drawn first).
        tri_depth = sz[faces].mean(axis=1)
        order = np.argsort(tri_depth, kind="stable")

        # Flat shading per triangle
        v0 = self._verts[faces[:, 0]]
        v1 = self._verts[faces[:, 1]]
        v2 = self._verts[faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(nlen, 1e-20)
        # ensure normals face the camera on average (orientation robust shading)
        if float(np.dot(normals.mean(axis=0), d)) < 0:
            normals = -normals
        light = 0.55 * d + 0.45 * up + 0.25 * (-right)
        light = light / max(float(np.linalg.norm(light)), 1e-9)
        diffuse = np.clip(normals @ light, 0.0, 1.0)
        # two-sided lighting: flip normal toward the light for back faces
        facing = normals @ d
        diffuse = np.where(facing >= 0, np.clip(normals @ light, 0.0, 1.0),
                           np.clip((-normals) @ light, 0.0, 1.0))
        shade = 0.22 + 0.78 * diffuse
        rgb = np.clip(self._base_rgb[None, :] * shade[:, None], 0.0, 1.0)
        # slight specular lift
        spec = np.clip(diffuse, 0.0, 1.0) ** 12 * 0.25
        rgb = np.clip(rgb + spec[:, None], 0.0, 1.0)
        cols = (rgb * 255).astype(int)

        px_list = px.tolist()
        py_list = py.tolist()
        quads = []
        for i in order:
            f = faces[i]
            poly = QPolygonF([QPointF(px_list[f[0]], py_list[f[0]]),
                              QPointF(px_list[f[1]], py_list[f[1]]),
                              QPointF(px_list[f[2]], py_list[f[2]])])
            c = QColor(int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2]))
            quads.append((poly, c))
        p.setPen(Qt.NoPen)
        if self._wireframe:
            pen = QPen(QColor("#9fd8ee"))
            pen.setWidthF(0.5)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            for poly, _c in quads:
                p.drawPolygon(poly)
        else:
            for poly, c in quads:
                p.setPen(QPen(c, 0.35))
                p.setBrush(QBrush(c))
                p.drawPolygon(poly)

        # Axis triad (bottom-left)
        if self._show_axes:
            self._draw_triad(p, right, up, QPointF(44, h - 44), 30.0)

        # Info (top-left) and hint (bottom-right)
        p.setFont(QFont(theme.FONT_FAMILY, 9))
        if self._info:
            fm = p.fontMetrics()
            lines = self._info.split("\n")
            tw = max(fm.horizontalAdvance(s) for s in lines) + 18
            th = fm.height() * len(lines) + 12
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(11, 16, 32, 190))
            p.drawRoundedRect(10, 10, tw, th, 6, 6)
            p.setPen(QPen(QColor(theme.TEXT_2)))
            y = 10 + fm.ascent() + 6
            for s in lines:
                p.drawText(18, y, s)
                y += fm.height()
        p.setPen(QPen(QColor(theme.MUTED)))
        p.setFont(QFont(theme.FONT_FAMILY, 8))
        p.drawText(self.rect().adjusted(10, 10, -10, -12), Qt.AlignRight | Qt.AlignBottom, self._hint)
        # view angles readout top-right
        p.setPen(QPen(QColor(theme.ACCENT_DIM)))
        p.setFont(QFont(theme.FONT_FAMILY, 8))
        p.drawText(self.rect().adjusted(10, 10, -12, -10), Qt.AlignRight | Qt.AlignTop,
                   f"yaw {self._yaw:.0f}\u00b0  pitch {self._pitch:.0f}\u00b0  zoom {self._zoom:.2f}x")
        p.end()

    def _draw_triad(self, p: QPainter, right: np.ndarray, up: np.ndarray, origin: QPointF, size: float) -> None:
        axes = (("X", np.array([1.0, 0.0, 0.0]), QColor("#ef476f")),
                ("Y", np.array([0.0, 1.0, 0.0]), QColor("#2ec4b6")),
                ("Z", np.array([0.0, 0.0, 1.0]), QColor("#4cc9f0")))
        p.setFont(QFont(theme.FONT_FAMILY, 8, QFont.Bold))
        for label, vec, col in axes:
            vx = float(vec @ right) * size
            vy = -float(vec @ up) * size
            pen = QPen(col)
            pen.setWidthF(2.0)
            p.setPen(pen)
            end = QPointF(origin.x() + vx, origin.y() + vy)
            p.drawLine(origin, end)
            p.drawText(QPointF(end.x() + 4, end.y() + 3), label)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.TEXT))
        p.drawEllipse(origin, 2.2, 2.2)
        p.setBrush(Qt.NoBrush)

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        self._last_pos = event.position()
        btn = event.button()
        if btn == Qt.LeftButton and not (event.modifiers() & Qt.ShiftModifier):
            self._drag_mode = "rotate"
        elif btn in (Qt.RightButton, Qt.MiddleButton) or (btn == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier):
            self._drag_mode = "pan"
        else:
            self._drag_mode = None
        event.accept()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if self._last_pos is None or self._drag_mode is None:
            return
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        if self._drag_mode == "rotate":
            self._yaw = (self._yaw - dx * 0.45) % 360.0
            self._pitch = max(-89.5, min(89.5, self._pitch + dy * 0.45))
        elif self._drag_mode == "pan":
            self._pan = QPointF(self._pan.x() + dx, self._pan.y() + dy)
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        self._drag_mode = None
        self._last_pos = None
        self.view_changed.emit()
        event.accept()

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802
        self.reset_view()
        event.accept()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.0015 ** delta
        self._zoom = max(0.15, min(12.0, self._zoom * factor))
        self.update()
        event.accept()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802
        k = event.key()
        if k == Qt.Key_R:
            self.reset_view()
        elif k == Qt.Key_1:
            self.set_preset("iso")
        elif k == Qt.Key_2:
            self.set_preset("top")
        elif k == Qt.Key_3:
            self.set_preset("front")
        elif k == Qt.Key_4:
            self.set_preset("side")
        else:
            super().keyPressEvent(event)
