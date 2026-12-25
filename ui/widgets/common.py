"""Reusable Qt widgets for WING-OPT AI."""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QSizePolicy, QVBoxLayout,
                               QWidget)

from ui import theme
from ui.widgets.interactive3d import Interactive3DView  # noqa: F401 (re-export convenience)

try:  # Matplotlib Qt backend (optional import guard keeps non-plot pages importable)
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    _MPL_OK = True
except Exception:  # noqa: BLE001
    FigureCanvasQTAgg = None  # type: ignore[assignment]
    Figure = None  # type: ignore[assignment]
    _MPL_OK = False


class Card(QFrame):
    """Rounded panel with an optional uppercase title and a vertical body layout."""

    def __init__(self, title: str = "", parent: QWidget | None = None, margins: tuple[int, int, int, int] = (14, 12, 14, 12),
                 spacing: int = 8) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(*margins)
        outer.setSpacing(spacing)
        self.header = QHBoxLayout()
        self.header.setContentsMargins(0, 0, 0, 0)
        self.header.setSpacing(8)
        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("CardTitle")
        self.header.addWidget(self.title_label)
        self.header.addStretch(1)
        if title:
            outer.addLayout(self.header)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(spacing)
        outer.addLayout(self.body, 1)

    def add(self, item: Any, stretch: int = 0) -> Any:
        if isinstance(item, QWidget):
            self.body.addWidget(item, stretch)
        else:
            self.body.addLayout(item, stretch)
        return item

    def add_header_widget(self, w: QWidget) -> None:
        self.header.addWidget(w)


class MetricTile(QFrame):
    """KPI tile: caption, large value, optional unit, optional sub-note."""

    def __init__(self, label: str, value: str = "-", unit: str = "", sub: str = "", accent: bool = False,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MetricTile")
        self.setProperty("accent", "true" if accent else "false")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.lbl = QLabel(label.upper())
        self.lbl.setObjectName("MetricLabel")
        self.val = QLabel(value)
        self.val.setObjectName("MetricValue")
        self.unit = QLabel(unit)
        self.unit.setObjectName("MetricUnit")
        self.sub = QLabel(sub)
        self.sub.setObjectName("Muted")
        self.sub.setWordWrap(True)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.val)
        row.addWidget(self.unit, 0, Qt.AlignBottom)
        row.addStretch(1)
        lay.addWidget(self.lbl)
        lay.addLayout(row)
        if sub:
            lay.addWidget(self.sub)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(86)

    def set(self, value: str, unit: str | None = None, sub: str | None = None) -> None:
        self.val.setText(value)
        if unit is not None:
            self.unit.setText(unit)
        if sub is not None:
            self.sub.setText(sub)
            self.sub.setVisible(bool(sub))

    @staticmethod
    def fmt(x: Any, digits: int = 3, dash: str = "-") -> str:
        try:
            f = float(x)
        except (TypeError, ValueError):
            return dash
        if f != f or abs(f) == float("inf"):
            return dash
        return f"{f:.{digits}f}"


def banner(text: str = "", level: str = "info") -> QLabel:
    """Styled message banner. level: info | amber | green | red."""
    lbl = QLabel(text)
    lbl.setObjectName({"info": "Banner", "amber": "BannerAmber", "green": "BannerGreen", "red": "BannerRed"}.get(level, "Banner"))
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lbl


def set_banner(lbl: QLabel, text: str, level: str = "info") -> None:
    lbl.setObjectName({"info": "Banner", "amber": "BannerAmber", "green": "BannerGreen", "red": "BannerRed"}.get(level, "Banner"))
    lbl.setText(text)
    lbl.style().unpolish(lbl)
    lbl.style().polish(lbl)


def row(*widgets: Any, spacing: int = 8, margins: tuple[int, int, int, int] = (0, 0, 0, 0)) -> QHBoxLayout:
    h = QHBoxLayout()
    h.setContentsMargins(*margins)
    h.setSpacing(spacing)
    for w in widgets:
        if w is None:
            h.addStretch(1)
        elif isinstance(w, QWidget):
            h.addWidget(w)
        else:
            h.addLayout(w)
    return h


def vbox(*items: Any, spacing: int = 8, margins: tuple[int, int, int, int] = (0, 0, 0, 0)) -> QVBoxLayout:
    v = QVBoxLayout()
    v.setContentsMargins(*margins)
    v.setSpacing(spacing)
    for it in items:
        if isinstance(it, QWidget):
            v.addWidget(it)
        elif it is None:
            v.addStretch(1)
        else:
            v.addLayout(it)
    return v


class LogView(QPlainTextEdit):
    """Read-only monospace log with a capped number of blocks."""

    def __init__(self, max_lines: int = 2500, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(max_lines)
        self.setObjectName("Mono")
        self.setMinimumHeight(120)

    def append_line(self, text: str) -> None:
        self.appendPlainText(str(text))
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


class PlotPanel(QWidget):
    """Hosts the latest Matplotlib Figure (dark background) and redraws on resize."""

    def __init__(self, min_height: int = 250, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._min_height = int(min_height)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._canvas = None
        self._placeholder = QLabel("No data yet.")
        self._placeholder.setObjectName("Muted")
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setMinimumHeight(self._min_height)
        self._layout.addWidget(self._placeholder)
        self.setMinimumHeight(self._min_height)

    def set_figure(self, fig: Any | None) -> None:
        if self._canvas is not None:
            self._layout.removeWidget(self._canvas)
            self._canvas.setParent(None)
            self._canvas.deleteLater()
            self._canvas = None
        if fig is None or not _MPL_OK:
            self._placeholder.setText("Matplotlib is not available." if not _MPL_OK else "No data yet.")
            self._placeholder.setVisible(True)
            return
        self._placeholder.setVisible(False)
        try:
            canvas = FigureCanvasQTAgg(fig)
        except Exception as exc:  # noqa: BLE001
            self._placeholder.setText(f"Plot error: {exc}")
            self._placeholder.setVisible(True)
            return
        canvas.setMinimumHeight(self._min_height)
        canvas.setStyleSheet("background: transparent;")
        # Ignore the canvas size hint horizontally so embedded figures never force
        # their container wider than the available panel.
        canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self._layout.addWidget(canvas)
        self._canvas = canvas
        try:
            canvas.draw_idle()
        except Exception:  # noqa: BLE001
            pass

    def clear(self, message: str = "No data yet.") -> None:
        self.set_figure(None)
        self._placeholder.setText(message)


class Worker(QThread):
    """Run ``fn(*args, **kwargs)`` in a background thread and emit the outcome.

    ``fn`` receives the keyword ``progress`` (a callable) if it declares it, so
    long-running tasks can stream progress dicts/strings back to the UI.
    """

    finished_ok = Signal(object)
    failed = Signal(str)
    progress = Signal(object)

    def __init__(self, fn: Callable[..., Any], *args: Any, pass_progress: bool = False, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._pass_progress = pass_progress
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True
        self.requestInterruption()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled or self.isInterruptionRequested()

    def emit_progress(self, info: Any) -> None:
        try:
            self.progress.emit(info)
        except RuntimeError:
            pass

    def run(self) -> None:  # noqa: D401 - QThread override
        try:
            kw = dict(self._kwargs)
            if self._pass_progress:
                kw["progress"] = self.emit_progress
            result = self._fn(*self._args, **kw)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}")
            return
        self.finished_ok.emit(result)


class Spinner(QLabel):
    """Tiny text spinner for busy indicators (no animation dependency)."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("Muted")
        self._timer = 0
        self._base = text

    def start(self, text: str = "Working") -> None:
        from PySide6.QtCore import QTimer
        self._base = text
        self.setText(f"{text} ...")
        if self._timer == 0:
            self._t = QTimer(self)
            self._t.timeout.connect(self._tick)
            self._t.start(350)
        self._n = 0

    def _tick(self) -> None:
        self._n += 1
        self.setText(self._base + "." * (self._n % 4))

    def stop(self, text: str = "") -> None:
        try:
            self._t.stop()
        except Exception:  # noqa: BLE001
            pass
        self._timer = 0
        self.setText(text)


class Divider(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setStyleSheet(f"background: {theme.BORDER}; border: none;")
