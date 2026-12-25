"""Base page widgets and small form helpers for the workspace pages.

``BasePage`` keeps a fixed title/subtitle header and places the page body inside
a vertical scroll area so the workspace stays usable on small laptop screens
(e.g. 1366 x 768) without squashing plots or tables.
"""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
                               QScrollArea, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)


class BasePage(QWidget):
    """Page with a standard title/subtitle header and a scrollable content area."""

    def __init__(self, state: Any, title: str, subtitle: str = "", parent: QWidget | None = None,
                 scroll: bool = True) -> None:
        super().__init__(parent)
        self.state = state
        self.setObjectName("Page")
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(20, 16, 14, 12)
        self.root.setSpacing(10)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("PageTitle")
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("PageSubtitle")
        self.subtitle_label.setWordWrap(True)
        self.root.addWidget(self.title_label)
        if subtitle:
            self.root.addWidget(self.subtitle_label)

        if scroll:
            self.scroll = QScrollArea()
            self.scroll.setObjectName("PageScroll")
            self.scroll.setWidgetResizable(True)
            self.scroll.setFrameShape(QFrame.NoFrame)
            self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.content = QWidget()
            self.content.setObjectName("Page")
            self.content.setAttribute(Qt.WA_StyledBackground, True)
            self.body = QVBoxLayout(self.content)
            self.body.setContentsMargins(0, 0, 8, 8)
            self.body.setSpacing(12)
            self.scroll.setWidget(self.content)
            self.root.addWidget(self.scroll, 1)
        else:
            self.scroll = None
            self.content = self
            self.body = QVBoxLayout()
            self.body.setContentsMargins(0, 0, 0, 0)
            self.body.setSpacing(12)
            self.root.addLayout(self.body, 1)

    def refresh(self) -> None:  # overridden by pages
        pass


def scroll_area(content: QWidget, min_width: int = 0) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    sa.setWidget(content)
    if min_width:
        sa.setMinimumWidth(min_width)
    return sa


def form_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("Muted")
    return lbl


def dspin(lo: float, hi: float, val: float, decimals: int = 2, step: float = 0.1, suffix: str = "") -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(val)
    if suffix:
        sb.setSuffix(suffix)
    sb.setKeyboardTracking(False)
    return sb


def ispin(lo: int, hi: int, val: int, step: int = 1, suffix: str = "") -> QSpinBox:
    sb = QSpinBox()
    sb.setRange(lo, hi)
    sb.setSingleStep(step)
    sb.setValue(val)
    if suffix:
        sb.setSuffix(suffix)
    sb.setKeyboardTracking(False)
    return sb


def form_layout() -> QFormLayout:
    fl = QFormLayout()
    fl.setContentsMargins(0, 0, 0, 0)
    fl.setHorizontalSpacing(12)
    fl.setVerticalSpacing(8)
    fl.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    fl.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    return fl


def set_form_row_visible(form: QFormLayout, field: QWidget, visible: bool) -> None:
    """Show/hide a form row by its field widget."""
    form.setRowVisible(field, visible)


def make_section_title(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("CardTitle")
    return lbl
