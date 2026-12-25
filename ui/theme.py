"""Dark engineering theme for WING-OPT AI (Qt stylesheet + palette constants)."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

# Palette (kept in sync with visualization/plots.py)
BG = "#0b1020"
BG_2 = "#0d1322"
PANEL = "#111a2c"
PANEL_2 = "#0f1729"
PANEL_3 = "#16213a"
BORDER = "#25324a"
BORDER_2 = "#33445f"
TEXT = "#dbe4f3"
TEXT_2 = "#b9c7dd"
MUTED = "#8ea0bd"
ACCENT = "#4cc9f0"
ACCENT_DIM = "#2b8bb0"
AMBER = "#f4a261"
GREEN = "#2ec4b6"
RED = "#ef476f"
PURPLE = "#9b7bf7"
GOLD = "#ffd166"

FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Consolas"

QSS = f"""
* {{
    font-family: "{FONT_FAMILY}", "DejaVu Sans", sans-serif;
    font-size: 13px;
    color: {TEXT};
}}
QMainWindow, QDialog {{
    background: {BG};
}}
QWidget#Root, QWidget#Page {{
    background: {BG};
}}
QWidget#Sidebar {{
    background: {BG_2};
    border-right: 1px solid {BORDER};
}}
QLabel#BrandTitle {{
    font-size: 19px;
    font-weight: 800;
    color: {TEXT};
    letter-spacing: 1px;
}}
QLabel#BrandSub {{
    font-size: 11px;
    color: {MUTED};
}}
QFrame#TopBar {{
    background: {BG_2};
    border-bottom: 1px solid {BORDER};
}}
QLabel#Crumb {{
    font-size: 14px;
    font-weight: 700;
    color: {TEXT};
}}
QLabel#Chip {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 11px;
    padding: 4px 10px;
    color: {TEXT_2};
    font-size: 12px;
}}
QLabel#SideFoot {{
    color: {MUTED};
    font-size: 11px;
    padding: 8px 6px 2px 6px;
}}
QLabel#SideFootDim {{
    color: {BORDER_2};
    font-size: 10px;
    padding: 0 6px 4px 6px;
}}
QToolBar {{
    background: {BG_2};
    border: none;
    border-bottom: 1px solid {BORDER};
    spacing: 4px;
    padding: 3px 10px;
}}
QToolBar QToolButton {{
    color: {TEXT_2};
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 10px;
    font-weight: 600;
}}
QToolBar QToolButton:hover {{
    background: {PANEL_3};
    color: {ACCENT};
    border: 1px solid {BORDER_2};
}}
QLabel#PageTitle {{
    font-size: 20px;
    font-weight: 700;
    color: {TEXT};
}}
QLabel#PageSubtitle {{
    font-size: 12px;
    color: {MUTED};
}}
QLabel#CardTitle {{
    font-size: 12px;
    font-weight: 700;
    color: {TEXT_2};
    letter-spacing: 0.6px;
}}
QLabel#Muted {{
    color: {MUTED};
    font-size: 12px;
}}
QLabel#Mono {{
    font-family: "{MONO_FAMILY}", monospace;
    font-size: 12px;
    color: {TEXT_2};
}}
QLabel#MetricValue {{
    font-size: 22px;
    font-weight: 700;
    color: {TEXT};
}}
QLabel#MetricLabel {{
    font-size: 11px;
    color: {MUTED};
    letter-spacing: 0.4px;
}}
QLabel#MetricUnit {{
    font-size: 11px;
    color: {MUTED};
}}
QLabel#Banner {{
    background: {PANEL_3};
    border: 1px solid {BORDER_2};
    border-left: 3px solid {ACCENT};
    border-radius: 4px;
    padding: 8px 10px;
    color: {TEXT_2};
    font-size: 12px;
}}
QLabel#BannerAmber {{
    background: #2b2118;
    border: 1px solid #5a4326;
    border-left: 3px solid {AMBER};
    border-radius: 4px;
    padding: 8px 10px;
    color: #ffe1c2;
    font-size: 12px;
}}
QLabel#BannerGreen {{
    background: #102a2a;
    border: 1px solid #1f5551;
    border-left: 3px solid {GREEN};
    border-radius: 4px;
    padding: 8px 10px;
    color: #c9f5ef;
    font-size: 12px;
}}
QLabel#BannerRed {{
    background: #2e1620;
    border: 1px solid #5b2637;
    border-left: 3px solid {RED};
    border-radius: 4px;
    padding: 8px 10px;
    color: #ffd3dd;
    font-size: 12px;
}}
QFrame#Card {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QFrame#MetricTile {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QFrame#MetricTile[accent="true"] {{
    border: 1px solid {BORDER_2};
    border-top: 2px solid {ACCENT};
}}
QListWidget#Nav {{
    background: transparent;
    border: none;
    outline: none;
    padding: 4px;
}}
QListWidget#Nav::item {{
    padding: 10px 12px;
    margin: 2px 4px;
    border-radius: 6px;
    color: {TEXT_2};
    font-size: 13px;
}}
QListWidget#Nav::item:hover {{
    background: {PANEL_2};
    color: {TEXT};
}}
QListWidget#Nav::item:selected {{
    background: {PANEL_3};
    color: {ACCENT};
    font-weight: 700;
    border-left: 3px solid {ACCENT};
}}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QTextEdit, QPlainTextEdit {{
    background: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 5px 8px;
    selection-background-color: {ACCENT_DIM};
    selection-color: #ffffff;
    min-height: 18px;
}}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {{
    border: 1px solid {ACCENT};
}}
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled {{
    color: {MUTED};
    background: {BG_2};
}}
QDoubleSpinBox::up-button, QSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::down-button {{
    background: {PANEL_3};
    border: none;
    width: 16px;
}}
QComboBox QAbstractItemView {{
    background: {PANEL};
    border: 1px solid {BORDER_2};
    selection-background-color: {PANEL_3};
    selection-color: {ACCENT};
    outline: none;
}}
QPushButton {{
    background: {PANEL_3};
    border: 1px solid {BORDER_2};
    border-radius: 5px;
    padding: 7px 14px;
    color: {TEXT};
    font-weight: 600;
}}
QPushButton:hover {{
    border: 1px solid {ACCENT};
    color: {ACCENT};
}}
QPushButton:pressed {{
    background: {PANEL_2};
}}
QPushButton:disabled {{
    color: {MUTED};
    border: 1px solid {BORDER};
    background: {PANEL_2};
}}
QPushButton#Primary {{
    background: {ACCENT_DIM};
    border: 1px solid {ACCENT};
    color: #ffffff;
}}
QPushButton#Primary:hover {{
    background: {ACCENT};
    color: #06202c;
}}
QPushButton#Danger {{
    background: #3a1b26;
    border: 1px solid {RED};
    color: #ffd3dd;
}}
QPushButton#Danger:hover {{
    background: {RED};
    color: #ffffff;
}}
QPushButton#Ghost {{
    background: transparent;
    border: 1px solid {BORDER};
    color: {TEXT_2};
}}
QPushButton#Ghost:hover {{
    border: 1px solid {ACCENT};
    color: {ACCENT};
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    background: {PANEL_2};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 8px 16px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover {{
    color: {TEXT};
}}
QTableWidget, QTableView, QTreeWidget {{
    background: {PANEL_2};
    alternate-background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 5px;
    gridline-color: {BORDER};
    selection-background-color: {PANEL_3};
    selection-color: {ACCENT};
    outline: none;
}}
QHeaderView::section {{
    background: {PANEL_3};
    color: {TEXT_2};
    padding: 6px 8px;
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    font-weight: 700;
    font-size: 12px;
}}
QTableCornerButton::section {{
    background: {PANEL_3};
    border: none;
}}
QProgressBar {{
    background: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: {TEXT};
    height: 16px;
}}
QProgressBar::chunk {{
    background: {ACCENT_DIM};
    border-radius: 3px;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: {BG};
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_2};
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {ACCENT_DIM};
}}
QScrollBar:horizontal {{
    background: {BG};
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_2};
    border-radius: 5px;
    min-width: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0; height: 0;
}}
QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {TEXT_2};
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px; height: 15px;
}}
QCheckBox::indicator {{
    border: 1px solid {BORDER_2};
    border-radius: 3px;
    background: {PANEL_2};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: 700;
    color: {TEXT_2};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
QStatusBar {{
    background: {BG_2};
    color: {MUTED};
    border-top: 1px solid {BORDER};
}}
QStatusBar QLabel {{
    color: {MUTED};
    font-size: 12px;
}}
QToolTip {{
    background: {PANEL_3};
    color: {TEXT};
    border: 1px solid {BORDER_2};
    padding: 4px;
}}
QMenuBar {{
    background: {BG_2};
    color: {TEXT_2};
    border-bottom: 1px solid {BORDER};
}}
QMenuBar::item:selected {{
    background: {PANEL_3};
}}
QMenu {{
    background: {PANEL};
    border: 1px solid {BORDER_2};
}}
QMenu::item {{
    padding: 6px 24px;
}}
QMenu::item:selected {{
    background: {PANEL_3};
    color: {ACCENT};
}}
QSplitter::handle {{
    background: {BORDER};
    width: 1px;
    height: 1px;
}}
QListWidget, QTextBrowser {{
    background: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 5px;
    outline: none;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-bottom: 1px solid {BORDER};
}}
QListWidget::item:selected {{
    background: {PANEL_3};
    color: {ACCENT};
}}
"""


def apply_theme(app: QApplication) -> None:
    """Apply the Fusion style + dark palette + stylesheet."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.WindowText, QColor(TEXT))
    pal.setColor(QPalette.Base, QColor(PANEL_2))
    pal.setColor(QPalette.AlternateBase, QColor(PANEL))
    pal.setColor(QPalette.ToolTipBase, QColor(PANEL_3))
    pal.setColor(QPalette.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.Text, QColor(TEXT))
    pal.setColor(QPalette.Button, QColor(PANEL_3))
    pal.setColor(QPalette.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.Highlight, QColor(ACCENT_DIM))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.PlaceholderText, QColor(MUTED))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(MUTED))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(MUTED))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    f = QFont(FONT_FAMILY, 10)
    f.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(f)
