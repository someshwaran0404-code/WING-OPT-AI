"""Main application window for WING-OPT AI."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout,
                               QWidget)

from ui import theme
from ui.pages.aero_analysis import AeroAnalysisPage
from ui.pages.ai_prediction import AIPredictionPage
from ui.pages.cfd import CFDPage
from ui.pages.dashboard import DashboardPage
from ui.pages.optimization import OptimizationPage
from ui.pages.report import ReportPage
from ui.pages.wing_design import WingDesignPage
from ui.state import AppState
from geometry.wing import WingGeometry

APP_NAME = "WING-OPT AI"
APP_VERSION = "1.0.0"

NAV_ITEMS: list[tuple[str, str, str]] = [
    # key, label, glyph
    ("dashboard", "Dashboard", "\u25a3"),
    ("design", "Wing Design", "\u2708"),
    ("aero", "Aerodynamic Analysis", "\u223f"),
    ("ai", "AI Prediction", "\u25c9"),
    ("opt", "Optimization", "\u2699"),
    ("cfd", "CFD (OpenFOAM)", "\u224b"),
    ("report", "Engineering Report", "\u2637"),
]


class MainWindow(QMainWindow):
    def __init__(self, state: AppState | None = None) -> None:
        super().__init__()
        self.state = state or AppState()
        self.setWindowTitle(f"{APP_NAME} - Universal Wing Design & Analysis Studio")
        self.resize(1480, 940)
        self.setMinimumSize(1180, 760)

        self.pages: dict[str, Any] = {}
        self._build_ui()
        self._build_menu()
        self._connect_state()
        self._install_shortcuts()
        self.go_to("dashboard")
        self._refresh_topbar()
        self._refresh_title()

    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------------- Sidebar ----------------
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(238)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(14, 18, 14, 14)
        sl.setSpacing(6)

        brand = QLabel("WING<span style='color:#4cc9f0'>-OPT</span> <span style='color:#f4a261'>AI</span>")
        brand.setTextFormat(Qt.RichText)
        brand.setObjectName("BrandTitle")
        sl.addWidget(brand)
        sub = QLabel("UNIVERSAL WING DESIGN &\nAERODYNAMIC ANALYSIS STUDIO")
        sub.setObjectName("BrandSub")
        sl.addWidget(sub)
        sl.addSpacing(10)

        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        self.nav.setFocusPolicy(Qt.NoFocus)
        self.nav.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav.setSpacing(2)
        for key, label, glyph in NAV_ITEMS:
            it = QListWidgetItem(f"  {glyph}   {label}")
            it.setData(Qt.UserRole, key)
            it.setSizeHint(QSize(200, 44))
            self.nav.addItem(it)
        self.nav.currentRowChanged.connect(self._on_nav_changed)
        sl.addWidget(self.nav)
        sl.addStretch(1)

        info = QLabel("Preliminary estimates only.\nValidate with CFD / wind tunnel before\nengineering decisions. No structural\nanalysis is performed.")
        info.setObjectName("SideFoot")
        info.setWordWrap(True)
        sl.addWidget(info)
        ver = QLabel(f"v{APP_VERSION}  \u00b7  Offline desktop")
        ver.setObjectName("SideFootDim")
        sl.addWidget(ver)
        root.addWidget(sidebar)

        # ---------------- Right area ----------------
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        # Top bar
        top = QFrame()
        top.setObjectName("TopBar")
        top.setFixedHeight(58)
        tl = QHBoxLayout(top)
        tl.setContentsMargins(20, 6, 16, 6)
        tl.setSpacing(10)
        self.crumb = QLabel("Workspace")
        self.crumb.setObjectName("Crumb")
        tl.addWidget(self.crumb)
        tl.addStretch(1)

        self.chip_project = self._chip("No project")
        self.chip_design = self._chip("Design -")
        self.chip_flight = self._chip("Flight -")
        for c in (self.chip_project, self.chip_design, self.chip_flight):
            tl.addWidget(c)
        self.btn_save_top = QPushButton("Save project")
        self.btn_save_top.setObjectName("Primary")
        self.btn_save_top.setFixedHeight(32)
        self.btn_save_top.clicked.connect(self._save_project)
        tl.addWidget(self.btn_save_top)
        rl.addWidget(top)

        # Stacked pages
        self.stack = QStackedWidget()
        self.stack.setObjectName("Stack")
        for key, cls in (("dashboard", DashboardPage), ("design", WingDesignPage), ("aero", AeroAnalysisPage),
                         ("ai", AIPredictionPage), ("opt", OptimizationPage), ("cfd", CFDPage),
                         ("report", ReportPage)):
            page = cls(self.state)
            if key == "dashboard":
                page.navigate.connect(self.go_to)
            self.pages[key] = page
            self.stack.addWidget(page)
        rl.addWidget(self.stack, 1)

        root.addWidget(right, 1)
        self.setCentralWidget(central)

        sb = self.statusBar()
        sb.setObjectName("StatusBar")
        sb.showMessage("Ready. Preliminary reduced-order estimates only - not validated CFD.")
        self.db_label = QLabel(f"SQLite: {self.state.store.db_path}")
        self.db_label.setObjectName("Muted")
        sb.addPermanentWidget(self.db_label)

    def _chip(self, text: str) -> QLabel:
        l = QLabel(text)
        l.setObjectName("Chip")
        return l

    def _build_menu(self) -> None:
        mb = self.menuBar()

        m_file = mb.addMenu("&File")
        self._act(m_file, "&New project ...", self._new_project, QKeySequence.New)
        self._act(m_file, "&Save project", self._save_project, QKeySequence.Save)
        m_file.addSeparator()
        self._act(m_file, "&Export project JSON ...", self._export_project)
        m_file.addSeparator()
        self._act(m_file, "Generate report &bundle", lambda: self.go_to("report"))
        self._act(m_file, "E&xit", self.close, QKeySequence("Ctrl+Q"))

        m_view = mb.addMenu("&Workspace")
        for i, (key, label, _g) in enumerate(NAV_ITEMS):
            self._act(m_view, f"{i + 1}. {label}", lambda _=False, k=key: self.go_to(k), QKeySequence(f"Ctrl+{i + 1}"))

        m_help = mb.addMenu("&Help")
        self._act(m_help, "&About WING-OPT AI", self._about)
        self._act(m_help, "Engineering notes && limitations", self._limitations)

        tb = self.addToolBar("Main")
        tb.setObjectName("MainToolBar")
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        a_save = QAction("Save", self)
        a_save.triggered.connect(self._save_project)
        tb.addAction(a_save)
        a_run = QAction("Run aero", self)
        a_run.triggered.connect(self._quick_run_aero)
        tb.addAction(a_run)
        tb.addSeparator()
        self.toolbar = tb
        self.setUnifiedTitleAndToolBarOnMac(True)

    def _act(self, menu: Any, text: str, slot: Any, shortcut: Any = None) -> QAction:
        act = QAction(text, self)
        if shortcut is not None:
            act.setShortcut(shortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _install_shortcuts(self) -> None:
        for i, (key, _label, _g) in enumerate(NAV_ITEMS):
            sc = QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self)
            sc.setContext(Qt.ApplicationShortcut)
            sc.activated.connect(lambda k=key: self.go_to(k))

    def _connect_state(self) -> None:
        st = self.state
        st.status.connect(lambda msg: self.statusBar().showMessage(str(msg), 12000))
        st.dirty_changed.connect(lambda _d: self._refresh_title())
        st.project_changed.connect(self._refresh_topbar)
        st.project_list_changed.connect(self._refresh_topbar)
        st.design_changed.connect(self._refresh_topbar)
        st.flight_changed.connect(self._refresh_topbar)
        st.aero_changed.connect(self._refresh_topbar)
        st.ai_changed.connect(self._refresh_topbar)
        st.cfd_changed.connect(self._refresh_topbar)
        st.optimization_changed.connect(self._refresh_topbar)

    # ------------------------------------------------------------------
    def go_to(self, key: str) -> None:
        keys = [k for k, _l, _g in NAV_ITEMS]
        if key not in keys:
            return
        idx = keys.index(key)
        self.nav.blockSignals(True)
        self.nav.setCurrentRow(idx)
        self.nav.blockSignals(False)
        self.stack.setCurrentIndex(idx)
        page = self.pages.get(key)
        if page is not None:
            try:
                page.refresh()
            except Exception:  # noqa: BLE001
                pass
        self.crumb.setText(NAV_ITEMS[idx][1])

    def _on_nav_changed(self, row: int) -> None:
        if 0 <= row < len(NAV_ITEMS):
            self.go_to(NAV_ITEMS[row][0])

    def _refresh_title(self) -> None:
        mark = " *" if self.state.dirty else ""
        proj = self.state.project_name or "Unsaved project"
        self.setWindowTitle(f"{APP_NAME} - {proj}{mark}")

    def _refresh_topbar(self) -> None:
        st = self.state
        self.chip_project.setText(f"Project: {st.project_name}" if st.project_id else "Project: (unsaved)")
        d = st.design
        try:
            g = WingGeometry(d)
            self.chip_design.setText(f"{d.name} · b={g.span:.2f} m · S={g.area:.3f} m²")
        except Exception:  # noqa: BLE001
            self.chip_design.setText(f"{d.name}")
        fc = st.flight
        self.chip_flight.setText(f"V={fc.velocity_ms:.1f} m/s · h={fc.altitude_m:.0f} m · α={fc.aoa_deg:.1f}°")
        self._refresh_title()

    def _save_project(self) -> None:
        try:
            ok = self.state.save_project()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save project", f"Could not save project:\n{exc}")
            return
        if ok:
            self.statusBar().showMessage(f"Project saved: {self.state.project_name}", 6000)
        self._refresh_topbar()

    def _quick_run_aero(self) -> None:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.state.compute_aero()
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Preliminary analysis", f"Analysis failed:\n{exc}")
            return
        QApplication.restoreOverrideCursor()
        self.go_to("aero")

    def _new_project(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "New project", "Project name:")
        if not ok or not name.strip():
            return
        try:
            self.state.new_project(name.strip())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "New project", f"Could not create project:\n{exc}")
            return
        self.state.save_project(quiet=True)
        self.go_to("dashboard")
        self.pages["dashboard"].refresh_projects()

    def _export_project(self) -> None:
        self.go_to("dashboard")
        self.pages["dashboard"]._export_project()

    def _about(self) -> None:
        QMessageBox.information(
            self, f"About {APP_NAME}",
            f"<b>{APP_NAME} {APP_VERSION}</b><br>Universal aircraft wing design, preliminary aerodynamic analysis, "
            "AI surrogate prediction, optimisation, optional OpenFOAM CFD and engineering reporting.<br><br>"
            "Preliminary engineering estimates are clearly distinguished from AI predictions and from real "
            "OpenFOAM solver output. No structural analysis is included.")

    def _limitations(self) -> None:
        QMessageBox.information(
            self, "Engineering notes & limitations",
            "• Preliminary aerodynamic results are reduced-order engineering estimates - not CFD or measured data.\n"
            "• AI models are statistical surrogates trained on solver-generated or user-supplied data; they are not "
            "physics and extrapolate poorly outside the dataset envelope.\n"
            "• Optimisation gains are model-relative; always re-verify with higher-fidelity analysis.\n"
            "• OpenFOAM cases use a single-level snappyHexMesh without prism layers and may not pass every checkMesh "
            "criterion; verify mesh independence and convergence before engineering use.\n"
            "• Winglet effects are semi-empirical correlations, not CFD.\n"
            "• No structural, aeroelastic or control analysis is performed. Not for certification.")

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if self.state.dirty:
            ans = QMessageBox.question(
                self, "Unsaved changes", "Save changes to the current project before exiting?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if ans == QMessageBox.Cancel:
                event.ignore()
                return
            if ans == QMessageBox.Save:
                try:
                    self.state.save_project(quiet=True)
                except Exception:  # noqa: BLE001
                    pass
        # Stop background workers politely
        for page in self.pages.values():
            w = getattr(page, "_worker", None)
            try:
                if w is not None and w.isRunning():
                    cancel = getattr(w, "cancel", None)
                    if callable(cancel):
                        cancel()
            except Exception:  # noqa: BLE001
                pass
        event.accept()
