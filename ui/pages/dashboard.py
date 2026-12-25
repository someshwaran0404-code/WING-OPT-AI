"""Dashboard workspace: project management, KPI summary and workflow launcher."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from geometry.wing import WingGeometry
from ui.pages.base import BasePage
from ui.widgets.common import Card, MetricTile, banner, set_banner


class DashboardPage(BasePage):
    navigate = Signal(str)

    def __init__(self, state: Any) -> None:
        super().__init__(state, "Dashboard",
                         "Project workspace and mission overview for conceptual wing design and analysis.")
        self._build()
        self.state.project_changed.connect(self.refresh)
        self.state.project_list_changed.connect(self.refresh_projects)
        self.state.design_changed.connect(self.refresh_kpis)
        self.state.aero_changed.connect(self.refresh_kpis)
        self.state.cfd_changed.connect(self.refresh_kpis)
        self.state.ai_changed.connect(self.refresh_kpis)
        self.refresh_projects()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        # KPI row
        self.kpi_area = MetricTile("Wing area", "-", "m2", accent=True)
        self.kpi_ar = MetricTile("Aspect ratio", "-", "-")
        self.kpi_ld = MetricTile("Preliminary L/D", "-", "-", sub="Operating point estimate")
        self.kpi_span = MetricTile("Wingspan", "-", "m")
        self.kpi_wl = MetricTile("Wing loading (L/A)", "-", "N/m2", sub="At analysed lift")
        self.kpi_project = MetricTile("Active project", "None", "", sub="Create or open a project")
        kpis = QHBoxLayout()
        kpis.setSpacing(10)
        for t in (self.kpi_project, self.kpi_area, self.kpi_ar, self.kpi_span, self.kpi_ld, self.kpi_wl):
            kpis.addWidget(t, 1)
        self.body.addLayout(kpis)

        # Main two columns
        cols = QHBoxLayout()
        cols.setSpacing(12)

        # --- Project card ---
        proj_card = Card("Project workspace")
        self.project_combo = QComboBox()
        self.project_combo.setMinimumWidth(220)
        self.project_combo.currentIndexChanged.connect(self._on_project_selected)
        proj_card.add(self.project_combo)
        self.project_info = QLabel("")
        self.project_info.setObjectName("Muted")
        self.project_info.setWordWrap(True)
        proj_card.add(self.project_info)

        form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText("New project name (e.g. HALE UAV Rev B)")
        self.new_desc = QLineEdit()
        self.new_desc.setPlaceholderText("Short description (optional)")
        self.analyst_edit = QLineEdit()
        self.analyst_edit.setPlaceholderText("Analyst / engineer name")
        self.analyst_edit.editingFinished.connect(self._on_analyst_changed)
        form.addRow("Project name", self.new_name)
        form.addRow("Description", self.new_desc)
        form.addRow("Analyst", self.analyst_edit)
        proj_card.add(form)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_create = QPushButton("Create && open")
        self.btn_create.setObjectName("Primary")
        self.btn_create.clicked.connect(self._create_project)
        self.btn_save = QPushButton("Save project")
        self.btn_save.clicked.connect(self._save_project)
        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setObjectName("Danger")
        self.btn_delete.clicked.connect(self._delete_project)
        btn_row.addWidget(self.btn_create)
        btn_row.addWidget(self.btn_save)
        btn_row.addWidget(self.btn_delete)
        btn_row.addStretch(1)
        proj_card.add(btn_row)
        cols.addWidget(proj_card, 1)

        # --- Quick actions card ---
        act_card = Card("Quick start")
        act_card.add(QLabel("Load a starting point, then refine it in the Wing Design workspace:"))
        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        for cls, label in (("UAV", "UAV"), ("Commercial", "Commercial"), ("Military", "Military")):
            b = QPushButton(f"{label} preset")
            b.setObjectName("Ghost")
            b.clicked.connect(lambda _=False, c=cls: self._load_preset(c))
            preset_row.addWidget(b)
        act_card.add(preset_row)
        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        b_run = QPushButton("Run preliminary analysis")
        b_run.setObjectName("Primary")
        b_run.clicked.connect(self._run_analysis)
        b_design = QPushButton("Open Wing Design")
        b_design.clicked.connect(lambda: self.navigate.emit("design"))
        run_row.addWidget(b_run)
        run_row.addWidget(b_design)
        act_card.add(run_row)
        self.status_banner = banner(
            "Preliminary estimates only. AI predictions are statistical surrogates and CFD results are "
            "shown only when a real OpenFOAM run or imported data exists.", "info")
        act_card.add(self.status_banner)
        cols.addWidget(act_card, 1)
        self.body.addLayout(cols)

        # --- Bottom row: workflow + recent records ---
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        flow_card = Card("Engineering workflow")
        flow_grid = QGridLayout()
        flow_grid.setHorizontalSpacing(10)
        flow_grid.setVerticalSpacing(8)
        steps = [
            ("1", "Wing Design", "Define planform, airfoil, sweep, twist and winglet; inspect 3D mesh and planform.", "design"),
            ("2", "Aerodynamic Analysis", "Preliminary CL/CD/L-D, alpha and velocity sweeps, spanwise loading, winglet trade study.", "aero"),
            ("3", "AI Prediction", "Train and compare surrogate models; predict performance with test metrics and provenance.", "ai"),
            ("4", "Optimization", "GA / DE / Bayesian / multi-objective search on the preliminary solver with constraints.", "opt"),
            ("5", "CFD", "Generate and run an OpenFOAM case, parse real force coefficients and residual convergence.", "cfd"),
            ("6", "Engineering Report", "Export a source-tagged PDF/CSV/JSON report with charts and limitations.", "report"),
        ]
        for i, (num, name, desc, key) in enumerate(steps):
            n = QLabel(num)
            n.setStyleSheet("font-weight:800; color:#4cc9f0; font-size:15px;")
            t = QPushButton(name)
            t.setObjectName("Ghost")
            t.setStyleSheet("text-align:left; font-weight:700;")
            t.clicked.connect(lambda _=False, k=key: self.navigate.emit(k))
            d = QLabel(desc)
            d.setObjectName("Muted")
            d.setWordWrap(True)
            flow_grid.addWidget(n, i, 0, Qt.AlignTop)
            flow_grid.addWidget(t, i, 1, Qt.AlignTop)
            flow_grid.addWidget(d, i, 2)
        flow_grid.setColumnStretch(2, 1)
        flow_card.add(QLayout_item(flow_grid))
        bottom.addWidget(flow_card, 3)

        recent_card = Card("Project records")
        self.recent_list = QListWidget()
        self.recent_list.setMinimumHeight(170)
        recent_card.add(self.recent_list, 1)
        btn_export = QPushButton("Export project JSON ...")
        btn_export.clicked.connect(self._export_project)
        recent_card.add(btn_export)
        bottom.addWidget(recent_card, 2)
        self.body.addLayout(bottom)
        self.body.addStretch(0)

    # ------------------------------------------------------------------
    def refresh_projects(self) -> None:
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        self.project_combo.addItem("- No project selected -", None)
        for p in self.state.list_projects():
            self.project_combo.addItem(f"{p['name']}  (#{p['id']}, updated {p['updated_at'][:10]})", p["id"])
        idx = self.project_combo.findData(self.state.project_id)
        if idx >= 0:
            self.project_combo.setCurrentIndex(idx)
        self.project_combo.blockSignals(False)
        self.refresh()

    def _on_project_selected(self, index: int) -> None:
        pid = self.project_combo.itemData(index)
        if pid is None:
            return
        if pid != self.state.project_id:
            self.state.open_project(int(pid))

    def _create_project(self) -> None:
        name = self.new_name.text().strip()
        if not name:
            set_banner(self.status_banner, "Enter a project name first.", "amber")
            return
        try:
            self.state.new_project(name, self.new_desc.text().strip())
        except Exception as exc:  # noqa: BLE001
            set_banner(self.status_banner, f"Could not create project: {exc}", "red")
            return
        self.new_name.clear()
        self.new_desc.clear()
        self.state.save_project(quiet=True)
        self.refresh_projects()
        set_banner(self.status_banner, f"Project '{name}' created and saved.", "green")

    def _save_project(self) -> None:
        if self.state.project_id is None:
            # save_project creates a project row using the design name
            self.state.project_id = None
            self.state.project_name = self.state.design.name or "Untitled project"
        ok = self.state.save_project()
        self.refresh_projects()
        if ok:
            set_banner(self.status_banner, f"Project '{self.state.project_name}' saved to SQLite.", "green")

    def _delete_project(self) -> None:
        pid = self.state.project_id
        if pid is None:
            set_banner(self.status_banner, "No project selected.", "amber")
            return
        ans = QMessageBox.question(self, "Delete project",
                                   f"Delete project '{self.state.project_name}' and its record links?\n"
                                   "Generated files on disk (reports, CFD cases, model files) are not removed.",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        self.state.delete_project(pid)
        self.state.project_id = None
        self.state.project_name = ""
        self.refresh_projects()
        set_banner(self.status_banner, "Project deleted from the database.", "info")

    def _on_analyst_changed(self) -> None:
        self.state.analyst = self.analyst_edit.text().strip()
        self.state.set_dirty(True)

    def _load_preset(self, cls: str) -> None:
        self.state.apply_preset(cls)
        n = self.state.analyst
        if n:
            self.state.analyst = n
        set_banner(self.status_banner, f"Loaded {cls} preset: {self.state.design.name}.", "info")
        self.refresh_kpis()

    def _run_analysis(self) -> None:
        self.state.set_status("Running preliminary analysis ...")
        try:
            self.state.compute_aero()
        except Exception as exc:  # noqa: BLE001
            set_banner(self.status_banner, f"Analysis failed: {exc}", "red")
            return
        res = self.state.aero.result if self.state.aero else None
        if res is not None:
            set_banner(self.status_banner,
                       f"Preliminary analysis complete: CL={res.cl:.3f}, CD={res.cd:.4f}, L/D={res.cl_cd:.2f}. "
                       "These are reduced-order estimates, not CFD.", "green")

    def _export_project(self) -> None:
        from datetime import datetime
        import json
        from pathlib import Path
        from PySide6.QtWidgets import QFileDialog

        if self.state.project_id is None:
            set_banner(self.status_banner, "Save or open a project before exporting.", "amber")
            return
        self.state.save_project(quiet=True)
        data = self.state.store.export_project(self.state.project_id)
        if data is None:
            return
        default = str(Path.home() / f"wingopt_project_{self.state.project_id}.json")
        path, _ = QFileDialog.getSaveFileName(self, "Export project JSON", default, "JSON files (*.json)")
        if not path:
            return
        Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        set_banner(self.status_banner, f"Project exported to {path}", "green")

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        self.analyst_edit.setText(self.state.analyst)
        self.refresh_kpis()

    def refresh_kpis(self) -> None:
        st = self.state
        geo = WingGeometry(st.design)
        self.kpi_span.set(f"{geo.span:.2f}", "m")
        self.kpi_area.set(f"{geo.area:.3f}", "m2")
        self.kpi_ar.set(f"{geo.aspect_ratio:.2f}", "-")
        if st.aero is not None and st.aero.result is not None:
            r = st.aero.result
            self.kpi_ld.set(f"{r.cl_cd:.2f}", "-", "Preliminary model (not CFD)")
            self.kpi_wl.set(f"{r.lift_n / max(r.area_m2, 1e-9):.1f}", "N/m2")
        else:
            self.kpi_ld.set("-", "-", "Run preliminary analysis")
            self.kpi_wl.set("-", "N/m2")
        if st.project_id is not None:
            self.kpi_project.set(f"#{st.project_id}", "", st.project_name or "Unnamed project")
            rec = st.store.get_project(st.project_id) or {}
            pid = st.project_id
            counts = {
                "designs": len(st.store.list_designs(pid)),
                "optimisations": len(st.store.list_optimizations(pid)),
                "AI models": len(st.store.list_ai_models(pid)),
                "CFD runs": len(st.store.list_cfd_runs(pid)),
                "reports": len(st.store.list_reports(pid)),
            }
            self.project_info.setText(
                f"<b style='color:#dbe4f3'>{rec.get('name', '')}</b><br>{rec.get('description', '') or 'No description'}<br>"
                f"Created {str(rec.get('created_at', ''))[:19].replace('T', ' ')} UTC · Updated {str(rec.get('updated_at', ''))[:19].replace('T', ' ')} UTC"
                f"<br>Records: " + ", ".join(f"{v} {k}" for k, v in counts.items())
                + ("<br><span style='color:#f4a261'>Unsaved changes</span>" if st.dirty else "<br><span style='color:#2ec4b6'>All changes saved</span>")
            )
        else:
            self.kpi_project.set("None", "", "Create or open a project")
            self.project_info.setText("No project is open. Enter a name above and press 'Create && open'. "
                                      "You can also work without a project and press 'Save project' later; "
                                      "records are stored in data/wingopt.sqlite3.")
        # Records list
        self.recent_list.clear()
        pid = st.project_id
        rows: list[str] = []
        for d in st.store.list_designs(pid)[:3]:
            rows.append(f"Design: {d['name']}  ({d['created_at'][:16].replace('T', ' ')})")
        for o in st.store.list_optimizations(pid)[:3]:
            s = o.get("summary") or {}
            rows.append(f"Optimisation: {s.get('algorithm', '?')} / {s.get('objective', '?')}  best={s.get('best_objective')}")
        for a in st.store.list_ai_models(pid)[:3]:
            rows.append(f"AI: {a['name']}  ({a['algorithm']})")
        for c in st.store.list_cfd_runs(pid)[:3]:
            rows.append(f"CFD: {c['name']}  [{c['status']}]")
        for r in st.store.list_reports(pid)[:3]:
            rows.append(f"Report: {r['title']} [{r['fmt']}]")
        if not rows:
            rows = ["No saved records yet. Use 'Save project' or the export buttons on each workspace."]
        for r in rows:
            self.recent_list.addItem(f"  {r}")


def QLayout_item(layout: Any) -> QWidget:
    """Wrap a layout in a plain QWidget so it can be added to a Card."""
    w = QWidget()
    w.setLayout(layout)
    w.setStyleSheet("background: transparent;")
    return w
