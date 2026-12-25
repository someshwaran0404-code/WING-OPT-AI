"""Engineering Report workspace: assemble and export PDF / CSV / JSON report bundles."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from reports import build_report, render_report_with_artifacts, export_report_bundle
from reports.generator import REPORTS_DIR
from ui.pages.base import BasePage, dspin, form_layout, scroll_area
from ui.widgets.common import Card, LogView, MetricTile, Worker, banner, set_banner
from visualization import plots as P


class ReportPage(BasePage):
    def __init__(self, state: Any) -> None:
        super().__init__(state, "Engineering Report",
                         "Compile the current design, flight condition and any completed analyses into a "
                         "source-tagged engineering report. Every value carries its provenance; unavailable "
                         "analyses are simply omitted, never invented. Outputs: PDF, CSV and JSON.")
        self._worker: Worker | None = None
        self.report: dict[str, Any] | None = None
        self._build()
        self.state.project_changed.connect(self.refresh)
        self.state.design_changed.connect(self.refresh)
        self.state.flight_changed.connect(self.refresh)
        self.state.aero_changed.connect(self.refresh)
        self.state.ai_changed.connect(self.refresh)
        self.state.optimization_changed.connect(self.refresh)
        self.state.cfd_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        cols = QHBoxLayout()
        cols.setSpacing(12)

        # ---------------- left ----------------
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        ll.setSpacing(10)

        opt_card = Card("Report options")
        form = form_layout()
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("WING-OPT AI - Engineering Design Report (default)")
        self.project_edit = QLineEdit()
        self.analyst_edit = QLineEdit()
        self.analyst_edit.setPlaceholderText("Analyst / engineer name")
        self.stem_edit = QLineEdit("wingopt_report")
        self.out_edit = QLineEdit(str(REPORTS_DIR))
        self.btn_browse = QPushButton("Browse ...")
        self.btn_browse.setObjectName("Ghost")
        self.btn_browse.clicked.connect(self._browse_out)
        out_row = QWidget()
        orow = QHBoxLayout(out_row)
        orow.setContentsMargins(0, 0, 0, 0)
        orow.setSpacing(6)
        orow.addWidget(self.out_edit, 1)
        orow.addWidget(self.btn_browse)
        form.addRow("Report title", self.title_edit)
        form.addRow("Project name", self.project_edit)
        form.addRow("Analyst", self.analyst_edit)
        form.addRow("File stem", self.stem_edit)
        form.addRow("Output folder", out_row)
        opt_card.add(form)
        self.btn_build = QPushButton("Generate report bundle (PDF + CSV + JSON)")
        self.btn_build.setObjectName("Primary")
        self.btn_build.setMinimumHeight(36)
        self.btn_build.clicked.connect(self._build_bundle)
        opt_card.add(self.btn_build)
        self.busy = banner("Idle. Press 'Generate report bundle' to compile the report from the current workspace.", "info")
        opt_card.add(self.busy)
        ll.addWidget(opt_card)

        ev_card = Card("Evidence included (from current workspace)")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.ev_aero = MetricTile("Preliminary aero", "No", "", "Run Aerodynamic Analysis")
        self.ev_ai = MetricTile("AI model report", "No", "", "No model selected")
        self.ev_opt = MetricTile("Optimization", "No", "", "No run stored")
        self.ev_cfd = MetricTile("CFD record", "No", "", "No case / solver output")
        for i, t in enumerate((self.ev_aero, self.ev_ai, self.ev_opt, self.ev_cfd)):
            grid.addWidget(t, i // 2, i % 2)
        ev_card.add(grid)
        self.prov_list = QListWidget()
        self.prov_list.setMaximumHeight(120)
        ev_card.add(self.prov_list)
        ll.addWidget(ev_card)
        ll.addStretch(1)
        left.setFixedWidth(430)
        cols.addWidget(left, 0)

        # ---------------- right ----------------
        right = QVBoxLayout()
        right.setSpacing(10)

        sec_card = Card("Report outline (generated)")
        self.sections_table = QTableWidget(0, 4)
        self.sections_table.setHorizontalHeaderLabels(["#", "Section", "Provenance", "Content"])
        self.sections_table.horizontalHeader().setStretchLastSection(True)
        self.sections_table.verticalHeader().setVisible(False)
        self.sections_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sections_table.setAlternatingRowColors(True)
        self.sections_table.setColumnWidth(0, 36)
        self.sections_table.setColumnWidth(1, 230)
        self.sections_table.setColumnWidth(2, 200)
        sec_card.add(self.sections_table, 1)
        right.addWidget(sec_card, 2)

        files_card = Card("Exported files")
        self.files_table = QTableWidget(0, 3)
        self.files_table.setHorizontalHeaderLabels(["Format", "File", "Size"])
        self.files_table.horizontalHeader().setStretchLastSection(True)
        self.files_table.verticalHeader().setVisible(False)
        self.files_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.files_table.setMaximumHeight(120)
        self.files_table.setColumnWidth(0, 60)
        self.files_table.setColumnWidth(1, 420)
        self.files_table.cellDoubleClicked.connect(self._open_file_cell)
        files_card.add(self.files_table)
        frow = QHBoxLayout()
        frow.setSpacing(8)
        b_open = QPushButton("Open folder")
        b_open.setObjectName("Ghost")
        b_open.clicked.connect(self._open_folder)
        b_pdf = QPushButton("Open PDF")
        b_pdf.clicked.connect(lambda: self._open_kind("pdf"))
        b_csv = QPushButton("Open CSV")
        b_csv.setObjectName("Ghost")
        b_csv.clicked.connect(lambda: self._open_kind("csv"))
        b_json = QPushButton("Open JSON")
        b_json.setObjectName("Ghost")
        b_json.clicked.connect(lambda: self._open_kind("json"))
        self.btn_export_pdf = QPushButton("Export PDF only ...")
        self.btn_export_pdf.setObjectName("Ghost")
        self.btn_export_pdf.clicked.connect(self._export_pdf_only)
        for b in (b_open, b_pdf, b_csv, b_json, self.btn_export_pdf):
            frow.addWidget(b)
        frow.addStretch(1)
        files_card.add(_wrap(frow))
        self.file_note = QLabel("Double-click a row to open a file. Files are written to the output folder above.")
        self.file_note.setObjectName("Muted")
        self.file_note.setWordWrap(True)
        files_card.add(self.file_note)
        right.addWidget(files_card, 1)

        log_card = Card("Activity log")
        self.log = LogView()
        self.log.setMinimumHeight(110)
        log_card.add(self.log)
        right.addWidget(log_card, 1)

        cols.addLayout(right, 1)
        self.body.addLayout(cols, 1)

    # ------------------------------------------------------------------
    def _browse_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select report output folder", self.out_edit.text() or str(REPORTS_DIR))
        if d:
            self.out_edit.setText(d)

    def _auto_fields(self) -> None:
        st = self.state
        if not self.project_edit.text().strip():
            self.project_edit.setText(st.project_name or st.design.name or "Untitled project")
        if not self.analyst_edit.text().strip():
            self.analyst_edit.setText(st.analyst or "")

    def _extra(self) -> dict[str, Any]:
        st = self.state
        b = st.aero
        ex: dict[str, Any] = {}
        if b is not None:
            ex.update({"aero": b.result, "alpha_results": b.alpha_results, "velocity_results": b.velocity_results,
                       "spanwise": b.spanwise, "airfoil_shape": b.airfoil_shape, "panel": b.panel,
                       "winglet_rows": b.winglet_rows})
        if st.ai_report is not None:
            ex["ai_report"] = st.ai_report
        if st.optimization is not None:
            ex["optimization"] = st.optimization
        if st.cfd_summary is not None:
            ex["cfd_summary"] = st.cfd_summary
        if st.cfd_field is not None:
            ex["cfd_field"] = st.cfd_field
        return ex

    def _make_report(self) -> tuple[dict[str, Any], dict[str, Any]]:
        st = self.state
        b = st.aero
        r = b.result if b is not None else None
        rep = build_report(
            st.design, st.flight, r,
            alpha_results=b.alpha_results if b else None,
            velocity_results=b.velocity_results if b else None,
            spanwise=b.spanwise if b else None,
            airfoil_shape=b.airfoil_shape if b else None,
            panel=b.panel if b else None,
            winglet_rows=b.winglet_rows if b else None,
            ai_report=st.ai_report,
            ai_prediction=st.ai_prediction,
            ai_comparison=st.ai_comparison,
            optimization=st.optimization,
            cfd_summary=st.cfd_summary,
            project_name=self.project_edit.text().strip() or st.project_name or st.design.name or "Untitled project",
            title=self.title_edit.text().strip() or None,
            analyst=self.analyst_edit.text().strip() or st.analyst or "",
        )
        return rep, self._extra()

    def _build_bundle(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        out_dir = self.out_edit.text().strip() or str(REPORTS_DIR)
        stem = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in (self.stem_edit.text().strip() or "wingopt_report"))
        self.btn_build.setEnabled(False)
        set_banner(self.busy, f"Compiling report and rendering charts into {out_dir} ...", "info")
        self.state.set_status("Generating engineering report bundle ...")

        def job(progress: Any = None) -> dict[str, Any]:
            rep, extra = self._make_report()
            files = render_report_with_artifacts(rep, out_dir, stem, extra=extra)

            def save_to_db(rep2: dict[str, Any], files2: dict[str, str]) -> None:
                pass

            return {"report": rep, "files": files}

        w = Worker(job)
        w.finished_ok.connect(self._on_bundle_ready)
        w.failed.connect(self._on_bundle_failed)
        self._worker = w
        w.start()

    def _on_bundle_ready(self, result: dict[str, Any]) -> None:
        self.btn_build.setEnabled(True)
        rep = result["report"]
        files = result["files"]
        self.report = rep
        self._fill_sections(rep)
        self._fill_files(files)
        self.state.set_report(rep, files)
        try:
            self.state.store.save_report(self.state.project_id, rep.get("title", "WING-OPT AI report"), "bundle",
                                         files.get("pdf", ""), summary={"files": files, "stem": Path(files.get("pdf", "x")).stem})
        except Exception:  # noqa: BLE001
            pass
        self._append_log(f"[{datetime.now().strftime('%H:%M:%S')}] Report bundle exported: " + ", ".join(Path(v).name for v in files.values()))
        set_banner(self.busy, f"Report exported: {Path(files.get('pdf', '')).name} (PDF), "
                              f"{Path(files.get('csv', '')).name} (CSV), {Path(files.get('json', '')).name} (JSON) "
                              f"in {Path(files.get('pdf', '')).parent}.", "green")
        self.state.set_status("Engineering report bundle exported.")

    def _on_bundle_failed(self, text: str) -> None:
        self.btn_build.setEnabled(True)
        set_banner(self.busy, "Report generation failed: " + text.splitlines()[0], "red")
        self._append_log("ERROR " + text.splitlines()[0])

    def _export_pdf_only(self) -> None:
        if self.report is None:
            set_banner(self.busy, "Generate the report bundle first so chart data is available.", "amber")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export PDF report", str(Path(self.out_edit.text() or REPORTS_DIR) / "wingopt_report.pdf"),
                                              "PDF (*.pdf)")
        if not path:
            return
        from reports.generator import render_pdf, _build_charts
        try:
            rep, extra = self._make_report()
            charts = _build_charts(rep, extra)
            out = render_pdf(rep, path, chart_data=charts, extra=extra)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.busy, f"PDF export failed: {exc}", "red")
            return
        set_banner(self.busy, f"PDF exported to {out}", "green")

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        st = self.state
        if not self.project_edit.text().strip() or not self.project_edit.hasFocus():
            self.project_edit.setText(st.project_name or st.design.name or "Untitled project")
        if not self.analyst_edit.text().strip() or not self.analyst_edit.hasFocus():
            self.analyst_edit.setText(st.analyst or "")
        b = st.aero
        if b is not None and b.result is not None:
            r = b.result
            self.ev_aero.set("Yes", "", f"CL {r.cl:.3f} · CD {r.cd:.4f} · L/D {r.cl_cd:.2f} (preliminary)")
        else:
            self.ev_aero.set("No", "", "Run Aerodynamic Analysis")
        if st.ai_report:
            m = st.ai_report.get("metrics", {}) or {}
            r2 = sum(float(v.get("r2", 0.0)) for v in m.values()) / max(len(m), 1)
            self.ev_ai.set("Yes", "", f"{st.ai_report.get('model_id', st.ai_model_id)} · mean R² {r2:.3f}")
        else:
            self.ev_ai.set("No", "", "No model selected")
        if st.optimization:
            o = st.optimization
            if o.get("algorithm") == "nsga2":
                self.ev_opt.set("Yes", "", f"NSGA-II-lite · {len(o.get('front', []) or [])} Pareto points")
            else:
                self.ev_opt.set("Yes", "", f"{o.get('algorithm_label', o.get('algorithm'))} · best {o.get('best_objective')}")
        else:
            self.ev_opt.set("No", "", "No run stored")
        if st.cfd_summary:
            s = st.cfd_summary
            prov = str(s.get("provenance", ""))
            conv = str((s.get("convergence") or {}).get("assessment", ""))
            self.ev_cfd.set("Yes", "", f"{prov} · {conv}")
        else:
            self.ev_cfd.set("No", "", "No case / solver output")
        # provenance preview
        try:
            rep, _ = self._make_report()
            self._fill_sections(rep)
            self.prov_list.clear()
            for tag in rep.get("provenance_tags", []) or []:
                self.prov_list.addItem(f"  {tag}")
        except Exception as exc:  # noqa: BLE001
            self.prov_list.clear()
            self.prov_list.addItem(f"Preview error: {exc}")

    def _fill_sections(self, rep: dict[str, Any]) -> None:
        secs = rep.get("sections", []) or []
        self.sections_table.setRowCount(len(secs))
        for i, s in enumerate(secs):
            metrics = s.get("metrics") or []
            paras = s.get("paragraphs") or []
            charts = s.get("charts") or []
            has_table = bool(s.get("table") or s.get("tables"))
            bits = []
            if paras:
                bits.append(f"{len(paras)} note(s)")
            if metrics:
                bits.append(f"{len(metrics)} value(s)")
            if charts:
                bits.append(f"{len(charts)} chart(s)")
            if has_table:
                bits.append("table")
            vals = [f"{s.get('number', i + 1)}", str(s.get("title", "")), str(s.get("provenance", "")),
                    ", ".join(bits) or "-"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j == 0:
                    it.setTextAlignment(Qt.AlignCenter)
                self.sections_table.setItem(i, j, it)

    def _fill_files(self, files: dict[str, str]) -> None:
        self.files_table.setRowCount(0)
        self._files = dict(files)
        p_keys = [k for k in ("pdf", "csv", "json") if files.get(k)]
        self.files_table.setRowCount(len(p_keys))
        for i, k in enumerate(p_keys):
            p = Path(files[k])
            size = p.stat().st_size if p.exists() else 0
            for j, v in enumerate((k.upper(), p.name, f"{size / 1024:.1f} kB")):
                it = QTableWidgetItem(v)
                if j == 1:
                    it.setToolTip(str(p))
                if j == 2:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.files_table.setItem(i, j, it)
        self.file_note.setText(f"Folder: {self.out_edit.text().strip() or str(REPORTS_DIR)}  ·  "
                               "hover a file name for its full path, double-click to open.")
        self.file_note.setToolTip(str(self.out_edit.text().strip() or str(REPORTS_DIR)))

    def _selected_file(self, row: int) -> str | None:
        files = getattr(self, "_files", {}) or {}
        keys = [k for k in ("pdf", "csv", "json") if files.get(k)]
        if 0 <= row < len(keys):
            return files[keys[row]]
        return None

    def _open_file_cell(self, row: int, _col: int) -> None:
        p = self._selected_file(row)
        if p and Path(p).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def _open_kind(self, kind: str) -> None:
        files = getattr(self, "_files", {}) or {}
        p = files.get(kind)
        if p and Path(p).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))
        else:
            set_banner(self.busy, f"No {kind.upper()} file generated yet.", "amber")

    def _open_folder(self) -> None:
        d = self.out_edit.text().strip() or str(REPORTS_DIR)
        if Path(d).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))
        else:
            set_banner(self.busy, f"Folder does not exist yet: {d}", "amber")

    def _append_log(self, text: str) -> None:
        try:
            self.log.append_line(text)
        except RuntimeError:
            pass


def _wrap(layout: Any) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    w.setStyleSheet("background: transparent;")
    return w
