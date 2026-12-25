"""CFD workspace: OpenFOAM case generation, real solver execution, log parsing and field import."""
from __future__ import annotations

import os
from pathlib import Path
import re
from datetime import datetime, timezone
import threading
import traceback
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QSizePolicy, QTabWidget, QVBoxLayout, QWidget)

from cfd import openfoam as of
from core.models import FlightCondition, WingDesign
from geometry.wing import WingGeometry
from reports import export_report_bundle
from ui.pages.base import BasePage, form_layout, ispin
from ui.widgets.common import Card, LogView, MetricTile, PlotPanel, Worker, banner, set_banner
from visualization import plots as P

ASSESSMENT_LABELS = {
    "NO_SOLVER_OUTPUT": ("No solver output", "amber"),
    "SOLVER_FAILED_OR_INCOMPLETE": ("Solver failed / incomplete", "red"),
    "CONVERGED_BY_RESIDUAL_AND_FORCE_CRITERIA": ("Residual + force convergence criteria met", "green"),
    "RESIDUALS_LOW_FORCES_UNSTEADY": ("Residuals low, forces still drifting", "amber"),
    "RESIDUALS_LOW_NO_FORCE_CHECK": ("Residuals low, no force check", "amber"),
    "NOT_CONVERGED": ("Not converged", "red"),
}


class CFDPage(BasePage):
    def __init__(self, state: Any) -> None:
        super().__init__(state, "CFD (OpenFOAM)",
                         "Generate and run a steady incompressible RANS (simpleFoam, kOmegaSST) case around the "
                         "triangulated wing. Every number shown is parsed from real solver files; when no solver "
                         "has run, the page says so explicitly. Auto-generated meshes are single-level snappyHexMesh "
                         "without prism layers - verify mesh independence before engineering use.")
        self._worker: Worker | None = None
        self._stop_event: threading.Event | None = None
        self._log_pos: dict[str, int] = {}
        self.install = of.detect_openfoam()
        self._build()
        self.state.cfd_changed.connect(self.refresh)
        self.state.design_changed.connect(self._refresh_target)
        self.state.flight_changed.connect(self._refresh_target)
        self._refresh_install()
        self._refresh_target()
        self._refresh_cases()
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        cols = QHBoxLayout()
        cols.setSpacing(12)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        ll.setSpacing(10)

        # Installation
        inst_card = Card("OpenFOAM installation")
        self.inst_label = QLabel("")
        self.inst_label.setWordWrap(True)
        self.inst_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        inst_card.add(self.inst_label)
        ib = QHBoxLayout()
        ib.setSpacing(8)
        self.btn_detect = QPushButton("Re-detect")
        self.btn_detect.setObjectName("Ghost")
        self.btn_detect.clicked.connect(self._redetect)
        ib.addWidget(self.btn_detect)
        ib.addStretch(1)
        inst_card.add(_wrap(ib))
        ll.addWidget(inst_card)

        # Setup
        setup_card = Card("Case setup (from current design && flight)")
        self.target_label = QLabel("")
        self.target_label.setObjectName("Muted")
        self.target_label.setWordWrap(True)
        setup_card.add(self.target_label)
        form = form_layout()
        self.name_edit = QLineEdit("uav_wing")
        self.end_spin = ispin(10, 20000, 300, 10, " it")
        self.write_spin = ispin(0, 20000, 0, 50, " it")
        self.cpc_spin = ispin(1, 20, 3) if False else None  # placeholder (float handled below)
        from PySide6.QtWidgets import QDoubleSpinBox
        self.cpc_spin = QDoubleSpinBox()
        self.cpc_spin.setRange(0.5, 20.0)
        self.cpc_spin.setSingleStep(0.5)
        self.cpc_spin.setDecimals(1)
        self.cpc_spin.setValue(3.0)
        self.smin_spin = ispin(0, 4, 2)
        self.smax_spin = ispin(0, 4, 3)
        self.reg_spin = ispin(0, 3, 1)
        self.span_spin = ispin(11, 121, 41)
        self.chord_spin = ispin(21, 200, 80)
        self.runtime_spin = ispin(10, 86400, 3600, 60, " s")
        form.addRow("Case name", self.name_edit)
        form.addRow("SIMPLE iterations (endTime)", self.end_spin)
        form.addRow("Write interval (0 = auto)", self.write_spin)
        form.addRow("Background cells / chord", self.cpc_spin)
        form.addRow("Surface min / max level", _pair(self.smin_spin, self.smax_spin))
        form.addRow("Region refinement level", self.reg_spin)
        form.addRow("STL span sections", self.span_spin)
        form.addRow("STL chord points", self.chord_spin)
        form.addRow("Max solver runtime", self.runtime_spin)
        setup_card.add(form)
        self.setup_banner = banner("A generated case is a ready-to-run OpenFOAM setup. Until simpleFoam finishes, "
                                   "no CFD result exists.", "info")
        setup_card.add(self.setup_banner)
        ab = QGridLayout()
        ab.setHorizontalSpacing(8)
        ab.setVerticalSpacing(8)
        self.btn_generate = QPushButton("Generate case")
        self.btn_generate.setObjectName("Primary")
        self.btn_generate.clicked.connect(self._generate)
        self.btn_run = QPushButton("Run solver chain")
        self.btn_run.setObjectName("Primary")
        self.btn_run.clicked.connect(self._run_solver)
        self.btn_cancel = QPushButton("Stop run")
        self.btn_cancel.setObjectName("Danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_run)
        self.btn_refresh = QPushButton("Refresh results")
        self.btn_refresh.clicked.connect(self._refresh_results)
        self.btn_open = QPushButton("Open case folder")
        self.btn_open.setObjectName("Ghost")
        self.btn_open.clicked.connect(self._open_case)
        self.btn_export = QPushButton("Export CFD summary JSON")
        self.btn_export.setObjectName("Ghost")
        self.btn_export.clicked.connect(self._export_summary)
        for i, b in enumerate((self.btn_generate, self.btn_run, self.btn_cancel, self.btn_refresh, self.btn_open, self.btn_export)):
            ab.addWidget(b, i // 2, i % 2)
        setup_card.add(_wrap(ab))
        self.busy = banner("Idle.", "info")
        setup_card.add(self.busy)
        ll.addWidget(setup_card)

        # Existing cases
        cases_card = Card("Generated cases")
        self.cases_list = QListWidget()
        self.cases_list.setMaximumHeight(110)
        self.cases_list.itemDoubleClicked.connect(lambda _it: self._load_selected_case())
        cases_card.add(self.cases_list)
        cb = QHBoxLayout()
        cb.setSpacing(8)
        b_load = QPushButton("Load case")
        b_load.clicked.connect(self._load_selected_case)
        b_del = QPushButton("Delete case folder")
        b_del.setObjectName("Danger")
        b_del.clicked.connect(self._delete_case)
        cb.addWidget(b_load)
        cb.addWidget(b_del)
        cb.addStretch(1)
        cases_card.add(_wrap(cb))
        ll.addWidget(cases_card)
        ll.addStretch(1)
        left.setFixedWidth(410)
        cols.addWidget(left, 0)

        # ---------------- Right ----------------
        right = QVBoxLayout()
        right.setSpacing(10)
        self.status_banner = banner("No case selected.", "info")
        right.addWidget(self.status_banner)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.k_cl = MetricTile("CFD CL (final sample)", "-", "-", accent=True)
        self.k_cd = MetricTile("CFD CD (final sample)", "-", "-", accent=True)
        self.k_ld = MetricTile("CFD L/D", "-", "-", accent=True)
        self.k_lift = MetricTile("CFD lift force", "-", "N")
        self.k_drag = MetricTile("CFD drag force", "-", "N")
        self.k_iters = MetricTile("Iterations / mesh cells", "-", "-")
        for i, t in enumerate((self.k_cl, self.k_cd, self.k_ld, self.k_lift, self.k_drag, self.k_iters)):
            grid.addWidget(t, i // 3, i % 3)
        right.addLayout(grid)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setMinimumHeight(560)

        # Tab: status
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        l1.setContentsMargins(10, 10, 10, 10)
        l1.setSpacing(8)
        self.info_label = QLabel("")
        self.info_label.setObjectName("Mono")
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.info_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        l1.addWidget(self.info_label)
        self.log_view = LogView()
        self.log_view.setMinimumHeight(200)
        l1.addWidget(self.log_view, 1)
        self.tabs.addTab(t1, "Solver status && log")

        # Tab: plots
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        l2.setContentsMargins(10, 10, 10, 10)
        l2.setSpacing(8)
        self.res_note = QLabel("")
        self.res_note.setObjectName("Muted")
        self.res_note.setWordWrap(True)
        l2.addWidget(self.res_note)
        self.plot_res = PlotPanel(min_height=200)
        self.plot_force = PlotPanel(min_height=200)
        l2.addWidget(self.plot_res, 1)
        l2.addWidget(self.plot_force, 1)
        self.tabs.addTab(t2, "Residuals && forces")

        # Tab: field
        t3 = QWidget()
        l3 = QHBoxLayout(t3)
        l3.setContentsMargins(10, 10, 10, 10)
        l3.setSpacing(10)
        self.plot_field = PlotPanel(min_height=300)
        l3.addWidget(self.plot_field, 3)
        fcol = QVBoxLayout()
        fcol.addWidget(_section("Field data (real solver / imported only)"))
        self.field_info = QLabel("No field imported. After a solver run use 'Load Cp field from case' "
                                 "(requires ASCII fields and postProcess writeCellCentres), or import a CSV with "
                                 "columns x, y, z, cp.")
        self.field_info.setObjectName("Muted")
        self.field_info.setWordWrap(True)
        fcol.addWidget(self.field_info)
        self.btn_load_field = QPushButton("Load Cp field from case")
        self.btn_load_field.clicked.connect(self._load_field_from_case)
        self.btn_import_csv = QPushButton("Import field CSV ...")
        self.btn_import_csv.setObjectName("Ghost")
        self.btn_import_csv.clicked.connect(self._import_field_csv)
        fcol.addWidget(self.btn_load_field)
        fcol.addWidget(self.btn_import_csv)
        fcol.addStretch(1)
        l3.addLayout(fcol, 1)
        self.tabs.addTab(t3, "Field")

        right.addWidget(self.tabs, 1)
        cols.addLayout(right, 1)
        self.body.addLayout(cols, 1)

    # ------------------------------------------------------------------
    def _refresh_install(self) -> None:
        inst = self.install
        if inst.available:
            self.inst_label.setText(
                f"<span style='color:#2ec4b6'><b>OpenFOAM {inst.version} detected</b></span> (native Windows toolchain)<br>"
                f"Root: {inst.root}<br>Bin: {inst.bin_dir}<br>"
                f"Executables: {', '.join(sorted(inst.executables))}<br>"
                f"<span style='color:#8ea0bd'>{inst.message}</span>")
        else:
            self.inst_label.setText(
                f"<span style='color:#f4a261'><b>OpenFOAM not available</b></span><br>{inst.message}")
            for w in (self.btn_run, self.btn_refresh, self.btn_load_field):
                w.setEnabled(False)
        self.btn_run.setEnabled(inst.available)

    def _redetect(self) -> None:
        self.install = of.detect_openfoam()
        self.btn_run.setEnabled(self.install.available)
        self.btn_refresh.setEnabled(self.install.available)
        self.btn_load_field.setEnabled(self.install.available)
        self._refresh_install()
        set_banner(self.busy, "OpenFOAM re-detection complete.", "green" if self.install.available else "amber")

    def _refresh_target(self) -> None:
        d = self.state.design
        fc = self.state.flight
        geo = WingGeometry(d)
        self.target_label.setText(
            f"Design <b style='color:#dbe4f3'>{d.name}</b> ({d.airfoil}, winglet {d.winglet_type}) · S = {geo.area:.4f} m2, "
            f"MAC = {geo.mac:.4f} m · V = {fc.velocity_ms:.2f} m/s, h = {fc.altitude_m:.0f} m, AoA = {fc.aoa_deg:.2f} deg")

    # ------------------------------------------------------------------
    def _settings(self) -> of.CFDSettings:
        return of.CFDSettings(
            name=self.name_edit.text().strip() or "wing",
            end_time=int(self.end_spin.value()), write_interval=int(self.write_spin.value()),
            cells_per_chord=float(self.cpc_spin.value()), surface_min_level=int(self.smin_spin.value()),
            surface_max_level=int(self.smax_spin.value()), region_level=int(self.reg_spin.value()),
            n_span_sections=int(self.span_spin.value()), n_chord_points=int(self.chord_spin.value()),
            max_runtime_s=int(self.runtime_spin.value()),
        ).resolved()

    def _generate(self) -> None:
        try:
            st = self._settings()
            WingGeometry(self.state.design)
            self.state.flight.validate()
        except Exception as exc:  # noqa: BLE001
            set_banner(self.busy, f"Invalid case setup: {exc}", "red")
            return
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", st.name).strip("_") or "wing"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        case_dir = of.CFD_DIR / f"{safe}_{stamp}"
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            case = of.generate_case(case_dir, self.state.design, self.state.flight, st, overwrite=False)
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            set_banner(self.busy, f"Case generation failed: {exc}", "red")
            return
        QApplication.restoreOverrideCursor()
        summary = of.summarize_case(case.case_dir)
        self.state.set_cfd(case_dir=case.case_dir, summary=summary)
        try:
            self.state.store.save_cfd_run(self.state.project_id, st.name, case.case_dir, summary.get("provenance", ""),
                                          summary=summary, data={"meta": case.meta, "summary": summary})
        except Exception:  # noqa: BLE001
            pass
        self._refresh_cases()
        set_banner(self.busy, f"Case generated at {case.case_dir}. Status: {summary.get('provenance')} "
                              f"(no solver output yet). Press 'Run solver chain' to execute OpenFOAM.", "info")
        self._append_log(f"[{datetime.now().strftime('%H:%M:%S')}] Generated case: {case.case_dir}")
        self._append_log(f"  STL triangles: {case.meta['stl']['triangles']}, background cells: "
                         f"{case.meta['domain']['background_cells_total']}, pitch: {case.meta['stl']['pitch_deg']} deg")
        self.tabs.setCurrentIndex(0)

    def _run_solver(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        inst = of.detect_openfoam()
        self.install = inst
        self._refresh_install()
        if not self.install.available:
            set_banner(self.busy, "OpenFOAM is not available on this machine. Case generation/export still works, "
                                  "but the solver cannot be run.", "amber")
            return
        case_dir = self.state.cfd_case_dir
        if not case_dir or not Path(case_dir).exists():
            set_banner(self.busy, "Generate or load a case first.", "amber")
            return
        st = self._settings()
        self._stop_event = threading.Event()
        self.btn_run.setEnabled(False)
        self.btn_generate.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        set_banner(self.busy, "Starting OpenFOAM chain: blockMesh -> snappyHexMesh -> checkMesh -> simpleFoam ...", "info")
        self._append_log(f"=== Running OpenFOAM {self.install.version} in {case_dir} ===")

        def job(progress: Any = None) -> dict[str, Any]:
            def cb(info: dict[str, Any]) -> None:
                if progress:
                    progress(info)
            steps = ("blockMesh", "snappyHexMesh", "checkMesh", "simpleFoam")
            run = of.run_case(case_dir, install=inst, steps=steps, stop_event=self._stop_event, progress=cb,
                              max_runtime_s=int(st.max_runtime_s))
            summary = of.summarize_case(case_dir)
            return {"run": run, "summary": summary}

        w = Worker(job, pass_progress=True)
        w.progress.connect(self._on_solver_progress)
        w.finished_ok.connect(self._on_solver_done)
        w.failed.connect(self._on_solver_failed)
        self._worker = w
        self._log_pos = {}
        w.start()

    def _cancel_run(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        set_banner(self.busy, "Stop requested - terminating the running solver process ...", "amber")

    def _on_solver_progress(self, info: Any) -> None:
        if not isinstance(info, dict):
            return
        ev = info.get("event")
        step = info.get("step", "")
        if ev == "step_start":
            self._append_log(f"--- {step} started ---")
            set_banner(self.busy, f"Running {step} ...", "info")
        elif ev == "step_progress":
            el = float(info.get("elapsed_s", 0.0))
            it = info.get("iteration")
            self._tail_log(step)
            if step == "simpleFoam":
                txt = f"simpleFoam running ... iteration {it if it is not None else '?'} ({el:.0f} s elapsed)"
            else:
                txt = f"{step} running ... ({el:.0f} s elapsed)"
            set_banner(self.busy, txt, "info")
        elif ev == "step_end":
            ok = bool(info.get("ok"))
            dt = float(info.get("duration_s", 0.0))
            self._tail_log(step)
            self._append_log(f"--- {step} {'finished OK' if ok else 'FAILED'} rc={info.get('returncode')} in {dt:.1f} s ---")
            if not ok:
                set_banner(self.busy, f"{step} failed (rc={info.get('returncode')}). See the log below.", "red")

    def _tail_log(self, step: str, max_chars: int = 1500) -> None:
        case_dir = self.state.cfd_case_dir
        if not case_dir:
            return
        p = Path(case_dir) / "logs" / f"{step}.log"
        if not p.exists():
            return
        try:
            size = p.stat().st_size
            start = self._log_pos.get(step, 0)
            if size <= start:
                return
            with p.open("rb") as fh:
                fh.seek(start)
                chunk = fh.read(min(size - start, max_chars)).decode("utf-8", errors="replace")
            consumed = len(chunk.encode("utf-8", errors="replace"))
            self._log_pos[step] = start + consumed if consumed == max_chars else size
            lines = [ln for ln in chunk.splitlines() if ln.strip()]
            for ln in lines:
                if ln.startswith("# WING-OPT"):
                    continue
                self._append_log(ln[:220])
        except Exception:  # noqa: BLE001
            pass

    def _on_solver_done(self, result: dict[str, Any]) -> None:
        run = result.get("run", {})
        summary = result.get("summary", {})
        self.btn_run.setEnabled(True)
        self.btn_generate.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.state.set_cfd(summary=summary)
        try:
            self.state.store.save_cfd_run(self.state.project_id, summary.get("name", "case"), summary.get("case_dir", ""),
                                          summary.get("provenance", ""), summary=summary, data={"summary": summary})
        except Exception:  # noqa: BLE001
            pass
        ok = bool(run.get("ok"))
        conv = summary.get("convergence", {})
        lvl = "green" if ok and str(conv.get("assessment", "")).startswith("CONVERGED") else ("amber" if ok else "red")
        set_banner(self.busy,
                   f"Solver chain {'completed' if ok else 'stopped/failed'} in {run.get('runtime_s', 0):.1f} s. "
                   f"Provenance: {summary.get('provenance')}. Convergence assessment: {conv.get('assessment')}. "
                   + (run.get("message") or ""), lvl)
        self._append_log(f"=== Run complete: ok={ok}, {run.get('runtime_s', 0):.1f} s, provenance={summary.get('provenance')} ===")
        if summary.get("coefficients"):
            c = summary["coefficients"]
            self._append_log(f"    Final Cl={c.get('cl')}, Cd={c.get('cd')}, CmPitch={c.get('cm_pitch')}")
        self._refresh_cases()
        self.refresh()

    def _on_solver_failed(self, text: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_generate.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._append_log("ERROR: " + text.splitlines()[0])
        set_banner(self.busy, "Solver run error: " + text.splitlines()[0], "red")

    # ------------------------------------------------------------------
    def _refresh_results(self) -> None:
        case_dir = self.state.cfd_case_dir
        if not case_dir or not Path(case_dir).exists():
            set_banner(self.busy, "No case directory selected.", "amber")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            summary = of.summarize_case(case_dir)
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            set_banner(self.busy, f"Could not read case results: {exc}", "red")
            return
        QApplication.restoreOverrideCursor()
        self.state.set_cfd(summary=summary)
        conv = summary.get("convergence", {})
        lvl = "green" if str(conv.get("assessment", "")).startswith("CONVERGED") else (
            "amber" if summary.get("provenance") != "OPENFOAM_RUN_FAILED_OR_INCOMPLETE" else "red")
        set_banner(self.busy, f"Case refreshed. Provenance: {summary.get('provenance')} · {conv.get('assessment')}.", lvl)

    def _open_case(self) -> None:
        case_dir = self.state.cfd_case_dir
        if case_dir and Path(case_dir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(case_dir)))
        else:
            set_banner(self.busy, "No case folder to open.", "amber")

    def _export_summary(self) -> None:
        s = self.state.cfd_summary
        if not s:
            set_banner(self.busy, "Nothing to export - load or generate a case first.", "amber")
            return
        import json
        path, _ = QFileDialog.getSaveFileName(self, "Export CFD summary", str(Path.home() / "cfd_summary.json"), "JSON (*.json)")
        if not path:
            return
        Path(path).write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
        set_banner(self.busy, f"CFD summary exported to {path}", "green")

    # ------------------------------------------------------------------
    def _refresh_cases(self) -> None:
        self.cases_list.clear()
        for c in of.list_cases():
            meta = c.get("meta", {})
            item = QListWidgetItem(f"{meta.get('name', c['name'])} · {meta.get('provenance', '?')} · {c['created_at'][:16].replace('T', ' ')}")
            item.setData(Qt.UserRole, c["case_dir"])
            self.cases_list.addItem(item)
        if not self.cases_list.count():
            self.cases_list.addItem("No generated cases yet (data/cfd).")

    def _load_selected_case(self) -> None:
        it = self.cases_list.currentItem()
        if it is None or it.data(Qt.UserRole) is None:
            return
        case_dir = str(it.data(Qt.UserRole))
        try:
            summary = of.summarize_case(case_dir)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.busy, f"Could not load case: {exc}", "red")
            return
        self.state.cfd_case_dir = case_dir
        self.state.set_cfd(case_dir=case_dir, summary=summary)
        try:
            meta = of.load_case_meta(case_dir)
            if meta.get("settings"):
                st = meta["settings"]
                self.name_edit.setText(str(meta.get("name", "wing")))
                for spin, key in ((self.end_spin, "end_time"), (self.write_spin, "write_interval"), (self.smin_spin, "surface_min_level"),
                                  (self.smax_spin, "surface_max_level"), (self.reg_spin, "region_level"),
                                  (self.span_spin, "n_span_sections"), (self.chord_spin, "n_chord_points"),
                                  (self.runtime_spin, "max_runtime_s")):
                    if st.get(key) is not None:
                        spin.setValue(int(st[key]))
                if st.get("cells_per_chord") is not None:
                    self.cpc_spin.setValue(float(st["cells_per_chord"]))
        except Exception:  # noqa: BLE001
            pass
        set_banner(self.busy, f"Loaded case '{summary.get('name')}' ({summary.get('provenance')}).", "info")

    def _delete_case(self) -> None:
        import shutil
        it = self.cases_list.currentItem()
        if it is None or it.data(Qt.UserRole) is None:
            return
        case_dir = Path(str(it.data(Qt.UserRole)))
        if QMessageBox.question(self, "Delete case folder", f"Delete case folder and all its results?\n{case_dir}",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            shutil.rmtree(case_dir)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.busy, f"Delete failed: {exc}", "red")
            return
        if self.state.cfd_case_dir and Path(self.state.cfd_case_dir) == case_dir:
            self.state.cfd_case_dir = None
            self.state.cfd_summary = None
            self.state.cfd_field = None
            self.state.cfd_changed.emit()
        self._refresh_cases()
        set_banner(self.busy, f"Deleted case folder {case_dir.name}.", "info")

    # ------------------------------------------------------------------
    def _load_field_from_case(self) -> None:
        case_dir = self.state.cfd_case_dir
        if not case_dir:
            set_banner(self.busy, "No case loaded.", "amber")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self.btn_load_field.setEnabled(False)
        set_banner(self.busy, "Reading cell field from the OpenFOAM case (running postProcess writeCellCentres if needed) ...", "info")

        def job() -> dict[str, Any]:
            return of.import_openfoam_field(case_dir, "cp")

        w = Worker(job)
        w.finished_ok.connect(self._on_field_loaded)
        w.failed.connect(self._on_field_failed)
        self._worker = w
        w.start()

    def _on_field_loaded(self, field: dict[str, Any]) -> None:
        self.btn_load_field.setEnabled(self.install.available)
        self.state.set_cfd(field=field)
        set_banner(self.busy, f"Loaded Cp field: {field.get('n')} cells at t={field.get('time')} (source: {field.get('source')}).", "green")

    def _on_field_failed(self, text: str) -> None:
        self.btn_load_field.setEnabled(self.install.available)
        set_banner(self.busy, "Field import failed: " + text.splitlines()[0], "red")

    def _import_field_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import field CSV", str(Path.home()), "CSV (*.csv);;All files (*.*)")
        if not path:
            return
        try:
            field = of.import_field_csv(path)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.busy, f"Field CSV import failed: {exc}", "red")
            return
        self.state.set_cfd(field=field)
        set_banner(self.busy, f"Imported {field['n']} points from '{Path(path).name}' (~{field.get('value_key')}). "
                              "Source: user CSV (origin not verified).", "green")

    # ------------------------------------------------------------------
    def _append_log(self, text: str) -> None:
        try:
            self.log_view.append_line(text)
        except RuntimeError:
            pass

    def refresh(self) -> None:
        case_dir = self.state.cfd_case_dir
        s = self.state.cfd_summary
        field = self.state.cfd_field
        if not s:
            for t in (self.k_cl, self.k_cd, self.k_ld, self.k_lift, self.k_drag, self.k_iters):
                t.set("-")
            self.status_banner.setText("No CFD case loaded. Set up a case on the left and press 'Generate case'.")
            _restyle(self.status_banner, "info")
            self.info_label.setText("No case data.")
            self.plot_res.clear("No solver residuals available.")
            self.plot_force.clear("No force-coefficient history available.")
            self.res_note.setText("")
        else:
            coef = s.get("coefficients")
            dim = s.get("dimensional")
            mesh = s.get("mesh", {}) or {}
            conv = s.get("convergence", {}) or {}
            if coef:
                self.k_cl.set(f"{float(coef.get('cl', float('nan'))):.4f}", "-")
                self.k_cd.set(f"{float(coef.get('cd', float('nan'))):.5f}", "-")
                self.k_ld.set(f"{float((dim or {}).get('ld', float('nan'))):.2f}", "-")
                self.k_lift.set(f"{float((dim or {}).get('lift_n', float('nan'))):.1f}", "N")
                self.k_drag.set(f"{float((dim or {}).get('drag_n', float('nan'))):.2f}", "N")
            else:
                for t in (self.k_cl, self.k_cd, self.k_ld, self.k_lift, self.k_drag):
                    t.set("-")
            cells = mesh.get("cells")
            self.k_iters.set(f"{s.get('iterations', 0)} / {cells if cells is not None else '-'}", "-",
                             f"mesh_ok: {mesh.get('mesh_ok')}")
            label, lvl = ASSESSMENT_LABELS.get(str(conv.get("assessment", "")), (str(conv.get("assessment", "")), "amber"))
            prov = str(s.get("provenance", ""))
            self.status_banner.setText(f"{prov} · {label}. {conv.get('text', '')}")
            _restyle(self.status_banner, lvl)
            self.info_label.setText(self._info_text(s))
            # residual & force plots
            res = s.get("residuals", {}) or {}
            if res.get("iterations") and res.get("data"):
                self.plot_res.set_figure(P.plot_cfd_residuals(res["iterations"], res["data"]))
                fr = s.get("residual_final", {}) or {}
                self.res_note.setText(f"Final initial residuals: " + ", ".join(f"{k}={v:.2e}" for k, v in fr.items())
                                      + f" · end reason: {s.get('residual_end_reason', 'n/a')} · "
                                        f"iterations: {s.get('iterations', 0)}")
            else:
                self.plot_res.clear("No solver residual data (simpleFoam has not written a log for this case).")
                self.res_note.setText("")
            fh = s.get("force_history")
            if fh and fh.get("time"):
                self.plot_force.set_figure(_force_history_fig(fh))
            else:
                self.plot_force.clear("No force-coefficient history (solver has not produced coefficient.dat).")
        # field
        if field:
            key = field.get("value_key", "cp")
            try:
                self.plot_field.set_figure(P.plot_cfd_field(field, key))
            except Exception as exc:  # noqa: BLE001
                self.plot_field.clear(f"Field plot error: {exc}")
            vals = field.get(key, [])
            rng = f"{min(vals):.4g} .. {max(vals):.4g}" if vals else "n/a"
            self.field_info.setText(
                f"<b style='color:#dbe4f3'>{field.get('name', 'field')}</b> · {len(vals)} cells · {key} range {rng}<br>"
                f"Source: {field.get('source')} · provenance {field.get('provenance')}<br>{field.get('note', '')}")
        else:
            self.plot_field.clear("No field loaded.")
            self.field_info.setText("No field imported. After a solver run use 'Load Cp field from case' "
                                    "(requires ASCII fields and postProcess writeCellCentres), or import a CSV with "
                                    "columns x, y, z, cp.")

    def _info_text(self, s: dict[str, Any]) -> str:
        flow = s.get("flow", {}) or {}
        ref = s.get("reference", {}) or {}
        mesh = s.get("mesh", {}) or {}
        coef = s.get("coefficients") or {}
        run = s.get("run") or {}
        lines = [
            f"Case: {s.get('name')}   Dir: {s.get('case_dir')}",
            f"Generated: {s.get('generated_at')}   Provenance: {s.get('provenance')}",
            f"Flow: V={flow.get('velocity_ms', 0):.2f} m/s, rho={flow.get('rho_kg_m3', 0):.4f} kg/m3, "
            f"nu={flow.get('nu_m2_s', 0):.3e} m2/s, q={flow.get('dynamic_pressure_pa', 0):.1f} Pa, "
            f"AoA={flow.get('aoa_deg', 0):.2f} deg, Re_MAC={flow.get('reynolds_mac', 0):.2e}",
            f"Reference: Aref={ref.get('area_m2', 0):.4f} m2, lRef(MAC)={ref.get('mac_m', 0):.4f} m, "
            f"CofR={ref.get('CofR')}, liftDir=+z, dragDir=+x, freestream along +x",
            f"Mesh: checkMesh OK={mesh.get('mesh_ok')}, cells={mesh.get('cells')}, faces={mesh.get('faces')}, "
            f"points={mesh.get('points')}, max non-ortho={mesh.get('max_non_orthogonality')}, "
            f"max skewness={mesh.get('max_skewness')}, min volume={mesh.get('min_volume')}",
            f"Solver: simpleFoam (steady incompressible RANS, kOmegaSST, wall functions, no prism layers)",
            f"Last run: ok={run.get('ok') if run else 'not run'}, runtime={run.get('runtime_s') if run else '-'} s, "
            f"iterations recorded={s.get('iterations', 0)}, end={s.get('residual_end_reason', 'n/a')}",
        ]
        if coef:
            lines.append(
                f"Coefficients (final sample t={coef.get('final_time')}, {coef.get('n_samples')} samples): "
                f"Cl={coef.get('cl'):.5f} (pressure {coef.get('cl_pressure'):.5f}, viscous {coef.get('cl_friction'):.5f}), "
                f"Cd={coef.get('cd'):.5f} (pressure {coef.get('cd_pressure'):.5f}, viscous {coef.get('cd_friction'):.5f}), "
                f"CmPitch={coef.get('cm_pitch'):.5f}")
            dim = s.get("dimensional") or {}
            lines.append(f"Dimensional: lift={dim.get('lift_n'):.3f} N, drag={dim.get('drag_n'):.3f} N, L/D={dim.get('ld'):.3f}")
            fs = s.get("force_stability") or {}
            if fs:
                lines.append(f"Force stability (last {fs.get('window_samples')} samples): CL range {fs.get('cl_range_pct'):.3f}%, "
                             f"CD range {fs.get('cd_range_pct'):.3f}%")
        else:
            lines.append("No force coefficients found. No CFD result exists yet for this case.")
        lines.append(f"Files: coefficient.dat={(coef or {}).get('file', 'n/a')}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def _restyle(lbl: QLabel, level: str) -> None:
    set_banner(lbl, lbl.text(), level)


def _force_history_fig(fh: dict[str, Any]) -> Any:
    from visualization.plots import new_figure, C_CYAN, C_AMBER
    fig, axes = new_figure((8.4, 3.2), 1, 2)
    ax1, ax2 = axes.ravel()
    t = fh.get("time", [])
    ax1.plot(t, fh.get("cl", []), color=C_CYAN, lw=1.8)
    ax1.set_title("Force coefficient history: CL")
    ax1.set_xlabel("SIMPLE iteration")
    ax1.set_ylabel("CL")
    ax2.plot(t, fh.get("cd", []), color=C_AMBER, lw=1.8)
    ax2.set_title("Force coefficient history: CD")
    ax2.set_xlabel("SIMPLE iteration")
    ax2.set_ylabel("CD")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.20, wspace=0.30)
    return fig


def _pair(a: QWidget, b: QWidget) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    h.addWidget(a)
    h.addWidget(b)
    return w


def _section(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("CardTitle")
    l.setWordWrap(True)
    return l


def _wrap(layout: Any) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    w.setStyleSheet("background: transparent;")
    return w


def _scroll(content: QWidget, min_width: int = 0) -> Any:
    from ui.pages.base import scroll_area
    return scroll_area(content, min_width=min_width)
