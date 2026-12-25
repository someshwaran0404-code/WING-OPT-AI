"""Aerodynamic Analysis workspace: preliminary polar, sweeps, spanwise load, winglets, airfoil panel."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from airfoils import database as afdb
from core.models import FlightCondition
from ui.pages.base import BasePage, dspin
from ui.widgets.common import Card, MetricTile, PlotPanel, banner, set_banner
from visualization import plots as P


class AeroAnalysisPage(BasePage):
    def __init__(self, state: Any) -> None:
        super().__init__(state, "Aerodynamic Analysis",
                         "Reduced-order preliminary aerodynamics: finite-wing lift slope, empirical drag build-up, "
                         "compressibility corrections, heuristic stall, Schrenk loading and semi-empirical winglet effects. "
                         "Outputs are engineering estimates - NOT CFD or wind-tunnel data.")
        self._build()
        self.state.flight_changed.connect(self.refresh_inputs)
        self.state.aero_changed.connect(self.refresh_results)
        self.state.design_changed.connect(self._on_design_changed)
        self.refresh_inputs()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        # ---- flight condition row ----
        fc_card = Card("Flight condition")
        row = QHBoxLayout()
        row.setSpacing(10)
        self.v_spin = dspin(1.0, 400.0, 20.0, 2, 0.5, " m/s")
        self.h_spin = dspin(0.0, 20000.0, 200.0, 0, 50.0, " m")
        self.aoa_spin = dspin(-15.0, 25.0, 5.0, 2, 0.25, " deg")
        for lab, w in (("Velocity", self.v_spin), ("Altitude", self.h_spin), ("Angle of attack", self.aoa_spin)):
            col = QVBoxLayout()
            l = QLabel(lab.upper())
            l.setObjectName("MetricLabel")
            col.addWidget(l)
            col.addWidget(w)
            row.addLayout(col)
        self.btn_run = QPushButton("Run preliminary analysis")
        self.btn_run.setObjectName("Primary")
        self.btn_run.setMinimumHeight(36)
        self.btn_run.clicked.connect(self._run)
        row.addWidget(self.btn_run, 0, Qt.AlignBottom)
        self.design_label = QLabel("")
        self.design_label.setObjectName("Muted")
        self.design_label.setWordWrap(True)
        row.addWidget(self.design_label, 1)
        fc_card.add(_wrap_row(row))
        self.banner_lbl = banner("Press 'Run preliminary analysis' to evaluate the current wing design and flight condition.", "info")
        fc_card.add(self.banner_lbl)
        self.body.addWidget(fc_card)

        # ---- KPI grid ----
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self.k_cl = MetricTile("Lift coefficient CL", "-", "-", accent=True)
        self.k_cd = MetricTile("Drag coefficient CD", "-", "-")
        self.k_ld = MetricTile("Lift-to-drag L/D", "-", "-", accent=True)
        self.k_lift = MetricTile("Lift force", "-", "N")
        self.k_drag = MetricTile("Drag force", "-", "N")
        self.k_stall = MetricTile("Stall margin (heuristic)", "-", "deg")
        self.k_cd0 = MetricTile("Profile CD0", "-", "-")
        self.k_cdi = MetricTile("Induced CDi", "-", "-")
        # Compact single row; detailed values are in the 'All quantities' tab.
        tiles = [self.k_cl, self.k_cd, self.k_ld, self.k_lift, self.k_drag, self.k_stall]
        for i, t in enumerate(tiles):
            grid.addWidget(t, 0, i)
        self.body.addLayout(grid)

        # ---- Tabs ----
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        # Tab 1: Polar & drag
        t1 = QWidget()
        l1 = QHBoxLayout(t1)
        l1.setContentsMargins(10, 10, 10, 10)
        l1.setSpacing(10)
        self.plot_alpha = PlotPanel(min_height=330)
        l1.addWidget(self.plot_alpha, 3)
        right1 = QVBoxLayout()
        right1.setSpacing(8)
        right1.addWidget(_section("Drag force breakdown"))
        self.plot_drag = PlotPanel(min_height=220)
        right1.addWidget(self.plot_drag, 1)
        self.alpha_note = QLabel("")
        self.alpha_note.setObjectName("Muted")
        self.alpha_note.setWordWrap(True)
        right1.addWidget(self.alpha_note)
        self.btn_refresh_plot = QPushButton("Info")
        self.btn_refresh_plot.setVisible(False)
        right1.addWidget(self.btn_refresh_plot)
        l1.addLayout(right1, 2)
        self.tabs.addTab(t1, "Polar && drag")

        # Tab 2: Velocity sweep
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        l2.setContentsMargins(10, 10, 10, 10)
        self.vel_note = QLabel("")
        self.vel_note.setObjectName("Muted")
        self.vel_note.setWordWrap(True)
        l2.addWidget(self.vel_note)
        self.plot_vel = PlotPanel(min_height=320)
        l2.addWidget(self.plot_vel, 1)
        self.tabs.addTab(t2, "Velocity sweep")
        self.tabs.setMinimumHeight(540)

        # Tab 3: Spanwise & winglets
        t3 = QWidget()
        l3 = QHBoxLayout(t3)
        l3.setContentsMargins(10, 10, 10, 10)
        l3.setSpacing(10)
        left3 = QVBoxLayout()
        left3.addWidget(_section("Spanwise loading (Schrenk approximation)"))
        self.plot_span = PlotPanel(min_height=270)
        left3.addWidget(self.plot_span, 1)
        left3.addWidget(_section("Winglet / tip-device trade study (semi-empirical, NOT CFD)"))
        self.wl_table = QTableWidget(0, 5)
        self.wl_table.setHorizontalHeaderLabels(["Configuration", "L/D", "Net L/D change %", "CDi reduction %", "Provenance"])
        self.wl_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.wl_table.verticalHeader().setVisible(False)
        self.wl_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.wl_table.setAlternatingRowColors(True)
        self.wl_table.setMinimumHeight(140)
        left3.addWidget(self.wl_table)
        l3.addLayout(left3, 3)
        right3 = QVBoxLayout()
        right3.addWidget(_section("Tip-device comparison"))
        self.plot_wl = PlotPanel(min_height=330)
        right3.addWidget(self.plot_wl, 1)
        l3.addLayout(right3, 2)
        self.tabs.addTab(t3, "Spanwise && winglets")

        # Tab 4: Airfoil & panel
        t4 = QWidget()
        l4 = QHBoxLayout(t4)
        l4.setContentsMargins(10, 10, 10, 10)
        l4.setSpacing(10)
        self.plot_airfoil = PlotPanel(min_height=300)
        l4.addWidget(self.plot_airfoil, 3)
        self.af_info = QLabel("")
        self.af_info.setObjectName("Mono")
        self.af_info.setWordWrap(True)
        self.af_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.af_info.setMinimumWidth(280)
        l4.addWidget(self.af_info, 1)
        self.tabs.addTab(t4, "Airfoil && inviscid panel")

        # Tab 5: numbers
        t5 = QWidget()
        l5 = QVBoxLayout(t5)
        l5.setContentsMargins(10, 10, 10, 10)
        self.numbers_table = QTableWidget(0, 4)
        self.numbers_table.setHorizontalHeaderLabels(["Quantity", "Value", "Unit", "Provenance class"])
        self.numbers_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.numbers_table.verticalHeader().setVisible(False)
        self.numbers_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.numbers_table.setAlternatingRowColors(True)
        l5.addWidget(self.numbers_table)
        self.tabs.addTab(t5, "All quantities")

        self.body.addWidget(self.tabs, 1)

    # ------------------------------------------------------------------
    def refresh_inputs(self) -> None:
        fc = self.state.flight
        self.v_spin.setValue(float(fc.velocity_ms))
        self.h_spin.setValue(float(fc.altitude_m))
        self.aoa_spin.setValue(float(fc.aoa_deg))
        d = self.state.design
        self.design_label.setText(f"<b style='color:#dbe4f3'>{d.name}</b> · airfoil {d.airfoil} · span {d.span_m:.2f} m · "
                                  f"root {d.root_chord_m:.2f} m · tip {d.tip_chord_m:.2f} m · sweep {d.sweep_deg:.1f} deg · "
                                  f"winglet {d.winglet_type}")

    def _on_design_changed(self) -> None:
        self.refresh_inputs()
        if self.state.aero is None:
            set_banner(self.banner_lbl, "Design changed. Run the preliminary analysis to update results.", "amber")

    def _run(self) -> None:
        fc = FlightCondition(float(self.v_spin.value()), float(self.h_spin.value()), float(self.aoa_spin.value()))
        errs = fc.validation_errors() if hasattr(fc, "validation_errors") else []
        if errs:
            set_banner(self.banner_lbl, "Invalid flight condition: " + "; ".join(errs), "red")
            return
        try:
            fc.validate()
        except Exception as exc:  # noqa: BLE001
            set_banner(self.banner_lbl, f"Invalid flight condition: {exc}", "red")
            return
        self.state.set_flight(fc)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.state.compute_aero()
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            set_banner(self.banner_lbl, f"Analysis failed: {exc}", "red")
            return
        QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------
    def refresh_results(self) -> None:
        bundle = self.state.aero
        if bundle is None or bundle.result is None:
            for t in (self.k_cl, self.k_cd, self.k_ld, self.k_lift, self.k_drag, self.k_cd0, self.k_cdi, self.k_stall):
                t.set("-")
            self.plot_alpha.clear("Run the preliminary analysis to see the polar.")
            self.plot_drag.clear()
            self.plot_vel.clear()
            self.plot_span.clear()
            self.plot_wl.clear()
            self.plot_airfoil.clear()
            self.wl_table.setRowCount(0)
            self.numbers_table.setRowCount(0)
            self.alpha_note.setText("")
            self.vel_note.setText("")
            self.af_info.setText("No airfoil data.")
            set_banner(self.banner_lbl, "No analysis results yet. Press 'Run preliminary analysis'.", "info")
            return
        r = bundle.result
        self.k_cl.set(f"{r.cl:.3f}", "-")
        self.k_cd.set(f"{r.cd:.4f}", "-", f"CD0 {r.cd0:.4f} · CDi {r.cdi:.4f} · CDwave {r.cd_wave:.4f}")
        self.k_ld.set(f"{r.cl_cd:.2f}", "-", "Preliminary estimate")
        self.k_lift.set(f"{r.lift_n:.1f}", "N", f"q = {r.dynamic_pressure_pa:.1f} Pa")
        self.k_drag.set(f"{r.drag_n:.2f}", "N", f"Mach {r.mach:.3f} · Re {r.reynolds:.2e}")
        self.k_cd0.set(f"{r.cd0:.4f}", "-", f"Oswald e {r.oswald_e:.3f}")
        self.k_cdi.set(f"{r.cdi:.4f}", "-", f"CL^2/(pi*AR*e)")
        self.k_stall.set(f"{r.stall_margin_deg:.1f}", "deg", f"alpha_stall ~ {r.alpha_stall_deg:.1f} deg · "
                         + ("STALLED (heuristic)" if r.stalled else "not stalled"))

        wl_txt = ""
        if r.winglet_estimate:
            we = r.winglet_estimate
            wl_txt = (f" Winglet '{we.get('label', we.get('config', ''))}': CDi reduction {we.get('cdi_reduction_pct', 0):.1f}%, "
                      f"net L/D change {we.get('net_ld_change_pct', 0):+.2f}% (semi-empirical estimate, NOT CFD).")
        design_snap = bundle.design_snapshot
        set_banner(self.banner_lbl,
                   f"Analysis for {design_snap.get('name', 'design')} at V={r.velocity_ms:.1f} m/s, h={r.altitude_m:.0f} m, "
                   f"AoA={r.aoa_deg:.1f} deg. Provenance: {r.provenance} (preliminary engineering estimate, NOT CFD).{wl_txt}"
                   + (" WARNING: heuristic stall flag active - post-stall numbers are not reliable." if r.stalled else ""),
                   "amber" if r.stalled else "info")

        # Figures
        self.plot_alpha.set_figure(P.plot_alpha_sweep(bundle.alpha_results))
        self.plot_drag.set_figure(P.plot_drag_breakdown(r))
        if bundle.alpha_results:
            best = max(bundle.alpha_results, key=lambda x: x.cl_cd if not x.stalled else -1e9)
            self.alpha_note.setText(
                f"Sweep {bundle.alpha_results[0].aoa_deg:.0f}..{bundle.alpha_results[-1].aoa_deg:.0f} deg. "
                f"Best non-stalled L/D = {best.cl_cd:.2f} at alpha = {best.aoa_deg:.1f} deg (CL = {best.cl:.3f}). "
                "Stall is a heuristic flag; post-stall values are not physically reliable."
            )
        else:
            self.alpha_note.setText("")
        if bundle.velocity_results:
            vs = bundle.velocity_results
            bestv = max(vs, key=lambda p: p[1].cl_cd if not p[1].stalled else -1e9)
            self.vel_note.setText(
                f"Velocity sweep {vs[0][0]:.1f}..{vs[-1][0]:.1f} m/s at fixed AoA = {r.aoa_deg:.1f} deg. "
                f"Best L/D = {bestv[1].cl_cd:.2f} at {bestv[0]:.1f} m/s. Wave drag rises once the critical Mach number "
                "(Korn relation) is exceeded; supersonic flow is not modelled."
            )
            self.plot_vel.set_figure(P.plot_velocity_sweep(vs))
        else:
            self.vel_note.setText("")
            self.plot_vel.clear()
        if bundle.spanwise:
            self.plot_span.set_figure(P.plot_spanwise_loading(bundle.spanwise))
        self.plot_wl.set_figure(P.plot_winglet_comparison(bundle.winglet_rows))
        self._fill_winglet_table(bundle.winglet_rows)

        shape = bundle.airfoil_shape
        panel = bundle.panel
        if shape is not None:
            self.plot_airfoil.set_figure(P.plot_airfoil(shape, panel))
            props = afdb.get_properties(shape.name) if shape.name in afdb.available_airfoil_names() else None
            lines = [f"<b style='color:#dbe4f3'>{shape.name}</b>",
                     f"thickness   {shape.thickness_ratio * 100:.2f} % c",
                     f"camber      {shape.max_camber * 100:.2f} % c @ {shape.camber_position:.2f} c",
                     f"source      {shape.source}"]
            if props is not None:
                lines += [
                    f"alpha0      {props.alpha0_deg:.2f} deg",
                    f"cl_alpha2D  {props.cl_alpha_2d:.2f} /rad",
                    f"cl_max 2D   {props.cl_max_2d:.2f} (estimate)",
                    f"cd0 ref     {props.cd0_ref:.4f} @ Re {props.reynolds_ref:.1e}",
                    f"laminar     {'yes' if props.laminar else 'no'}",
                ]
            if panel is not None:
                lines += ["", "<b style='color:#4cc9f0'>Inviscid panel method</b>",
                          f"alpha       {panel.alpha_deg:.2f} deg  ({panel.n_panels} panels)",
                          f"CL          {round(float(panel.cl), 4)}",
                          f"CD inviscid {round(float(panel.cd_inviscid), 5)}",
                          f"Cm (c/4)    {round(float(panel.cm_quarter), 4)}",
                          "Viscous drag and stall are NOT predicted by the panel method."]
            self.af_info.setText("<br>".join(lines))
        else:
            self.plot_airfoil.clear("Airfoil unavailable.")
            self.af_info.setText("Airfoil data unavailable.")

        self._fill_numbers()

    def _fill_winglet_table(self, rows: list[dict[str, Any]]) -> None:
        self.wl_table.setRowCount(len(rows))
        for i, rr in enumerate(rows):
            vals = [str(rr.get("label", "")), f"{float(rr.get('ld', 0.0)):.2f}",
                    f"{float(rr.get('net_ld_change_pct', 0.0)):+.2f}", f"{float(rr.get('cdi_reduction_pct', 0.0)):.1f}",
                    str(rr.get("provenance", ""))]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j in (1, 2, 3):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.wl_table.setItem(i, j, it)

    def _fill_numbers(self) -> None:
        r = self.state.aero.result  # type: ignore[union-attr]
        d = r.to_dict()
        labels = [
            ("Reference area", "area_m2", "m2", "geometry"), ("Aspect ratio", "aspect_ratio", "-", "geometry"),
            ("MAC", "mac_m", "m", "geometry"), ("Taper ratio", "taper_ratio", "-", "geometry"),
            ("Wing loading L/A", "wing_loading_n_m2", "N/m2", "preliminary model"),
            ("Reynolds number (MAC)", "reynolds", "-", "derived"),
            ("Mach number", "mach", "-", "derived"), ("Dynamic pressure", "dynamic_pressure_pa", "Pa", "ISA"),
            ("CL", "cl", "-", "preliminary model"), ("CD", "cd", "-", "preliminary model"),
            ("L/D", "cl_cd", "-", "preliminary model"), ("CD0", "cd0", "-", "preliminary model"),
            ("CDi", "cdi", "-", "preliminary model"), ("CDwave", "cd_wave", "-", "preliminary model"),
            ("Oswald e", "oswald_e", "-", "preliminary model"), ("Lift", "lift_n", "N", "preliminary model"),
            ("Drag", "drag_n", "N", "preliminary model"), ("CL_alpha", "cl_alpha_per_rad", "1/rad", "preliminary model"),
            ("Zero-lift alpha0", "alpha0_deg", "deg", "airfoil model"),
            ("Stall alpha (heuristic)", "alpha_stall_deg", "deg", "heuristic"),
            ("Stall margin", "stall_margin_deg", "deg", "derived"),
            ("CL_max wing (heuristic)", "cl_max_wing", "-", "heuristic"),
            ("Stalled", "stalled", "-", "heuristic"),
            ("Sweep correction applied", "swept_correction", "-", "model bookkeeping"),
            ("Compressibility applied", "compressibility_applied", "-", "model bookkeeping"),
        ]
        self.numbers_table.setRowCount(len(labels))
        for i, (name, key, unit, src) in enumerate(labels):
            v = d.get(key)
            if isinstance(v, bool):
                vt = "yes" if v else "no"
            elif isinstance(v, (int, float)):
                vt = f"{v:.4f}" if abs(v) < 1e4 else f"{v:.4e}"
            else:
                vt = str(v)
            for j, txt in enumerate((name, vt, unit, src)):
                it = QTableWidgetItem(txt)
                if j == 1:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.numbers_table.setItem(i, j, it)


def _section(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("CardTitle")
    return l


def _wrap_row(layout: QHBoxLayout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    w.setStyleSheet("background: transparent;")
    return w
