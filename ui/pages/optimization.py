"""Optimization workspace: constrained single- and multi-objective wing optimisation."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from core.models import FlightCondition, WingDesign
from optimization.algorithms import run_bayesian, run_de, run_ga
from optimization.multiobjective import run_nsga2
from optimization.problem import Constraints, OptimizationProblem, WINGLET_TYPES
from ui.pages.base import BasePage, ispin
from ui.widgets.common import Card, MetricTile, PlotPanel, Worker, banner, set_banner
from visualization import plots as P

OBJECTIVE_ITEMS = [
    ("max_ld", "Maximise L/D (efficiency)"),
    ("min_drag", "Minimise drag force at the operating point"),
    ("max_lift", "Maximise lift force"),
    ("min_area", "Minimise wing area"),
]
ALGO_ITEMS = [
    ("ga", "Genetic Algorithm (elitist)"),
    ("de", "Differential Evolution"),
    ("bayesian", "Bayesian Optimisation (GP + EI)"),
    ("nsga2", "NSGA-II-lite (multi-objective)"),
]
DESIGN_ROWS = [
    ("name", "Design name"), ("span_m", "Span [m]"), ("root_chord_m", "Root chord [m]"), ("tip_chord_m", "Tip chord [m]"),
    ("sweep_deg", "Sweep [deg]"), ("twist_deg", "Twist [deg]"), ("dihedral_deg", "Dihedral [deg]"),
    ("airfoil", "Airfoil"), ("winglet_type", "Winglet type"), ("winglet_height_m", "Winglet height [m]"),
    ("winglet_cant_deg", "Winglet cant [deg]"), ("winglet_toe_deg", "Winglet toe [deg]"),
    ("winglet_sweep_deg", "Winglet sweep [deg]"), ("winglet_taper", "Winglet taper"), ("mass_kg", "Mass [kg]"),
]
METRIC_ROWS = [("ld", "L/D"), ("cl", "CL"), ("cd", "CD"), ("cd0", "CD0"), ("cdi", "CDi"), ("cd_wave", "CDwave"),
               ("lift_n", "Lift [N]"), ("drag_n", "Drag [N]"), ("area_m2", "Area [m2]"), ("aspect_ratio", "Aspect ratio"),
               ("stall_margin_deg", "Stall margin [deg]"), ("mach", "Mach"), ("reynolds", "Reynolds (MAC)")]


class OptimizationPage(BasePage):
    def __init__(self, state: Any) -> None:
        super().__init__(state, "Optimization",
                         "Constrained optimisation over span, chords, sweep, twist, angle of attack and winglet "
                         "parameters. The objective is evaluated with the preliminary reduced-order solver, so "
                         "gains are model-relative and must be re-verified with higher-fidelity analysis.")
        self._worker: Worker | None = None
        self._build()
        self.state.optimization_changed.connect(self.refresh)
        self.state.design_changed.connect(self._refresh_constraints)
        self.state.flight_changed.connect(self._refresh_constraints)
        self._refresh_constraints()
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        cfg = Card("Optimisation setup")
        row = QHBoxLayout()
        row.setSpacing(10)
        self.obj_combo = QComboBox()
        for v, lab in OBJECTIVE_ITEMS:
            self.obj_combo.addItem(lab, v)
        self.algo_combo = QComboBox()
        for v, lab in ALGO_ITEMS:
            self.algo_combo.addItem(lab, v)
        for c in (self.obj_combo, self.algo_combo):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(14)
        self.algo_combo.currentIndexChanged.connect(self._algo_changed)
        self.pop_spin = ispin(6, 300, 32)
        self.gen_spin = ispin(1, 300, 20)
        self.seed_spin = ispin(0, 99999, 42)
        for lab, w in (("Objective", self.obj_combo), ("Algorithm", self.algo_combo),
                       ("Population / init", self.pop_spin), ("Generations / iters", self.gen_spin), ("Seed", self.seed_spin)):
            col = QVBoxLayout()
            l = QLabel(lab.upper())
            l.setObjectName("MetricLabel")
            col.addWidget(l)
            col.addWidget(w)
            row.addLayout(col, 2 if lab in ("Objective", "Algorithm") else 1)
        self.btn_run = QPushButton("Run optimisation")
        self.btn_run.setObjectName("Primary")
        self.btn_run.setMinimumHeight(36)
        self.btn_run.clicked.connect(self._run)
        row.addWidget(self.btn_run, 0, Qt.AlignBottom)
        cfg.add(_wrap(row))
        self.con_label = QLabel("")
        self.con_label.setObjectName("Muted")
        self.con_label.setWordWrap(True)
        cfg.add(self.con_label)
        self.busy = banner("Ready. Constraints are derived from the current design (span <= 1.5x, area 0.5-2x, "
                           "lift >= 0.75*weight, AR 0.6-1.8x, stall margin >= 1 deg, Mach <= 0.85).", "info")
        cfg.add(self.busy)
        self.body.addWidget(cfg)

        # Tiles
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.k_ld = MetricTile("Best L/D (preliminary)", "-", "-", accent=True)
        self.k_lift = MetricTile("Lift at best point", "-", "N")
        self.k_area = MetricTile("Wing area", "-", "m2")
        self.k_drag = MetricTile("Drag at best point", "-", "N")
        self.k_feas = MetricTile("Feasibility", "-", "", sub="Constraint status")
        self.k_runtime = MetricTile("Runtime / evaluations", "-", "", sub="Wall clock / solver calls")
        for i, t in enumerate((self.k_ld, self.k_lift, self.k_area, self.k_drag, self.k_feas, self.k_runtime)):
            grid.addWidget(t, 0, i)
        self.body.addLayout(grid)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setMinimumHeight(440)

        # Overview
        t1 = QWidget()
        l1 = QHBoxLayout(t1)
        l1.setContentsMargins(10, 10, 10, 10)
        l1.setSpacing(10)
        c1 = QVBoxLayout()
        c1.addWidget(_section("Best design parameters"))
        self.design_table = QTableWidget(0, 3)
        self.design_table.setHorizontalHeaderLabels(["Parameter", "Base design", "Optimised"])
        self.design_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.design_table.verticalHeader().setVisible(False)
        self.design_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.design_table.setAlternatingRowColors(True)
        c1.addWidget(self.design_table, 1)
        l1.addLayout(c1, 1)
        c2 = QVBoxLayout()
        c2.addWidget(_section("Performance: base vs optimised (preliminary model)"))
        self.metrics_table = QTableWidget(0, 3)
        self.metrics_table.setHorizontalHeaderLabels(["Metric", "Base design", "Optimised"])
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.metrics_table.setAlternatingRowColors(True)
        c2.addWidget(self.metrics_table, 1)
        self.apply_row = QHBoxLayout()
        self.btn_apply = QPushButton("Apply optimised design to workspace")
        self.btn_apply.setObjectName("Primary")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_best)
        self.pareto_combo = QComboBox()
        self.pareto_combo.setVisible(False)
        self.pareto_combo.currentIndexChanged.connect(self._on_pareto_selected)
        self.apply_row.addWidget(self.btn_apply)
        self.apply_row.addWidget(self.pareto_combo, 1)
        c2.addLayout(self.apply_row)
        self.note_label = QLabel("")
        self.note_label.setObjectName("Muted")
        self.note_label.setWordWrap(True)
        c2.addWidget(self.note_label)
        l1.addLayout(c2, 1)
        self.tabs.addTab(t1, "Design && metrics")

        # Convergence
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        l2.setContentsMargins(10, 10, 10, 10)
        self.plot_conv = PlotPanel(min_height=340)
        l2.addWidget(self.plot_conv, 1)
        self.tabs.addTab(t2, "Convergence")

        # Pareto
        t3 = QWidget()
        l3 = QHBoxLayout(t3)
        l3.setContentsMargins(10, 10, 10, 10)
        self.plot_pareto = PlotPanel(min_height=340)
        l3.addWidget(self.plot_pareto, 3)
        self.front_table = QTableWidget(0, 6)
        self.front_table.setHorizontalHeaderLabels(["Point", "L/D", "Area m2", "Lift N", "Drag N", "Feasible"])
        self.front_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.front_table.verticalHeader().setVisible(False)
        self.front_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.front_table.setAlternatingRowColors(True)
        self.front_table.setMaximumWidth(360)
        l3.addWidget(self.front_table, 2)
        self.tabs.addTab(t3, "Pareto front")
        self.body.addWidget(self.tabs, 1)

    # ------------------------------------------------------------------
    def _algo_changed(self) -> None:
        algo = self.algo_combo.currentData()
        if algo == "bayesian":
            self.pop_spin.setValue(8)
            self.gen_spin.setValue(6)
            self.obj_combo.setEnabled(True)
        elif algo == "nsga2":
            self.pop_spin.setValue(32)
            self.gen_spin.setValue(20)
            self.obj_combo.setEnabled(False)
        else:
            if self.pop_spin.value() < 10:
                self.pop_spin.setValue(32)
            self.gen_spin.setValue(20)
            self.obj_combo.setEnabled(True)

    def _refresh_constraints(self) -> None:
        try:
            con = Constraints.default_for(self.state.design, self.state.flight)
            parts = []
            if con.max_span_m is not None:
                parts.append(f"span <= {con.max_span_m:.2f} m")
            if con.min_lift_n is not None:
                parts.append(f"lift >= {con.min_lift_n:.2f} N")
            if con.min_area_m2 is not None and con.max_area_m2 is not None:
                parts.append(f"area {con.min_area_m2:.3f}..{con.max_area_m2:.3f} m2")
            if con.min_aspect_ratio is not None and con.max_aspect_ratio is not None:
                parts.append(f"AR {con.min_aspect_ratio:.2f}..{con.max_aspect_ratio:.2f}")
            if con.min_stall_margin_deg is not None:
                parts.append(f"stall margin >= {con.min_stall_margin_deg:.1f} deg")
            if con.max_mach is not None:
                parts.append(f"Mach <= {con.max_mach:.2f}")
            self.con_label.setText("Constraints for the current base design: " + ", ".join(parts)
                                   + f". Variables: span, root/tip chord, sweep, twist, AoA, winglet type ({', '.join(WINGLET_TYPES)}), winglet height.")
        except Exception as exc:  # noqa: BLE001
            self.con_label.setText(f"Constraints unavailable: {exc}")

    # ------------------------------------------------------------------
    def _run(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        objective = str(self.obj_combo.currentData())
        algo = str(self.algo_combo.currentData())
        pop = int(self.pop_spin.value())
        gens = int(self.gen_spin.value())
        seed = int(self.seed_spin.value())
        design = self.state.design
        flight = self.state.flight
        self.btn_run.setEnabled(False)
        set_banner(self.busy, f"Running {algo.upper()} ({pop} × {gens}, seed {seed}) on the preliminary solver ...", "info")

        def job(progress: Any = None) -> dict[str, Any]:
            con = Constraints.default_for(design, flight)
            prob = OptimizationProblem(design, flight, constraints=con, objective=objective)
            cb = (lambda info: progress(info)) if progress else None
            if algo == "ga":
                out = run_ga(prob, population_size=pop, generations=gens, seed=seed, callback=cb)
            elif algo == "de":
                out = run_de(prob, population_size=pop, generations=gens, seed=seed, callback=cb)
            elif algo == "bayesian":
                out = run_bayesian(prob, n_init=max(6, pop), n_iter=max(1, gens), candidate_pool=512, seed=seed, callback=cb)
            elif algo == "nsga2":
                out = run_nsga2(prob, population_size=pop, generations=gens, seed=seed, callback=cb)
            else:
                raise ValueError(f"Unknown algorithm '{algo}'.")
            res = out.to_dict()
            # Attach the base design evaluation so the UI/report can show base vs optimised numbers.
            try:
                base_eval = prob.evaluate(prob.base_vector())
                res["base_design"] = base_eval.design.to_dict()
                res["base_flight"] = base_eval.flight.to_dict()
                if base_eval.result is not None:
                    bd = base_eval.result.to_dict()
                    bd["ld"] = base_eval.result.cl_cd
                    res["base_metrics"] = bd
            except Exception:  # noqa: BLE001
                pass
            return res

        w = Worker(job, pass_progress=True)
        w.progress.connect(self._on_progress)
        w.finished_ok.connect(self._on_done)
        w.failed.connect(self._on_failed)
        self._worker = w
        w.start()

    def _on_progress(self, info: Any) -> None:
        if isinstance(info, dict):
            gen = info.get("generation", info.get("iter", ""))
            best = info.get("best_fitness")
            best_txt = f", best fitness {float(best):.4f}" if isinstance(best, (int, float)) else ""
            set_banner(self.busy, f"Optimising ... generation/iteration {gen}{best_txt}", "info")

    def _on_failed(self, text: str) -> None:
        set_banner(self.busy, "Optimisation failed: " + text.splitlines()[0], "red")
        self.btn_run.setEnabled(True)

    def _on_done(self, result: dict[str, Any]) -> None:
        self.btn_run.setEnabled(True)
        st = self.state
        st.set_optimization(result)
        try:
            st.store.save_optimization(st.project_id, result)
        except Exception:  # noqa: BLE001
            pass
        if result.get("algorithm") == "nsga2":
            set_banner(self.busy, f"Multi-objective optimisation finished: {result.get('front_size', 0)} "
                                  f"Pareto points, {result.get('n_evaluations', 0)} evaluations in "
                                  f"{result.get('runtime_s', 0.0):.2f} s.", "green")
        else:
            bm = result.get("best_metrics", {}) or {}
            set_banner(self.busy, f"{result.get('algorithm_label', 'Optimisation')} finished: best "
                                  f"{result.get('objective_label', 'objective')} = {float(result.get('best_objective', float('nan'))):.3f} "
                                  f"(feasible: {result.get('feasible')}), {result.get('n_evaluations', 0)} evaluations in "
                                  f"{result.get('runtime_s', 0.0):.2f} s. L/D = {float(bm.get('ld', float('nan'))):.2f} (preliminary model).",
                       "green" if result.get("feasible", True) else "amber")

    # ------------------------------------------------------------------
    def _fmt(self, v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, (int, float)):
            f = float(v)
            if abs(f) >= 1e5 or (f != 0 and abs(f) < 1e-3):
                return f"{f:.4e}"
            return f"{f:.4f}".rstrip("0").rstrip(".") if abs(f) >= 100 else f"{f:.4f}"
        return str(v)

    def refresh(self) -> None:
        out = self.state.optimization
        self.pareto_combo.blockSignals(True)
        self.pareto_combo.clear()
        if not out:
            for t in (self.k_ld, self.k_lift, self.k_area, self.k_drag, self.k_feas, self.k_runtime):
                t.set("-")
            self.design_table.setRowCount(0)
            self.metrics_table.setRowCount(0)
            self.front_table.setRowCount(0)
            self.plot_conv.clear("Run an optimisation to see convergence.")
            self.plot_pareto.clear("No Pareto front yet (multi-objective runs only).")
            self.btn_apply.setEnabled(False)
            self.pareto_combo.setVisible(False)
            self.note_label.setText("")
            self.pareto_combo.blockSignals(False)
            return

        multi = out.get("algorithm") == "nsga2"
        if multi:
            front = out.get("front", []) or []
            self.k_ld.set("-", "-", "Multi-objective run: choose a Pareto point")
            self.k_lift.set("-")
            self.k_area.set("-")
            self.k_drag.set("-")
            self.k_feas.set(f"{len(front)} points", "", f"feasible front: {sum(1 for p in front if p.get('feasible'))}")
            self.k_runtime.set(f"{float(out.get('runtime_s', 0.0)):.2f}", "s", f"{out.get('n_evaluations', 0)} evaluations")
            self.design_table.setRowCount(0)
            self.metrics_table.setRowCount(0)
            for i, p in enumerate(front):
                self.pareto_combo.addItem(f"P{p.get('index', i + 1)}: L/D {float(p.get('ld', 0.0)):.2f}, "
                                          f"area {float(p.get('area_m2', 0.0)):.3f} m2, feasible {p.get('feasible')}", i)
            self.pareto_combo.setVisible(bool(front))
            self.btn_apply.setEnabled(bool(front))
            self.front_table.setRowCount(len(front))
            for i, p in enumerate(front):
                vals = [f"P{p.get('index', i + 1)}", f"{float(p.get('ld', 0.0)):.2f}", f"{float(p.get('area_m2', 0.0)):.3f}",
                        f"{float(p.get('lift_n', 0.0)):.1f}", f"{float(p.get('drag_n', 0.0)):.2f}", "yes" if p.get("feasible") else "no"]
                for j, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    if j in (1, 2, 3, 4):
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.front_table.setItem(i, j, it)
            self.plot_conv.set_figure(P.plot_multiobjective(out))
            self.plot_pareto.set_figure(P.plot_multiobjective(out))
            self.note_label.setText("Objectives: maximise L/D and minimise wing area (both minimised internally). "
                                    "Pick a Pareto point and press 'Apply optimised design to workspace', then re-run the "
                                    "aerodynamic analysis. Note: Pareto points trade efficiency against wing area.")
            if front:
                self._on_pareto_selected(self.pareto_combo.currentIndex())
        else:
            bm = out.get("best_metrics", {}) or {}
            bd = out.get("best_design", {}) or {}
            self.k_ld.set(f"{float(bm.get('ld', float('nan'))):.2f}", "-", str(out.get("objective_label", "")))
            self.k_lift.set(f"{float(bm.get('lift_n', float('nan'))):.1f}", "N")
            self.k_area.set(f"{float(bm.get('area_m2', float('nan'))):.3f}", "m2")
            self.k_drag.set(f"{float(bm.get('drag_n', float('nan'))):.2f}", "N")
            self.k_feas.set("Feasible" if out.get("feasible") else "Infeasible", "",
                            ("no violations" if out.get("feasible") else "; ".join(str(v) for v in (out.get("violations") or [])[:2])))
            self.k_runtime.set(f"{float(out.get('runtime_s', 0.0)):.2f}", "s", f"{out.get('n_evaluations', 0)} evaluations")
            base_design = self.state.design.to_dict()
            self._fill_design_table(base_design, bd)
            self._fill_metrics_table(out.get("base_metrics"), bm, out.get("base_design"))
            self.plot_conv.set_figure(P.plot_optimization_history(out))
            self.plot_pareto.clear("Pareto front is only available for multi-objective (NSGA-II-lite) runs.")
            self.front_table.setRowCount(0)
            self.pareto_combo.setVisible(False)
            self.btn_apply.setEnabled(bool(bd))
            self.note_label.setText(
                f"Algorithm: {out.get('algorithm_label', out.get('algorithm'))} · objective: {out.get('objective_label')} · "
                f"provenance: {out.get('provenance', 'OPTIMISATION_ON_PRELIMINARY_MODEL')}. "
                "Gains are relative to the reduced-order model only."
            )
            self.plot_pareto.set_figure(P.plot_multiobjective({"front": out.get("top_candidates") or [], "history": out.get("history") or []}))
        self.pareto_combo.blockSignals(False)

    def _fill_design_table(self, base: dict[str, Any], best: dict[str, Any]) -> None:
        self.design_table.setRowCount(len(DESIGN_ROWS))
        for i, (key, lab) in enumerate(DESIGN_ROWS):
            self.design_table.setItem(i, 0, QTableWidgetItem(lab))
            self.design_table.setItem(i, 1, QTableWidgetItem(self._fmt(base.get(key))))
            self.design_table.setItem(i, 2, QTableWidgetItem(self._fmt(best.get(key))))
            for j in (1, 2):
                it = self.design_table.item(i, j)
                if it is not None:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def _fill_metrics_table(self, base_m: dict[str, Any] | None, best_m: dict[str, Any] | None, base_d: dict[str, Any] | None = None,
                            opt_d: dict[str, Any] | None = None) -> None:
        bm = base_m or {}
        om = best_m or {}
        self.metrics_table.setRowCount(len(METRIC_ROWS))
        for i, (key, lab) in enumerate(METRIC_ROWS):
            self.metrics_table.setItem(i, 0, QTableWidgetItem(lab))
            self.metrics_table.setItem(i, 1, QTableWidgetItem(self._fmt(bm.get(key))))
            self.metrics_table.setItem(i, 2, QTableWidgetItem(self._fmt(om.get(key))))
            for j in (1, 2):
                it = self.metrics_table.item(i, j)
                if it is not None:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def _on_pareto_selected(self, index: int) -> None:
        out = self.state.optimization or {}
        front = out.get("front", []) or []
        if not (0 <= index < len(front)):
            return
        p = front[index]
        base = self.state.design.to_dict()
        self._fill_design_table(base, p.get("design", {}))
        self._fill_metrics_table(None, p.get("metrics", {}))
        # show base metrics from the summary of the base evaluation on the first row using metrics of the point
        bm = p.get("metrics", {})
        if bm:
            self.k_ld.set(f"{float(p.get('ld', 0.0)):.2f}", "-", f"P{p.get('index', index + 1)} selected")
            self.k_lift.set(f"{float(p.get('lift_n', 0.0)):.1f}", "N")
            self.k_area.set(f"{float(p.get('area_m2', 0.0)):.3f}", "m2")
            self.k_drag.set(f"{float(p.get('drag_n', 0.0)):.2f}", "N")

    def _apply_best(self) -> None:
        out = self.state.optimization
        if not out:
            return
        if out.get("algorithm") == "nsga2":
            idx = self.pareto_combo.currentIndex()
            front = out.get("front", []) or []
            if not (0 <= idx < len(front)):
                set_banner(self.busy, "Select a Pareto point to apply.", "amber")
                return
            p = front[idx]
            design_d = p.get("design") or {}
            flight_d = p.get("flight") or {}
            label = f"Pareto P{p.get('index', idx + 1)}"
        else:
            design_d = out.get("best_design") or {}
            flight_d = out.get("best_flight") or {}
            label = str(out.get("algorithm_label", out.get("algorithm")))
        if not design_d:
            set_banner(self.busy, "No optimised design stored in the result.", "amber")
            return
        try:
            design = WingDesign.from_dict(design_d)
        except Exception as exc:  # noqa: BLE001
            set_banner(self.busy, f"Could not reconstruct design: {exc}", "red")
            return
        self.state.set_design(design)
        try:
            if flight_d:
                fc = FlightCondition.from_dict(flight_d)
                self.state.set_flight(fc)
        except Exception:  # noqa: BLE001
            pass
        self.state.invalidate_aero()
        set_banner(self.busy, f"Applied {label} design '{design.name}' (including its angle of attack) to the workspace. "
                              "Aerodynamic results were cleared - re-run the analysis to confirm.", "green")

    # convenience for tests
    def _apply_for_test(self) -> None:
        self._apply_best()


def _section(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("CardTitle")
    return l


def _wrap(layout: Any) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    w.setStyleSheet("background: transparent;")
    return w
