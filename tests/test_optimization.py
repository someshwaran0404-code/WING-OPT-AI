"""Optimisation tests: problem definition, constraints, GA/DE/Bayesian/NSGA-II."""
from __future__ import annotations

import numpy as np
import pytest


def test_default_variables_and_bounds(uav_design, flight):
    from optimization.problem import OptimizationProblem, default_variables, Constraints

    variables = default_variables(uav_design)
    names = [v.name for v in variables]
    assert names == ["span_m", "root_chord_m", "tip_chord_m", "sweep_deg", "twist_deg",
                     "aoa_deg", "winglet_type", "winglet_height_m"]
    assert len(names) == 8
    choice = [v for v in variables if v.kind == "choice"][0]
    assert choice.choices and "blended" in choice.choices

    cons = Constraints.default_for(uav_design, flight)
    p = OptimizationProblem(uav_design, flight, constraints=cons, objective="max_ld")
    assert p.objective == "max_ld"
    assert len(p.variables) == 8
    base = p.base_vector()
    assert len(base) == 8
    ev = p.evaluate(base)
    assert ev.feasible is True, ev.violations
    # fitness is the normalised improvement over the baseline design (0 for the baseline itself)
    assert ev.fitness == pytest.approx(0.0, abs=1e-9)
    assert ev.result.cl_cd > 10.0
    assert ev.design.span_m == pytest.approx(uav_design.span_m, rel=1e-6)
    assert ev.objective == pytest.approx(ev.result.cl_cd, rel=1e-6)


def test_objectives_and_infeasible_penalty(uav_design, flight):
    from optimization.problem import OptimizationProblem, Constraints

    for obj in ("max_ld", "min_drag", "max_lift", "min_area"):
        p = OptimizationProblem(uav_design, flight, constraints=Constraints.default_for(uav_design, flight), objective=obj)
        ev = p.evaluate(p.base_vector())
        assert np.isfinite(ev.fitness)
        assert ev.feasible

    # Impossible lift requirement -> penalty and reported violation
    cons = Constraints.default_for(uav_design, flight)
    cons.min_lift_n = 5000.0
    p = OptimizationProblem(uav_design, flight, constraints=cons, objective="max_ld")
    ev = p.evaluate(p.base_vector())
    assert ev.feasible is False
    assert ev.violations
    assert ev.penalty > 0
    assert ev.fitness < 0.0  # infeasible candidates rank below every feasible candidate


def test_run_ga_small(uav_design, flight):
    from optimization.algorithms import run_ga
    from optimization.problem import OptimizationProblem, Constraints

    p = OptimizationProblem(uav_design, flight, constraints=Constraints.default_for(uav_design, flight), objective="max_ld")
    history_events = []
    out = run_ga(p, population_size=10, generations=4, seed=42, callback=lambda d: history_events.append(d))
    assert out.algorithm == "ga"
    assert out.n_evaluations > 0
    assert 0.0 < out.best_objective < 100.0
    assert out.best_metrics["ld"] == pytest.approx(out.best_objective, rel=1e-6)
    assert out.feasible is True
    assert out.violations == []
    assert len(out.history) == 5 or len(out.history) >= 4  # gen 0 + each generation
    d = out.to_dict()
    for key in ("algorithm", "algorithm_label", "best_design", "best_flight", "best_metrics",
                "best_objective", "best_fitness", "feasible", "violations", "history",
                "top_candidates", "n_evaluations", "runtime_s", "seed"):
        assert key in d, f"missing key {key}"
    assert isinstance(d["best_design"], dict) and "winglet_type" in d["best_design"]
    assert history_events, "callback should receive progress dicts"
    # best design respects constraints & bounds
    assert out.best_design["span_m"] <= Constraints.default_for(uav_design, flight).max_span_m + 1e-6


def test_run_de_small(uav_design, flight):
    from optimization.algorithms import run_de
    from optimization.problem import OptimizationProblem, Constraints

    p = OptimizationProblem(uav_design, flight, constraints=Constraints.default_for(uav_design, flight), objective="max_ld")
    out = run_de(p, population_size=10, generations=3, seed=1)
    assert out.algorithm == "de"
    assert out.feasible is True
    assert out.best_metrics["ld"] >= 10.0
    assert len(out.history) >= 3


def test_run_nsga2_multiobjective_small(uav_design, flight):
    from optimization.multiobjective import run_nsga2
    from optimization.problem import OptimizationProblem, Constraints

    p = OptimizationProblem(uav_design, flight, constraints=Constraints.default_for(uav_design, flight), objective="max_ld")
    out = run_nsga2(p, population_size=10, generations=3, seed=42)
    d = out.to_dict()
    for key in ("algorithm", "front", "front_size", "history", "n_evaluations", "runtime_s", "provenance", "disclaimer"):
        assert key in d, f"missing key {key}"
    assert d["front_size"] == len(d["front"]) >= 1
    first = d["front"][0]
    for key in ("index", "feasible", "ld", "area_m2", "lift_n", "drag_n", "metrics", "design", "flight"):
        assert key in first, f"missing front key {key}"
    assert isinstance(first["design"], dict)
    assert first["ld"] > 0 and first["area_m2"] > 0
    # Pareto front: objectives are (max L/D, min area) - no point is worse in both
    rows = [(float(r["ld"]), float(r["area_m2"])) for r in d["front"] if r.get("feasible", True)]
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if i != j:
                assert not (b[0] >= a[0] and b[1] <= a[1] and (b[0] > a[0] or b[1] < a[1])), (
                    f"front is not non-dominated: {a} vs {b}")


def test_run_bayesian_tiny(uav_design, flight):
    from optimization.algorithms import run_bayesian
    from optimization.problem import OptimizationProblem, Constraints

    p = OptimizationProblem(uav_design, flight, constraints=Constraints.default_for(uav_design, flight), objective="max_ld")
    out = run_bayesian(p, n_init=5, n_iter=2, candidate_pool=96, seed=42)
    assert out.algorithm == "bayesian"
    assert out.n_evaluations >= 5
    assert np.isfinite(out.best_fitness)
    assert out.to_dict()["best_metrics"]["ld"] > 0
