"""Legacy compatibility tests: original aerodynamic formula and legacy GA."""
from __future__ import annotations

import math

import pytest


def test_legacy_evaluate_design_formula():
    from aerodynamics.legacy import evaluate_design

    span, chord, aoa, v = 2.0, 0.28, 5.0, 20.0
    out = evaluate_design(span, chord, aoa, v)

    area = span * chord
    ar = span ** 2 / area
    cl = 0.11 * aoa
    cd = 0.02 + cl ** 2 / (math.pi * 0.85 * ar)
    q = 0.5 * 1.225 * v ** 2
    lift = q * area * cl
    drag = q * area * cd

    assert out["Area"] == pytest.approx(area)
    assert out["Aspect Ratio"] == pytest.approx(ar)
    assert out["CL"] == pytest.approx(cl)
    assert out["CD"] == pytest.approx(cd)
    assert out["Lift"] == pytest.approx(lift)
    assert out["Drag"] == pytest.approx(drag)
    assert out["L/D"] == pytest.approx(lift / drag)

    # zero AoA -> zero lift, finite positive drag
    zero = evaluate_design(span, chord, 0.0, v)
    assert zero["CL"] == pytest.approx(0.0)
    assert zero["CD"] == pytest.approx(0.02)
    assert zero["L/D"] == pytest.approx(0.0)


def test_legacy_migration_copies_present(project_root):
    leg = project_root / "legacy_migration"
    assert (leg / "legacy_aerodynamics_original.py").exists()
    assert (leg / "legacy_genetic_algorithm_original.py").exists()
    # Originals (legacy migration copies) should not be empty
    assert (leg / "legacy_aerodynamics_original.py").stat().st_size > 100


def test_legacy_optimizer_run_ga_small():
    from optimization.legacy import run_ga, fitness, check_constraints, random_individual

    valid, result = check_constraints([2.0, 0.35, 6.0], velocity=20.0)
    assert valid is True and result is not None
    assert fitness([2.0, 0.35, 6.0]) == pytest.approx(result["L/D"], rel=1e-9)
    assert fitness([50.0, 0.35, 6.0]) == 0.0

    ind = random_individual()
    assert len(ind) == 3

    out = run_ga(population_size=8, generations=3, velocity=20.0, verbose=False)
    assert isinstance(out, tuple) and len(out) == 3
    best_history, best, best_result = out
    assert best_history, "history should not be empty"
    assert len(best) == 3
    assert best_result is not None
    assert best_result["L/D"] > 0
    # Re-evaluating the returned best must satisfy the legacy constraints
    assert check_constraints(best, velocity=20.0)[0] is True
    # History is non-decreasing in best-so-far fitness
    vals = [float(v) for v in best_history] if not isinstance(best_history[0], (tuple, list, dict)) else None
    if vals:
        assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
