"""Matplotlib figure builder tests (Agg backend, dark theme)."""
from __future__ import annotations

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TITLE_COLOR = "#dbe4f3"


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _assert_title_color(fig):
    titled = [ax for ax in fig.axes if ax.get_title()]
    assert titled, "expected at least one titled axis"
    for ax in titled:
        assert ax.title.get_color().lower() == TITLE_COLOR, f"title color {ax.title.get_color()} on '{ax.get_title()}'"


def test_empty_figure():
    from visualization.plots import empty_figure

    fig = empty_figure("Nothing here")
    assert fig.texts, "placeholder message expected on figure"
    assert any("Nothing here" in t.get_text() for t in fig.texts)
    plt.close(fig)


def test_alpha_polar_and_drag_breakdown(uav_design, flight, uav_result):
    from aerodynamics.solver import alpha_sweep
    from visualization.plots import plot_alpha_sweep, plot_drag_breakdown

    sweep = alpha_sweep(uav_design, flight, n=17)
    fig = plot_alpha_sweep(sweep)
    assert len(fig.axes) >= 2
    _assert_title_color(fig)
    assert any(len(ax.lines) > 0 for ax in fig.axes)

    fig2 = plot_drag_breakdown(uav_result)
    assert fig2.axes
    _assert_title_color(fig2)


def test_velocity_sweep_and_spanwise(uav_design, flight, uav_result):
    from aerodynamics.solver import schrenk_spanwise_loading, velocity_sweep
    from visualization.plots import plot_velocity_sweep, plot_spanwise_loading

    pairs = velocity_sweep(uav_design, flight, n=11)
    fig = plot_velocity_sweep(pairs)
    assert fig.axes
    _assert_title_color(fig)

    sp = schrenk_spanwise_loading(uav_design, uav_result.cl, n=21)
    fig2 = plot_spanwise_loading(sp)
    assert fig2.axes
    _assert_title_color(fig2)


def test_planform_and_airfoil(uav_design, uav_result):
    from airfoils.database import get_shape
    from airfoils.panel import solve_for_cl
    from geometry.wing import WingGeometry
    from visualization.plots import plot_wing_planform, plot_airfoil

    geo = WingGeometry(uav_design)
    fig = plot_wing_planform(geo)
    assert fig.axes
    _assert_title_color(fig)

    shape = get_shape(uav_design.airfoil, 80)
    panel = solve_for_cl(shape, uav_result.cl, alpha_guess_deg=5.0)
    fig2 = plot_airfoil(shape, panel)
    assert len(fig2.axes) >= 2
    _assert_title_color(fig2)
    fig3 = plot_airfoil(shape, None)
    assert fig3.axes


def test_winglet_comparison():
    from visualization.plots import plot_winglet_comparison

    rows = [
        {"label": "blended", "ld": 21.0, "net_ld_change_pct": 11.2, "cdi_reduction_pct": 19.0},
        {"label": "canted", "ld": 20.7, "net_ld_change_pct": 9.4, "cdi_reduction_pct": 16.3},
        {"label": "none", "ld": 18.9, "net_ld_change_pct": 0.0, "cdi_reduction_pct": 0.0},
    ]
    fig = plot_winglet_comparison(rows)
    assert fig.axes
    _assert_title_color(fig)


def test_ai_report_plots():
    from ai import registry
    from visualization.plots import plot_ai_metrics, plot_ai_importance

    models = registry.list_models()
    if not models:
        pytest.skip("no trained model available for AI report plots")
    rep = registry.load_report(registry.latest_model_id())
    fig = plot_ai_metrics(rep)
    assert fig.axes
    _assert_title_color(fig)
    for target in ("cl", "cd", "ld"):
        f = plot_ai_importance(rep, target=target)
        assert f.axes
        _assert_title_color(f)


def test_optimization_and_convergence_plots(uav_design, flight):
    from optimization.algorithms import run_ga
    from optimization.multiobjective import run_nsga2
    from optimization.problem import Constraints, OptimizationProblem
    from visualization.plots import plot_convergence, plot_multiobjective, plot_optimization_history

    p = OptimizationProblem(uav_design, flight, constraints=Constraints.default_for(uav_design, flight), objective="max_ld")
    out = run_ga(p, population_size=8, generations=3, seed=42).to_dict()
    fig = plot_optimization_history(out)
    assert len(fig.axes) >= 2
    _assert_title_color(fig)

    figc = plot_convergence(out["history"])
    assert figc.axes
    _assert_title_color(figc)

    mo = run_nsga2(p, population_size=8, generations=2, seed=42).to_dict()
    figm = plot_multiobjective(mo)
    assert len(figm.axes) >= 2
    _assert_title_color(figm)

    # empty history handled gracefully via placeholder figure
    fe = plot_optimization_history({"history": []})
    assert fe.texts
    fc = plot_convergence([])
    assert fc.texts


def test_cfd_field_and_residual_plots(fixtures_dir):
    from cfd.openfoam import import_openfoam_field, parse_residuals, parse_force_coeffs
    from visualization.plots import plot_cfd_field, plot_cfd_residuals

    r = parse_residuals(fixtures_dir / "cfd_smoke" / "logs" / "simpleFoam.log")
    fig = plot_cfd_residuals(r["iterations"], r["residuals"])
    assert fig.axes
    _assert_title_color(fig)

    fc = parse_force_coeffs(fixtures_dir / "cfd_smoke")
    # history chart accepts coefficient series if provided; skip if not a plotter
    field = {
        "x": [0.0, 0.1, 0.2, 0.3], "y": [0.0] * 4, "z": [0.0, 0.5, 1.0, 1.5],
        "cp": [-1.0, -0.6, -0.2, 0.1], "value_key": "cp", "n": 4,
    }
    fig2 = plot_cfd_field(field, value_key="cp")
    assert fig2.axes
    _assert_title_color(fig2)

    fig3 = plot_cfd_field({"x": [], "cp": []})
    assert fig3.texts


def test_plots_are_deterministic_shapes(uav_design, flight):
    from aerodynamics.solver import alpha_sweep
    from visualization.plots import plot_alpha_sweep

    sweep = alpha_sweep(uav_design, flight, n=11)
    fig = plot_alpha_sweep(sweep)
    _assert_title_color(fig)
    assert any("AoA" in ax.get_title() or "Lift" in ax.get_title() for ax in fig.axes if ax.get_title())
    # axis facecolor remains dark (never the Matplotlib default white)
    fc = fig.axes[0].get_facecolor()
    assert fc[0] < 0.3 and fc[1] < 0.3 and fc[2] < 0.4
