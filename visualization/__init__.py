"""Visualization package: Matplotlib figure builders and optional PyVista helper."""
from visualization.plots import (  # noqa: F401
    BG, AX_BG, PANEL, TEXT, MUTED, GRID, SPINE, SERIES, C_CYAN, C_AMBER, C_GREEN, C_RED,
    new_figure, style_axes, empty_figure, plot_alpha_sweep, plot_drag_breakdown,
    plot_velocity_sweep, plot_spanwise_loading, plot_wing_planform, plot_airfoil,
    plot_winglet_comparison, plot_ai_metrics, plot_ai_importance, plot_convergence,
    plot_optimization_history, plot_multiobjective, plot_cfd_residuals, plot_cfd_field,
)
from visualization.pyvista_view import pyvista_available, show_pyvista_mesh  # noqa: F401
