"""Aerodynamics package: preliminary engineering solver, legacy model, winglets."""
from aerodynamics.legacy import evaluate_design  # noqa: F401
from aerodynamics.solver import (  # noqa: F401
    analyze, alpha_sweep, velocity_sweep, multi_condition_analysis,
    schrenk_spanwise_loading, derive_force_breakdown, wing_area, aspect_ratio,
    mean_aerodynamic_chord, mac_spanwise_position, oswald_efficiency,
    lift_curve_slope_3d, critical_mach, wing_cl_max, mean_twist_deg,
)
from aerodynamics import winglets  # noqa: F401
