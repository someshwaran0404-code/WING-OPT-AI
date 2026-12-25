"""Preserved legacy aerodynamic model from the original AI UAV Optimizer.

The original ``physics/aerodynamics.py`` module is kept byte-for-byte in
``legacy_migration/``. This file re-exposes its function with identical
constants and formulas so existing workflows remain reproducible:

    RHO = 1.225 kg/m^3, CD0 = 0.02, E = 0.85, CL = 0.11 * AoA_deg
    S = span * chord, AR = span^2 / S
    CD = CD0 + CL^2 / (pi * E * AR)
    L = 0.5 * RHO * V^2 * S * CL,  D = 0.5 * RHO * V^2 * S * CD

These are rough conceptual estimates. ``aerodynamics.solver.analyze`` is the
recommended higher-fidelity preliminary model used by WING-OPT AI.
"""
from __future__ import annotations

import math

RHO = 1.225
CD0 = 0.02
E = 0.85
CL_PER_DEG = 0.11


def evaluate_design(span, chord, aoa_deg, velocity):
    """Evaluate wing performance using the original simplified equations."""
    area = span * chord
    aspect_ratio = span ** 2 / area
    cl = CL_PER_DEG * aoa_deg
    cd = CD0 + (cl ** 2) / (math.pi * E * aspect_ratio)
    q = 0.5 * RHO * velocity ** 2
    lift = q * area * cl
    drag = q * area * cd
    ld_ratio = lift / drag if drag != 0 else 0
    return {
        "Area": area,
        "Aspect Ratio": aspect_ratio,
        "CL": cl,
        "CD": cd,
        "Lift": lift,
        "Drag": drag,
        "L/D": ld_ratio,
    }
