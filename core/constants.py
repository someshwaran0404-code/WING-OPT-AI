"""Core engineering constants for WING-OPT AI.

All quantities are SI unless explicitly stated.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Reference / legacy constants (preserved from the original AI UAV Optimizer)
# ---------------------------------------------------------------------------
RHO_SL = 1.225            # sea-level air density [kg/m^3] (legacy constant)
CD0_LEGACY = 0.02         # legacy zero-lift drag coefficient
OSWALD_LEGACY = 0.85      # legacy Oswald efficiency factor
CL_SLOPE_LEGACY = 0.11    # legacy CL per degree of AoA

# ---------------------------------------------------------------------------
# Atmosphere / physics
# ---------------------------------------------------------------------------
G0 = 9.80665              # standard gravity [m/s^2]
R_AIR = 287.05287         # specific gas constant of dry air [J/(kg K)]
GAMMA_AIR = 1.4           # ratio of specific heats
T0 = 288.15               # ISA sea-level temperature [K]
P0 = 101325.0             # ISA sea-level pressure [Pa]
LAPSE_RATE = 0.0065       # tropospheric temperature lapse rate [K/m]
MU0 = 1.716e-5            # Sutherland reference dynamic viscosity [Pa s]
SUTHERLAND_T0 = 273.15   # [K]
SUTHERLAND_S = 110.4      # [K]

# ---------------------------------------------------------------------------
# Engineering model defaults
# ---------------------------------------------------------------------------
DEFAULT_ALTITUDE_M = 0.0
DEFAULT_VELOCITY_MS = 20.0
DEFAULT_AOA_DEG = 6.0

MIN_ALTITUDE_M = -500.0
MAX_ALTITUDE_M = 25000.0
MIN_VELOCITY_MS = 1.0
MAX_VELOCITY_MS = 350.0
MIN_AOA_DEG = -15.0
MAX_AOA_DEG = 30.0

# Compressibility validity limits for the preliminary model
MACH_WARN_INCOMPRESSIBLE = 0.30
MACH_WARN_TRANSONIC = 0.85
MACH_LIMIT = 1.0

# Wing geometry sanity limits [m]
MIN_SPAN_M = 0.2
MAX_SPAN_M = 120.0
MIN_CHORD_M = 0.02
MAX_CHORD_M = 30.0

# ---------------------------------------------------------------------------
# Aircraft class presets (conceptual targets - NOT design requirements)
# ---------------------------------------------------------------------------
AIRCRAFT_CLASSES = ("UAV", "Commercial", "Military")

AIRCRAFT_PRESETS = {
    "UAV": {
        "label": "UAV / Light Unmanned Aircraft",
        "airfoil": "NACA 2412",
        "span_m": 2.0,
        "root_chord_m": 0.35,
        "tip_chord_m": 0.21,
        "sweep_deg": 0.0,
        "dihedral_deg": 3.0,
        "twist_deg": -1.5,
        "winglet_type": "blended",
        "winglet_height_m": 0.12,
        "winglet_cant_deg": 60.0,
        "winglet_toe_deg": 0.0,
        "winglet_sweep_deg": 35.0,
        "mass_kg": 3.5,
        "velocity_ms": 20.0,
        "altitude_m": 200.0,
        "aoa_deg": 5.0,
    },
    "Commercial": {
        "label": "Commercial Transport (conceptual)",
        "airfoil": "NACA 64-212",
        "span_m": 35.8,
        "root_chord_m": 7.3,
        "tip_chord_m": 2.2,
        "sweep_deg": 27.0,
        "dihedral_deg": 6.0,
        "twist_deg": -3.0,
        "winglet_type": "blended",
        "winglet_height_m": 2.4,
        "winglet_cant_deg": 65.0,
        "winglet_toe_deg": 0.0,
        "winglet_sweep_deg": 40.0,
        "mass_kg": 70000.0,
        "velocity_ms": 230.0,
        "altitude_m": 11000.0,
        "aoa_deg": 2.5,
    },
    "Military": {
        "label": "Military / High-Speed (conceptual)",
        "airfoil": "NACA 23012",
        "span_m": 9.5,
        "root_chord_m": 4.2,
        "tip_chord_m": 1.1,
        "sweep_deg": 42.0,
        "dihedral_deg": 0.0,
        "twist_deg": -2.0,
        "winglet_type": "none",
        "winglet_height_m": 0.0,
        "winglet_cant_deg": 60.0,
        "winglet_toe_deg": 0.0,
        "winglet_sweep_deg": 40.0,
        "mass_kg": 14000.0,
        "velocity_ms": 280.0,
        "altitude_m": 9000.0,
        "aoa_deg": 3.0,
    },
}

# Labels for winglet configurations
WINGLET_TYPES = {
    "none": "No winglet",
    "blended": "Blended winglet",
    "canted": "Canted winglet",
    "raked": "Raked wingtip",
    "fence": "Wing fence (vortex fence)",
}
