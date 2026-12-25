"""International Standard Atmosphere (ISA) model and transport properties.

Implements the 1976 ISA piecewise-linear temperature profile for the
troposphere / lower stratosphere and Sutherland's law for dynamic viscosity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from core.constants import (
    G0, R_AIR, GAMMA_AIR, T0, P0, LAPSE_RATE, MU0, SUTHERLAND_T0,
    SUTHERLAND_S, MIN_ALTITUDE_M, MAX_ALTITUDE_M,
)

# ISA layers: (top altitude [m], temperature lapse rate [K/m]) starting at sea level
_ISA_LAYERS = (
    (11000.0, -0.0065),
    (20000.0, 0.0),
    (32000.0, 0.0010),
    (47000.0, 0.0028),
    (86000.0, 0.0),
)


@dataclass(frozen=True)
class AtmosphereState:
    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_ms: float
    dynamic_viscosity_pa_s: float
    kinematic_viscosity_m2_s: float

    def to_dict(self) -> dict:
        return {
            "altitude_m": self.altitude_m,
            "temperature_k": self.temperature_k,
            "pressure_pa": self.pressure_pa,
            "density_kg_m3": self.density_kg_m3,
            "speed_of_sound_ms": self.speed_of_sound_ms,
            "dynamic_viscosity_pa_s": self.dynamic_viscosity_pa_s,
            "kinematic_viscosity_m2_s": self.kinematic_viscosity_m2_s,
        }


def isa_atmosphere(altitude_m: float = 0.0) -> AtmosphereState:
    """Compute ISA atmospheric properties at geopotential altitude.

    Valid for -500 m to 47 km (the model is capped at the 47 km layer).
    """
    h = float(altitude_m)
    if not math.isfinite(h):
        raise ValueError("Altitude must be a finite number.")
    if h < MIN_ALTITUDE_M or h > 47000.0:
        raise ValueError(
            f"Altitude {h} m is outside the supported ISA range "
            f"({MIN_ALTITUDE_M:.0f} m to 47000 m)."
        )
    # Hydrostatic integration layer by layer from sea level.
    t_base, p_base, h_base = T0, P0, 0.0
    t = T0
    p = P0
    for h_top, lapse in _ISA_LAYERS:
        if h <= h_top:
            if abs(lapse) < 1e-12:
                t = t_base
                p = p_base * math.exp(-G0 * (h - h_base) / (R_AIR * t_base))
            else:
                t = t_base + lapse * (h - h_base)
                p = p_base * (t / t_base) ** (-G0 / (R_AIR * lapse))
            break
        # Advance the base state to the top of the current layer.
        if abs(lapse) < 1e-12:
            p_top = p_base * math.exp(-G0 * (h_top - h_base) / (R_AIR * t_base))
            t_top_actual = t_base
        else:
            t_top_actual = t_base + lapse * (h_top - h_base)
            p_top = p_base * (t_top_actual / t_base) ** (-G0 / (R_AIR * lapse))
        p_base, t_base, h_base = p_top, t_top_actual, h_top

    rho = p / (R_AIR * t)
    a = math.sqrt(GAMMA_AIR * R_AIR * t)
    mu = MU0 * (t / SUTHERLAND_T0) ** 1.5 * (SUTHERLAND_T0 + SUTHERLAND_S) / (t + SUTHERLAND_S)
    nu = mu / rho
    return AtmosphereState(
        altitude_m=h,
        temperature_k=t,
        pressure_pa=p,
        density_kg_m3=rho,
        speed_of_sound_ms=a,
        dynamic_viscosity_pa_s=mu,
        kinematic_viscosity_m2_s=nu,
    )


# ---------------------------------------------------------------------------
# Unit conversions (pressure altitude <-> geometric altitude)
# ---------------------------------------------------------------------------
def geometric_to_geopotential(altitude_m: float) -> float:
    """Convert geometric altitude [m] to geopotential altitude [m]."""
    re = 6356766.0
    return re * altitude_m / (re + altitude_m)


def geopotential_to_geometric(altitude_m: float) -> float:
    re = 6356766.0
    return re * altitude_m / (re - altitude_m)


def dynamic_pressure(rho: float, velocity: float) -> float:
    """q = 0.5 * rho * V^2 [Pa]."""
    return 0.5 * rho * velocity * velocity


def mach_number(velocity: float, speed_of_sound: float) -> float:
    return velocity / speed_of_sound


def reynolds_number(rho: float, velocity: float, length: float, mu: float) -> float:
    """Re = rho * V * L / mu (guard against division by zero)."""
    if mu <= 0:
        raise ValueError("Dynamic viscosity must be positive.")
    return rho * velocity * length / mu


def standard_density(altitude_m: float = 0.0) -> float:
    return isa_atmosphere(altitude_m).density_kg_m3
