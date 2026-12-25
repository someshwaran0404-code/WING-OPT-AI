"""Preliminary wing aerodynamic solver for WING-OPT AI.

Model overview (all results are PRELIMINARY ENGINEERING ESTIMATES):

* Atmosphere: 1976 International Standard Atmosphere (``core.atmosphere``).
* Lift slope: finite-wing Helmbold-style relation with sweep and
  Prandtl-Glauert compressibility correction, using the airfoil 2-D slope
  a0 ~ 2*pi*(1 + 0.77 t/c).
* Zero-lift angle: thin-airfoil value for the section, corrected for sweep.
* Twist: linear washout contributes its area-weighted mean to the wing
  effective incidence and increases usable CLmax modestly.
* Stall: linear lift is capped at the wing CLmax (0.9 * cl_max_2d *
  sqrt(cos(sweep)) with a small washout benefit). Beyond stall a heuristic
  post-stall lift decay and drag rise are applied. This is NOT a
  Navier-Stokes stall model.
* Drag: CD = CD0(Re, CL) + CDi + CDwave.
  - CD0: section profile drag from the airfoil database with a turbulent /
    laminar Reynolds-number scaling and a laminar-bucket penalty.
  - CDi = CL^2 / (pi * e * AR_eff): Oswald efficiency from Raymer's
    straight-wing relation with a sweep penalty, modified by the
    semi-empirical winglet model (``aerodynamics.winglets``).
  - CDwave: Lock's fourth-power drag-rise law above a Korn-estimated
    critical Mach number (applied only when M > Mcrit).
* Validity: subsonic attached flow. M > 0.3 triggers a compressibility
  warning; M > Mcrit adds wave drag; M >= 1.0 is outside the model's
  validity and flagged. Low Reynolds numbers (< 5e4) are flagged.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from core.atmosphere import isa_atmosphere, dynamic_pressure
from core.constants import (
    MACH_WARN_INCOMPRESSIBLE, MACH_WARN_TRANSONIC, G0,
)
from core.models import WingDesign, FlightCondition, AeroResult
from airfoils.database import get_properties, profile_drag, AirfoilProperties
from aerodynamics import winglets as winglet_model


# ---------------------------------------------------------------------------
# Basic geometry helpers (also mirrored in geometry.wing with richer outputs)
# ---------------------------------------------------------------------------
def wing_area(span: float, root_chord: float, tip_chord: float) -> float:
    return 0.5 * (root_chord + tip_chord) * span


def aspect_ratio(span: float, area: float) -> float:
    if area <= 0:
        return 0.0
    return span * span / area


def mean_aerodynamic_chord(root_chord: float, tip_chord: float) -> float:
    lam = tip_chord / root_chord if root_chord > 0 else 0.0
    return (2.0 / 3.0) * root_chord * (1.0 + lam + lam * lam) / (1.0 + lam)


def mac_spanwise_position(span: float, root_chord: float, tip_chord: float) -> float:
    lam = tip_chord / root_chord if root_chord > 0 else 0.0
    return (span / 6.0) * (1.0 + 2.0 * lam) / (1.0 + lam)


def mean_twist_deg(taper_ratio: float, twist_deg: float) -> float:
    """Area-weighted (chord-weighted) mean twist for linear twist (root = 0)."""
    lam = max(taper_ratio, 1e-6)
    return twist_deg * (1.0 + 2.0 * lam) / (3.0 * (1.0 + lam))


# ---------------------------------------------------------------------------
# Component models
# ---------------------------------------------------------------------------
def oswald_efficiency(ar: float, sweep_deg: float) -> float:
    """Preliminary clean-wing Oswald efficiency estimate.

    Raymer's straight-wing empirical relation with an additional sweep
    penalty derived from swept-wing efficiency trends. Typical uncertainty
    is about +/-0.05; CFD or wind-tunnel polars should replace it for
    detailed work.
    """
    ar_c = float(np.clip(ar, 1.0, 40.0))
    e_ray = 1.78 * (1.0 - 0.045 * ar_c ** 0.68) - 0.64
    sweep = math.radians(max(0.0, min(70.0, sweep_deg)))
    e = e_ray * (1.0 - 0.22 * math.sin(sweep) ** 2)
    return float(np.clip(e, 0.55, 0.92))


def lift_curve_slope_3d(a0_per_rad: float, ar: float, sweep_deg: float, mach: float) -> float:
    """Finite-wing lift-curve slope [1/rad] with sweep and compressibility.

    Helmbold-type relation with the Prandtl-Glauert factor applied to the
    Mach number normal to the sweep line (approximated with quarter-chord
    sweep). Valid for subcritical attached flow.
    """
    m = float(np.clip(mach, 0.0, 0.90))
    beta = math.sqrt(max(1.0 - m * m, 0.10))
    lam = math.radians(max(-20.0, min(70.0, sweep_deg)))
    kappa = max(a0_per_rad / (2.0 * math.pi), 0.50)
    term = (ar * beta / kappa) ** 2 * (1.0 + (math.tan(lam) ** 2) / (beta * beta)) + 4.0
    return float(2.0 * math.pi * ar / (2.0 + math.sqrt(term)))


def critical_mach(cl: float, thickness_ratio: float, sweep_deg: float,
                  airfoil: AirfoilProperties) -> float:
    """Korn-relation critical Mach estimate with sweep correction."""
    kappa_a = 0.95 if airfoil.laminar else 0.87
    t = max(0.02, float(thickness_ratio))
    mcrit_2d = kappa_a - 0.1 * abs(cl) - t
    cos_sweep = max(0.40, math.cos(math.radians(max(0.0, min(65.0, sweep_deg)))))
    return float(min(0.92, max(0.30, mcrit_2d / cos_sweep)))


def wing_cl_max(airfoil: AirfoilProperties, sweep_deg: float, twist_deg: float) -> float:
    """Preliminary finite-wing maximum lift coefficient estimate."""
    sweep = math.radians(max(0.0, min(70.0, sweep_deg)))
    factor = 0.90 * max(0.55, math.cos(sweep)) ** 0.5
    if twist_deg < 0:  # washout improves usable CLmax by delaying tip stall
        factor *= 1.0 + min(0.08, -math.radians(twist_deg) * 0.5)
    return float(airfoil.cl_max_2d * factor)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyze(design: WingDesign, flight: FlightCondition,
            include_winglet: bool = True) -> AeroResult:
    """Compute the preliminary aerodynamic performance of a wing design."""
    design.validate()
    flight.validate()

    atm = isa_atmosphere(flight.altitude_m)
    rho = atm.density_kg_m3
    mu = atm.dynamic_viscosity_pa_s
    a_sound = atm.speed_of_sound_ms

    span, cr, ct = float(design.span_m), float(design.root_chord_m), float(design.tip_chord_m)
    area = wing_area(span, cr, ct)
    ar = aspect_ratio(span, area)
    mac = mean_aerodynamic_chord(cr, ct)
    taper = ct / cr

    velocity = float(flight.velocity_ms)
    aoa = float(flight.aoa_deg)
    v2 = velocity * velocity
    q = dynamic_pressure(rho, velocity)
    mach = velocity / a_sound
    reynolds = rho * velocity * mac / mu

    props = get_properties(design.airfoil)
    sweep = float(design.sweep_deg)
    twist = float(design.twist_deg)
    cos_sweep = max(0.35, math.cos(math.radians(max(0.0, min(70.0, sweep)))))

    # --- lift-curve slope and zero-lift angle --------------------------------
    a3d = lift_curve_slope_3d(props.cl_alpha_2d, ar, sweep, mach)
    alpha0_wing = props.alpha0_deg / cos_sweep
    twist_mean = mean_twist_deg(taper, twist)
    alpha_eff = aoa + twist_mean

    cl_max_w = wing_cl_max(props, sweep, twist)
    cl_linear = a3d * math.radians(alpha_eff - alpha0_wing)
    alpha_stall_wing_eff = alpha0_wing + math.degrees(cl_max_w / a3d)   # effective angle
    alpha_stall_freestream = alpha_stall_wing_eff - twist_mean

    warnings: list[str] = []
    stalled = False
    if cl_linear > cl_max_w:
        stalled = True
        excess = alpha_eff - alpha_stall_wing_eff
        cl = cl_max_w * max(0.72, 1.0 - 0.022 * max(0.0, excess))
        cl = max(cl, 0.72 * cl_max_w)
    elif cl_linear < -0.80 * cl_max_w:
        cl = -0.80 * cl_max_w
        stalled = True
        warnings.append(
            "Negative-lift stall: the wing exceeds its negative CL limit (not modelled in detail)."
        )
    else:
        cl = cl_linear

    stall_margin = alpha_stall_freestream - aoa

    # --- drag components -----------------------------------------------------
    cd0_airfoil = profile_drag(props, reynolds, cl)

    e_base = oswald_efficiency(ar, sweep)
    if include_winglet and design.winglet_type != "none":
        w_est = winglet_model.estimate_effect(
            design, cl, cd0_airfoil, 0.0, e_base, ar, include_toe=True
        )
        e_eff = float(np.clip(e_base + w_est.oswald_delta, 0.55, 0.97))
        ar_eff = w_est.ar_eff
        cd0_w = w_est.cd0_delta
        winglet_payload = w_est.to_dict()
    else:
        e_eff = e_base
        ar_eff = ar
        cd0_w = 0.0
        winglet_payload = None

    cd0 = cd0_airfoil + cd0_w
    cdi = (cl * cl) / (math.pi * e_eff * ar_eff) if (e_eff > 0 and ar_eff > 0) else 0.0

    mcrit = critical_mach(cl, props.thickness_ratio, sweep, props)
    cd_wave = 0.0
    if mach > mcrit:
        m_for_wave = min(mach, 1.0)
        cd_wave = min(0.20, 20.0 * (m_for_wave - mcrit) ** 4)

    # Post-stall separated-flow drag penalty (heuristic)
    cd_sep = 0.0
    if stalled and cl_linear > cl_max_w:
        excess_deg = max(0.0, alpha_eff - alpha_stall_wing_eff)
        cd_sep = 0.02 * (1.0 - math.exp(-excess_deg / 3.0)) + 0.0025 * excess_deg

    cd = cd0 + cdi + cd_wave + cd_sep
    cd = max(cd, 0.001)
    ld = cl / cd if cd > 0 else 0.0

    lift_n = q * area * cl
    drag_n = q * area * cd

    # --- warnings / notes ----------------------------------------------------
    if mach > MACH_WARN_TRANSONIC:
        warnings.append(
            f"Mach {mach:.3f} is in the transonic regime; this subsonic preliminary model is not "
            "validated here. Use transonic CFD for drag divergence and shock effects."
        )
    elif mach > MACH_WARN_INCOMPRESSIBLE:
        warnings.append(
            f"Mach {mach:.3f} > 0.30: Prandtl-Glauert compressibility corrections are approximate."
        )
    if mach >= 1.0:
        warnings.append(
            "Supersonic flight (Mach >= 1.0) is outside the validity of this preliminary model."
        )
    if mach > mcrit and mach < 1.0:
        warnings.append(
            f"Mach {mach:.3f} exceeds the estimated critical Mach ({mcrit:.3f}); "
            f"wave drag estimate CDwave = {cd_wave:.4f} included."
        )
    if stalled and cl_linear > cl_max_w:
        warnings.append(
            f"STALL: effective section incidence exceeds the wing CLmax limit by "
            f"{-stall_margin:.1f} deg. Post-stall estimates are heuristic and unreliable."
        )
    elif 0.0 <= stall_margin < 2.0:
        warnings.append(
            f"Low stall margin: {stall_margin:.1f} deg to the estimated CLmax limit. "
            "Avoid manoeuvring near this condition."
        )
    # Tip-stall tendency for low/negative washout at high incidence
    tip_alpha = aoa + twist
    tip_stall_angle = props.alpha0_deg + math.degrees(props.cl_max_2d / props.cl_alpha_2d)
    if tip_alpha > 0.92 * tip_stall_angle and not stalled:
        warnings.append(
            "Tip section is approaching its 2-D stall angle; add washout (negative twist) "
            "or reduce incidence to preserve aileron effectiveness."
        )
    if reynolds < 5.0e4:
        warnings.append(
            f"Reynolds number {reynolds:.2e} is very low; airfoil data are extrapolated and "
            "laminar separation bubbles are not modelled."
        )
    if design.winglet_type != "none" and design.winglet_height_m > 0 and include_winglet:
        warnings.append(
            "Winglet increments are semi-empirical preliminary estimates (not CFD validated)."
        )

    return AeroResult(
        area_m2=area, aspect_ratio=ar, mac_m=mac, taper_ratio=taper,
        wing_loading_n_m2=design.mass_kg * G0 / area,
        velocity_ms=velocity, altitude_m=float(flight.altitude_m), aoa_deg=aoa,
        rho_kg_m3=rho, mu_pa_s=mu, speed_of_sound_ms=a_sound, mach=mach,
        reynolds=reynolds, dynamic_pressure_pa=q,
        cl=float(cl), cd=float(cd), cl_cd=float(ld),
        cd0=float(cd0), cdi=float(cdi), cd_wave=float(cd_wave), oswald_e=float(e_eff),
        lift_n=float(lift_n), drag_n=float(drag_n),
        cl_alpha_per_rad=float(a3d), alpha0_deg=float(alpha0_wing),
        alpha_stall_deg=float(alpha_stall_freestream),
        stall_margin_deg=float(stall_margin), cl_max_wing=float(cl_max_w),
        stalled=bool(stalled),
        swept_correction=abs(sweep) > 1e-6,
        compressibility_applied=bool(mach > MACH_WARN_INCOMPRESSIBLE),
        warning_list=warnings,
        winglet_estimate=winglet_payload,
    )


# ---------------------------------------------------------------------------
# Sweeps and distributions
# ---------------------------------------------------------------------------
def alpha_sweep(design: WingDesign, flight: FlightCondition,
                alpha_min: float = -4.0, alpha_max: float = 16.0,
                n: int = 41) -> list[AeroResult]:
    """Sweep angle of attack at fixed speed and altitude."""
    alphas = np.linspace(float(alpha_min), float(alpha_max), int(n))
    out = []
    for a in alphas:
        fc = flight.clone(aoa_deg=float(a))
        try:
            out.append(analyze(design, fc))
        except ValueError:
            continue
    return out


def velocity_sweep(design: WingDesign, flight: FlightCondition,
                   v_min: float | None = None, v_max: float | None = None,
                   n: int = 41) -> list[tuple[float, AeroResult]]:
    """Sweep flight velocity at fixed altitude and AoA."""
    if v_min is None:
        v_min = max(5.0, flight.velocity_ms * 0.4)
    if v_max is None:
        v_max = min(340.0, flight.velocity_ms * 1.6)
    if v_max <= v_min:
        v_max = v_min + 1.0
    out: list[tuple[float, AeroResult]] = []
    for v in np.linspace(float(v_min), float(v_max), int(n)):
        fc = flight.clone(velocity_ms=float(v))
        try:
            out.append((float(v), analyze(design, fc)))
        except ValueError:
            continue
    return out


def multi_condition_analysis(design: WingDesign,
                             conditions: Iterable[tuple[str, FlightCondition]]
                             ) -> list[tuple[str, FlightCondition, AeroResult]]:
    """Analyse a list of named flight conditions."""
    out = []
    for label, fc in conditions:
        out.append((label, fc, analyze(design, fc)))
    return out


def schrenk_spanwise_loading(design: WingDesign, cl_wing: float, n: int = 81) -> dict:
    """Schrenk's approximation of the spanwise lift distribution (half wing).

    The local lift distribution is the mean of the planform-shaped and the
    elliptic distributions, both normalised to the same total lift. This is a
    classical preliminary design method for spanwise loading: it is not a
    lifting-line/VLM solution and does not model winglets explicitly.
    """
    b = float(design.span_m)
    cr = float(design.root_chord_m)
    ct = float(design.tip_chord_m)
    s = b / 2.0
    area = 0.5 * (cr + ct) * b
    y = np.linspace(0.0, s, int(n))
    chord = cr + (ct - cr) * (y / s)
    g_plan = chord / area
    eta = y / s
    g_ell = (4.0 / (math.pi * b)) * np.sqrt(np.maximum(0.0, 1.0 - eta * eta))
    g = 0.5 * (g_plan + g_ell)
    cl_section = area * cl_wing * g / chord
    lift_per_span = cl_wing * area * g          # L'(y)/q  [m]
    return {
        "y_m": y, "eta": eta, "chord_m": chord, "cl_section": cl_section,
        "lift_per_span_q": lift_per_span,
        "cl_wing": float(cl_wing),
        "provenance": "Schrenk approximation (preliminary, inviscid)",
    }


def derive_force_breakdown(result: AeroResult) -> dict:
    """Return drag components in Newtons and as percentages of total drag."""
    qs = result.dynamic_pressure_pa * result.area_m2
    total = max(result.cd, 1e-9)
    return {
        "profile_n": qs * result.cd0,
        "induced_n": qs * result.cdi,
        "wave_n": qs * result.cd_wave,
        "total_n": result.drag_n,
        "profile_pct": 100.0 * result.cd0 / total,
        "induced_pct": 100.0 * result.cdi / total,
        "wave_pct": 100.0 * result.cd_wave / total,
    }
