"""Semi-empirical winglet / tip-device performance estimates.

These correlations estimate the *induced-drag benefit* and *profile-drag
penalty* of common tip devices from geometry. They are simplified
preliminary design estimates based on published trends and effective-span
arguments, NOT CFD or wind-tunnel validated results. Any winglet candidate
should be validated with the CFD workspace (or wind tunnel) before use.

Definitions
-----------
winglet_height_m : winglet height measured along its own axis (0 for none)
cant_deg         : angle from vertical (0 = vertical winglet, 90 = horizontal)
toe_deg          : toe-in angle relative to the freestream (positive = inboard)
sweep_deg        : winglet leading-edge sweep
winglet_taper    : tip chord / root chord of the winglet

Model summary
-------------
1. Effective span  b_eff = b + 2 * eta_span * h * sin(cant)  (canted projection)
   plus a small height-dependent benefit for vertical devices.
2. Effective aspect ratio AR_eff = AR * (b_eff / b)^2.
3. Oswald efficiency increment de: blended > canted > raked > fence.
4. Winglet wetted-area profile drag added to CD0:
   dCD0 = Cf * k_exposed * (2 * S_wet_winglet) / S_ref
5. Toe angle effect on profile drag (small quadratic penalty, tiny tip
   loading benefit near zero).
6. Fence: vortex-fence effect modelled as a small Oswald efficiency gain
   with a small skin-friction penalty (no span extension).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

from core.models import WingDesign

# Configuration coefficients (engineering estimates)
_CONFIG_COEFFS = {
    # eta_span: fraction of cant-projected height that behaves like span
    # de_max  : maximum Oswald efficiency increment for an "ideal" sized device
    # h_ref   : reference height (in chords) for the benefit saturation
    # cd0_k   : multiplier on winglet wetted-area drag contribution
    # h_opt_c : preferred winglet height in root chords for sizing penalty
    "blended": dict(eta_span=0.78, de_max=0.050, h_ref=0.30, cd0_k=1.00, h_opt_c=0.45),
    "canted": dict(eta_span=0.66, de_max=0.040, h_ref=0.28, cd0_k=0.95, h_opt_c=0.40),
    "raked": dict(eta_span=0.35, de_max=0.018, h_ref=0.20, cd0_k=0.55, h_opt_c=0.30),
    "fence": dict(eta_span=0.0, de_max=0.015, h_ref=0.10, cd0_k=0.30, h_opt_c=0.10),
}
_CONFIG_ORDER = ("none", "blended", "canted", "raked", "fence")
CONFIG_LABELS = {
    "none": "No winglet",
    "blended": "Blended winglet",
    "canted": "Canted winglet",
    "raked": "Raked wingtip",
    "fence": "Wing fence",
}


@dataclass
class WingletEstimate:
    config: str
    label: str
    height_m: float
    cant_deg: float
    toe_deg: float
    sweep_deg: float
    b_eff_m: float
    ar_eff: float
    oswald_delta: float
    cd0_delta: float
    cdi_reduction_pct: float
    ld_ratio_factor: float
    net_ld_change_pct: float
    provenance: str = "SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD"

    def to_dict(self) -> dict:
        return asdict(self)


def _height_factor(cfg: str, height_m: float, root_chord: float) -> float:
    """Benefit saturation factor in [0, 1] for a device of given height."""
    if height_m <= 0 or root_chord <= 0:
        return 0.0
    c = _CONFIG_COEFFS[cfg]
    hc = height_m / root_chord
    # tanh-like saturation: benefit grows quickly then levels off
    return math.tanh(hc / max(c["h_ref"], 1e-6) * 1.2)


def estimate_effect(design: WingDesign, cl: float, cd0_airfoil: float,
                    cd0_extra: float, base_e: float, base_ar: float,
                    include_toe: bool = True) -> WingletEstimate:
    """Estimate the effect of the design's winglet configuration.

    Parameters are the clean-wing values at the operating point so that the
    increment can be compared on a like-for-like basis.
    """
    cfg = design.winglet_type if design.winglet_type in _CONFIG_COEFFS else "none"
    h = max(0.0, float(design.winglet_height_m)) if cfg != "none" else 0.0
    cant = float(design.winglet_cant_deg)
    toe = float(design.winglet_toe_deg) if include_toe else 0.0
    sweep = float(design.winglet_sweep_deg)
    cr = max(design.root_chord_m, 1e-6)
    b = design.span_m
    s = 0.5 * (design.root_chord_m + design.tip_chord_m) * b
    ar = max(base_ar, 1e-6)

    if cfg == "none" or h <= 0.0:
        cdi0 = cl * cl / (math.pi * base_e * base_ar) if base_e > 0 else 0.0
        cd0_base = cd0_airfoil + cd0_extra
        return WingletEstimate(
            config="none", label=CONFIG_LABELS["none"], height_m=0.0, cant_deg=cant,
            toe_deg=0.0, sweep_deg=sweep, b_eff_m=b, ar_eff=ar, oswald_delta=0.0,
            cd0_delta=0.0, cdi_reduction_pct=0.0, ld_ratio_factor=1.0,
            net_ld_change_pct=0.0,
        )

    c = _CONFIG_COEFFS[cfg]
    cant_rad = math.radians(max(0.0, min(90.0, cant)))
    hf = _height_factor(cfg, h, cr)

    # Effective span extension: canted projection + vertical "end-plate" effect
    projected = h * math.sin(cant_rad)
    vertical = h * math.cos(cant_rad)
    b_eff = b + 2.0 * (c["eta_span"] * projected + 0.10 * hf * vertical * (0.35 if cfg in ("blended", "canted") else 0.1))
    b_eff = min(b_eff, b + 2.0 * h)

    # Oswald efficiency increment (saturating with height)
    de = c["de_max"] * hf
    if cfg == "fence":
        de = c["de_max"] * (0.6 + 0.4 * hf)
    e_eff = min(0.97, base_e + de)
    ar_eff = ar * (b_eff / b) ** 2

    # Wetted-area profile drag of the winglet pair
    rc_w = cr * float(design.winglet_taper) * 0.75   # winglet root chord (est.)
    tc_w = rc_w * float(design.winglet_taper)
    area_w = 0.5 * (rc_w + tc_w) * h                 # planform area of ONE winglet
    k_exposed = 2.2                                  # both surfaces + wetted factor
    cf = 0.0038                                      # turbulent flat-plate Cf estimate
    dcd0 = c["cd0_k"] * cf * k_exposed * (2.0 * area_w) / s
    if cfg == "fence":
        # Fence: small chordwise fence plates, independent of "height" beyond a limit
        fence_span = min(h, 0.15 * cr) if h > 0 else 0.0
        area_f = 2.0 * 0.06 * cr * fence_span * 2.0
        dcd0 = 0.0035 * (2.0 * area_f) / s + 0.00005

    # Toe angle: small profile drag penalty (deg^2) and negligible lift effect
    toe_penalty = 0.0
    if include_toe and abs(toe) > 0.0:
        toe_penalty = 2.5e-5 * toe * toe * (0.5 + hf)
        dcd0 += toe_penalty
        # small benefit from slight toe-in (~2 deg) is ignored: conservative

    # Sweep effect on winglet efficiency (swept winglets slightly less effective)
    if sweep > 50.0:
        de *= max(0.6, 1.0 - 0.004 * (sweep - 50.0))
        e_eff = min(0.97, base_e + de)

    cdi0 = cl * cl / (math.pi * base_e * base_ar)
    cdi1 = cl * cl / (math.pi * e_eff * ar_eff)
    cd0_base = cd0_airfoil + cd0_extra
    cd_base = cd0_base + cdi0
    cd_new = cd0_base + dcd0 + cdi1
    ld_factor = (cd_base / cd_new) if cd_new > 0 and cd_base > 0 else 1.0
    cdi_red = (1.0 - cdi1 / cdi0) * 100.0 if cdi0 > 0 else 0.0
    return WingletEstimate(
        config=cfg, label=CONFIG_LABELS[cfg], height_m=h, cant_deg=cant, toe_deg=toe,
        sweep_deg=sweep, b_eff_m=float(b_eff), ar_eff=float(ar_eff),
        oswald_delta=float(e_eff - base_e), cd0_delta=float(dcd0),
        cdi_reduction_pct=float(cdi_red), ld_ratio_factor=float(ld_factor),
        net_ld_change_pct=float((ld_factor - 1.0) * 100.0),
    )


def recommended_height(design: WingDesign) -> float:
    """Preliminary 'sweet spot' winglet height (toe/cant held at user values)."""
    cfg = design.winglet_type if design.winglet_type in _CONFIG_COEFFS else "none"
    if cfg in ("none", "raked", "fence"):
        return float(design.winglet_height_m) if cfg != "none" else 0.0
    return _CONFIG_COEFFS[cfg]["h_opt_c"] * design.root_chord_m
