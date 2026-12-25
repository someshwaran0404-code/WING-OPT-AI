"""Data models shared across WING-OPT AI.

These dataclasses are the single source of truth for the wing design,
flight condition and preliminary aerodynamic result.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import math
from typing import Any

from core.constants import (
    AIRCRAFT_PRESETS, AIRCRAFT_CLASSES, WINGLET_TYPES,
    MIN_SPAN_M, MAX_SPAN_M, MIN_CHORD_M, MAX_CHORD_M,
    MIN_ALTITUDE_M, MAX_ALTITUDE_M, MIN_VELOCITY_MS, MAX_VELOCITY_MS,
    MIN_AOA_DEG, MAX_AOA_DEG,
)


class ValidationError(ValueError):
    """Raised when user inputs fail engineering validation."""

    def __init__(self, errors):
        if isinstance(errors, str):
            errors = [errors]
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class WingDesign:
    """Parametric wing design definition (SI units, degrees)."""

    name: str = "Untitled Wing"
    aircraft_class: str = "UAV"
    airfoil: str = "NACA 2412"

    span_m: float = 2.0
    root_chord_m: float = 0.35
    tip_chord_m: float = 0.21
    sweep_deg: float = 0.0          # quarter-chord sweep
    dihedral_deg: float = 3.0
    twist_deg: float = -1.5         # tip twist relative to root (+ nose up, - washout)

    # Winglet / tip device
    winglet_type: str = "none"      # none | blended | canted | raked | fence
    winglet_height_m: float = 0.0
    winglet_cant_deg: float = 60.0  # angle from vertical: 0 = vertical, 90 = horizontal
    winglet_toe_deg: float = 0.0    # toe-in positive
    winglet_sweep_deg: float = 35.0
    winglet_taper: float = 0.4

    # Aircraft-level data used for wing loading only
    mass_kg: float = 3.5
    n_sections: int = 21

    # ------------------------------------------------------------------ props
    @property
    def taper_ratio(self) -> float:
        if self.root_chord_m <= 0:
            return 0.0
        return self.tip_chord_m / self.root_chord_m

    def set_taper_ratio(self, ratio: float) -> None:
        self.tip_chord_m = float(ratio) * self.root_chord_m

    @property
    def wing_loading_n_m2(self) -> float:
        area = 0.5 * (self.root_chord_m + self.tip_chord_m) * self.span_m
        return (self.mass_kg * 9.80665 / area) if area > 0 else 0.0

    # ------------------------------------------------------------ validation
    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        if self.aircraft_class not in AIRCRAFT_CLASSES:
            errors.append(f"Unknown aircraft class '{self.aircraft_class}'.")
        if not isinstance(self.airfoil, str) or not self.airfoil.strip():
            errors.append("An airfoil must be selected.")
        if self.winglet_type not in WINGLET_TYPES:
            errors.append(f"Unknown winglet configuration '{self.winglet_type}'.")

        def check_range(label, value, lo, hi):
            try:
                v = float(value)
            except (TypeError, ValueError):
                errors.append(f"{label} must be numeric.")
                return
            if not math.isfinite(v):
                errors.append(f"{label} must be finite.")
            elif v < lo or v > hi:
                errors.append(f"{label} = {v:g} is outside the supported range [{lo:g}, {hi:g}].")

        check_range("Wingspan", self.span_m, MIN_SPAN_M, MAX_SPAN_M)
        check_range("Root chord", self.root_chord_m, MIN_CHORD_M, MAX_CHORD_M)
        check_range("Tip chord", self.tip_chord_m, MIN_CHORD_M * 0.5, MAX_CHORD_M)
        check_range("Sweep angle", self.sweep_deg, -15.0, 70.0)
        check_range("Dihedral angle", self.dihedral_deg, -15.0, 15.0)
        check_range("Twist angle", self.twist_deg, -10.0, 10.0)
        check_range("Winglet height", self.winglet_height_m, 0.0, 10.0)
        check_range("Winglet cant angle", self.winglet_cant_deg, 0.0, 90.0)
        check_range("Winglet toe angle", self.winglet_toe_deg, -15.0, 15.0)
        check_range("Winglet sweep angle", self.winglet_sweep_deg, 0.0, 75.0)
        check_range("Winglet taper ratio", self.winglet_taper, 0.1, 1.0)
        check_range("Mass", self.mass_kg, 0.01, 500000.0)

        if not isinstance(self.n_sections, int) or not (5 <= self.n_sections <= 101):
            errors.append("Section count must be an integer between 5 and 101.")
        if self.taper_ratio > 3.0:
            errors.append("Tip chord is more than 3x the root chord; check the geometry.")
        if self.winglet_type == "none" and self.winglet_height_m > 0:
            # Not an error: the height is simply retained for later use.
            pass
        return errors

    def validate(self) -> None:
        errs = self.validation_errors()
        if errs:
            raise ValidationError(errs)

    # --------------------------------------------------------------- (de)ser
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WingDesign":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in allowed}
        if "n_sections" in clean:
            clean["n_sections"] = int(clean["n_sections"])
        return cls(**clean)

    @classmethod
    def preset(cls, aircraft_class: str, name: str | None = None) -> "WingDesign":
        if aircraft_class not in AIRCRAFT_PRESETS:
            raise ValidationError(f"Unknown aircraft preset '{aircraft_class}'.")
        p = dict(AIRCRAFT_PRESETS[aircraft_class])
        p.pop("velocity_ms", None)
        p.pop("altitude_m", None)
        p.pop("aoa_deg", None)
        p.pop("label", None)
        p["aircraft_class"] = aircraft_class
        p["name"] = name or f"{aircraft_class} Wing"
        return cls(**p)

    def clone(self, **changes) -> "WingDesign":
        data = self.to_dict()
        data.update(changes)
        return WingDesign.from_dict(data)


@dataclass
class FlightCondition:
    """Freestream flight condition (SI units, AoA in degrees)."""

    velocity_ms: float = 20.0
    altitude_m: float = 0.0
    aoa_deg: float = 6.0

    def validation_errors(self) -> list[str]:
        errors = []
        for label, value, lo, hi in (
            ("Velocity", self.velocity_ms, MIN_VELOCITY_MS, MAX_VELOCITY_MS),
            ("Altitude", self.altitude_m, MIN_ALTITUDE_M, MAX_ALTITUDE_M),
            ("Angle of attack", self.aoa_deg, MIN_AOA_DEG, MAX_AOA_DEG),
        ):
            try:
                v = float(value)
            except (TypeError, ValueError):
                errors.append(f"{label} must be numeric.")
                continue
            if not math.isfinite(v):
                errors.append(f"{label} must be finite.")
            elif v < lo or v > hi:
                errors.append(f"{label} = {v:g} is outside the supported range [{lo:g}, {hi:g}].")
        return errors

    def validate(self) -> None:
        errs = self.validation_errors()
        if errs:
            raise ValidationError(errs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlightCondition":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in allowed}
        return cls(**clean)

    def clone(self, **changes) -> "FlightCondition":
        data = self.to_dict()
        data.update(changes)
        return FlightCondition.from_dict(data)


@dataclass
class AeroResult:
    """Preliminary aerodynamic analysis result at a single operating point.

    NOTE: These values come from a preliminary engineering model
    (finite-wing lifting-line corrections, empirical drag build-up and
    compressibility corrections). They are NOT CFD or wind-tunnel data.
    """

    # Geometry
    area_m2: float = 0.0
    aspect_ratio: float = 0.0
    mac_m: float = 0.0
    taper_ratio: float = 0.0
    wing_loading_n_m2: float = 0.0

    # Atmosphere / flight
    velocity_ms: float = 0.0
    altitude_m: float = 0.0
    aoa_deg: float = 0.0
    rho_kg_m3: float = 0.0
    mu_pa_s: float = 0.0
    speed_of_sound_ms: float = 0.0
    mach: float = 0.0
    reynolds: float = 0.0
    dynamic_pressure_pa: float = 0.0

    # Coefficients
    cl: float = 0.0
    cd: float = 0.0
    cl_cd: float = 0.0
    cd0: float = 0.0
    cdi: float = 0.0
    cd_wave: float = 0.0
    oswald_e: float = 0.0

    # Dimensional forces
    lift_n: float = 0.0
    drag_n: float = 0.0

    # Model bookkeeping
    cl_alpha_per_rad: float = 0.0
    alpha0_deg: float = 0.0
    alpha_stall_deg: float = 0.0
    stall_margin_deg: float = 0.0
    cl_max_wing: float = 0.0
    stalled: bool = False
    swept_correction: bool = False
    compressibility_applied: bool = False
    warning_list: list[str] = field(default_factory=list)
    winglet_estimate: dict[str, Any] | None = None
    provenance: str = "PRELIMINARY_ENGINEERING_ESTIMATE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def result_to_json(result: AeroResult | dict) -> str:
    if isinstance(result, AeroResult):
        result = result.to_dict()
    return json.dumps(result, indent=2, default=float)


# ---------------------------------------------------------------------------
# Feature vector used by the AI prediction engine
# ---------------------------------------------------------------------------
AI_FEATURES = [
    "thickness_ratio",
    "camber_ratio",
    "reynolds",
    "mach",
    "aoa_deg",
    "aspect_ratio",
    "taper_ratio",
    "sweep_deg",
    "twist_deg",
    "dihedral_deg",
]
AI_TARGETS = ["cl", "cd", "ld"]
