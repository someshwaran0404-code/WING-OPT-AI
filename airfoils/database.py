"""Airfoil property database and preliminary section-aerodynamics models.

The aerodynamic properties in ``AIRFOIL_SPECS`` are rounded engineering
estimates compiled from standard NACA design data / Abbott & von Doenhoff
"Theory of Wing Sections" trends. They are intended for conceptual and
preliminary sizing studies and are NOT a substitute for wind-tunnel polars
or viscous airfoil analysis (e.g. XFOIL at the actual Reynolds number).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import math
import re

import numpy as np

from airfoils.naca import AirfoilShape, build_shape, load_coordinate_file, load_dat_file


@dataclass(frozen=True)
class AirfoilProperties:
    name: str
    thickness_ratio: float
    camber_ratio: float
    camber_position: float
    alpha0_deg: float            # zero-lift angle [deg]
    cl_alpha_2d: float           # section lift-curve slope [1/rad]
    cl_max_2d: float             # section maximum lift coefficient (estimate)
    cd0_ref: float               # section minimum drag at reynolds_ref
    reynolds_ref: float
    cd0_exponent: float
    laminar: bool = False
    cl_design: float = 0.0       # laminar-bucket centre
    source: str = "NACA design data estimate"
    description: str = ""

    @property
    def alpha_stall_2d_deg(self) -> float:
        """Linear-model section stall angle (CL reaches CLmax)."""
        return self.alpha0_deg + math.degrees(self.cl_max_2d / self.cl_alpha_2d)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["alpha_stall_2d_deg"] = self.alpha_stall_2d_deg
        return d


# Built-in library. Values are preliminary estimates (see module docstring).
# name -> (cl_max_2d, cd0_ref, laminar, cl_design, note)
_LIBRARY = {
    "NACA 0006": (0.85, 0.0085, False, 0.0, "Symmetric thin section"),
    "NACA 0009": (1.00, 0.0078, False, 0.0, "Symmetric section, UAV tails / flying wings"),
    "NACA 0012": (1.20, 0.0080, False, 0.0, "Classic symmetric section, tails and aerobatic wings"),
    "NACA 0015": (1.25, 0.0088, False, 0.0, "Symmetric section, high structural depth"),
    "NACA 0018": (1.25, 0.0098, False, 0.0, "Symmetric thick section"),
    "NACA 2412": (1.55, 0.0085, False, 0.0, "General-purpose light aircraft / UAV section"),
    "NACA 2415": (1.55, 0.0090, False, 0.0, "Cambered, thicker 2412 variant"),
    "NACA 4412": (1.65, 0.0095, False, 0.0, "High-lift cambered general aviation section"),
    "NACA 4415": (1.70, 0.0100, False, 0.0, "High-lift cambered thick section"),
    "NACA 23012": (1.55, 0.0080, False, 0.3, "NACA 5-digit moderate camber, low pitching moment"),
    "NACA 23015": (1.55, 0.0085, False, 0.3, "NACA 5-digit moderate camber, thick"),
    "NACA 64-212": (1.30, 0.0060, True, 0.2, "NACA 6-series laminar section (real UIUC coordinates)"),
    "NACA 64A-010": (1.10, 0.0055, True, 0.0, "NACA 6-series symmetric laminar section (real UIUC coordinates)"),
}
REYNOLDS_REF = 3.0e6

_shape_cache: dict[str, AirfoilShape] = {}
_prop_cache: dict[str, AirfoilProperties] = {}
_custom_shapes: dict[str, AirfoilShape] = {}


def builtin_airfoil_names() -> list[str]:
    return list(_LIBRARY.keys())


def available_airfoil_names() -> list[str]:
    return builtin_airfoil_names() + sorted(_custom_shapes.keys())


def get_shape(name: str, n_points: int = 100) -> AirfoilShape:
    """Return the coordinate shape for an airfoil name (built-in or custom)."""
    if name in _custom_shapes:
        return _custom_shapes[name]
    key = f"{name}|{n_points}" if not name.startswith("NACA 64") else name
    if key in _shape_cache:
        return _shape_cache[key]
    if name.startswith("NACA 64"):
        shape = build_shape(name)
        _shape_cache[name] = shape
        return shape
    shape = build_shape(name, n_points=n_points)
    _shape_cache[key] = shape
    return shape


def _thin_airfoil_alpha0_deg(shape: AirfoilShape) -> float:
    """Zero-lift angle from thin-airfoil theory applied to the camber line."""
    n = 160
    beta = np.linspace(0.0, math.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yu = np.interp(x, shape.upper_x, shape.upper_y)
    yl = np.interp(x, shape.lower_x, shape.lower_y)
    z = 0.5 * (yu + yl)
    dzdx = np.gradient(z, x)
    integrand = dzdx * (np.cos(beta) - 1.0)
    integral = np.trapezoid(integrand, beta)
    return math.degrees(-integral / math.pi)


def _shape_camber(shape: AirfoilShape) -> tuple[float, float]:
    """Return (max camber, position) from the mean camber line."""
    beta = np.linspace(0.0, math.pi, 160)
    x = 0.5 * (1.0 - np.cos(beta))
    yu = np.interp(x, shape.upper_x, shape.upper_y)
    yl = np.interp(x, shape.lower_x, shape.lower_y)
    z = 0.5 * (yu + yl)
    i = int(np.argmax(z))
    return float(max(z[i], 0.0)), float(x[i])


def _shape_thickness(shape: AirfoilShape) -> float:
    beta = np.linspace(0.0, math.pi, 160)
    x = 0.5 * (1.0 - np.cos(beta))
    yu = np.interp(x, shape.upper_x, shape.upper_y)
    yl = np.interp(x, shape.lower_x, shape.lower_y)
    return float(np.max(yu - yl))


def _estimate_props_from_shape(shape: AirfoilShape, name: str, source: str) -> AirfoilProperties:
    """Preliminary property estimate for an arbitrary imported airfoil."""
    t = max(0.02, min(0.25, _shape_thickness(shape)))
    camber, camber_pos = _shape_camber(shape)
    alpha0 = _thin_airfoil_alpha0_deg(shape)
    cl_alpha = 2.0 * math.pi * (1.0 + 0.77 * t)
    cl_max = float(np.clip(1.05 + 1.5 * t + 10.0 * camber, 0.6, 1.85))
    cd0_ref = float(np.clip(0.0055 + 0.028 * t + 0.02 * camber, 0.005, 0.03))
    return AirfoilProperties(
        name=name, thickness_ratio=shape.thickness_ratio or t,
        camber_ratio=camber, camber_position=camber_pos,
        alpha0_deg=alpha0, cl_alpha_2d=cl_alpha, cl_max_2d=cl_max,
        cd0_ref=cd0_ref, reynolds_ref=REYNOLDS_REF, cd0_exponent=0.20,
        laminar=False, cl_design=0.0, source=source,
        description=shape.description or f"Imported airfoil ({source})",
    )


def get_properties(name: str) -> AirfoilProperties:
    """Return preliminary aerodynamic properties for an airfoil."""
    if name in _prop_cache:
        return _prop_cache[name]
    if name in _custom_shapes:
        props = _estimate_props_from_shape(_custom_shapes[name], name, "estimated from imported geometry")
        _prop_cache[name] = props
        return props
    if name not in _LIBRARY:
        raise KeyError(
            f"Airfoil '{name}' is not in the database. Available: {', '.join(available_airfoil_names())}"
        )
    shape = get_shape(name)
    alpha0 = _thin_airfoil_alpha0_deg(shape)
    t = _shape_thickness(shape)
    camber, camber_pos = _shape_camber(shape)
    cl_max, cd0_ref, laminar, cl_design, note = _LIBRARY[name]
    cl_alpha = 2.0 * math.pi * (1.0 + 0.77 * t)
    props = AirfoilProperties(
        name=name,
        thickness_ratio=float(t),
        camber_ratio=float(camber),
        camber_position=float(camber_pos),
        alpha0_deg=float(alpha0),
        cl_alpha_2d=float(cl_alpha),
        cl_max_2d=float(cl_max),
        cd0_ref=float(cd0_ref),
        reynolds_ref=REYNOLDS_REF,
        cd0_exponent=0.18 if laminar else 0.20,
        laminar=laminar,
        cl_design=cl_design,
        source="preliminary estimate compiled from NACA data trends",
        description=note,
    )
    _prop_cache[name] = props
    return props


def register_custom_airfoil(shape: AirfoilShape, name: str | None = None) -> AirfoilProperties:
    """Register an imported airfoil shape and return its estimated properties."""
    key = name or shape.name
    shape = AirfoilShape(**{**shape.__dict__, "name": key})
    _custom_shapes[key] = shape
    _prop_cache.pop(key, None)
    props = get_properties(key)
    return props


def register_custom_from_file(path: str | Path, name: str | None = None) -> AirfoilProperties:
    shape = load_coordinate_file(path, name=name)
    return register_custom_airfoil(shape)


def unregister_custom_airfoil(name: str) -> None:
    _custom_shapes.pop(name, None)
    _prop_cache.pop(name, None)


def custom_airfoil_payload() -> dict:
    """Serialise custom airfoils so they can be stored with a project."""
    return {
        name: {"x": [float(v) for v in s.x], "y": [float(v) for v in s.y],
               "description": s.description, "source": s.source}
        for name, s in _custom_shapes.items()
    }


def load_custom_airfoil_payload(payload: dict | None) -> None:
    if not payload:
        return
    for name, data in payload.items():
        if name in _custom_shapes:
            continue
        try:
            shape = _resample_from_arrays(name, data.get("x", []), data.get("y", []),
                                          data.get("source", "restored from project"))
            register_custom_airfoil(shape, name=name)
        except Exception:  # noqa: BLE001 - corrupt payload must not crash project load
            continue


def _resample_from_arrays(name: str, xs, ys, source: str) -> AirfoilShape:
    from airfoils.naca import _resample_shape
    return _resample_shape(name, np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), source)


def profile_drag(airfoil: AirfoilProperties, reynolds: float, cl: float) -> float:
    """Section zero-lift (profile) drag estimate at Reynolds number and CL.

    cd0(Re) = cd0_ref * (Re / Re_ref)^(-exponent), with an additional laminar
    bucket penalty for 6-series airfoils operating outside their low-drag range.
    """
    re = float(np.clip(reynolds, 2.0e4, 2.0e8))
    cd0 = airfoil.cd0_ref * (re / airfoil.reynolds_ref) ** (-airfoil.cd0_exponent)
    if airfoil.laminar:
        delta = abs(cl - airfoil.cl_design)
        bucket_half = 0.35
        if delta > bucket_half:
            cd0 += 0.0045 * ((delta - bucket_half) / 0.5) ** 1.3
    return float(np.clip(cd0, 0.0035, 0.08))


def airfoil_info(name: str) -> dict:
    """Convenience dictionary for GUI display."""
    p = get_properties(name)
    shape = get_shape(name)
    d = p.to_dict()
    d.update({
        "is_custom": name in _custom_shapes,
        "n_points": int(len(shape.x)),
        "thickness_pct": p.thickness_ratio * 100.0,
        "camber_pct": p.camber_ratio * 100.0,
        "camber_position_pct": p.camber_position * 100.0,
        "alpha_stall_2d_deg": p.alpha_stall_2d_deg,
    })
    return d


def reset_caches() -> None:
    _shape_cache.clear()
    _prop_cache.clear()
