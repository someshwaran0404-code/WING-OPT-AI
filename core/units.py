"""Unit conversion utilities (SI base for all internal calculations)."""
from __future__ import annotations

# Multiplicative conversions to SI
_LENGTH = {"m": 1.0, "cm": 0.01, "mm": 0.001, "ft": 0.3048, "in": 0.0254, "km": 1000.0}
_SPEED = {"m/s": 1.0, "km/h": 1.0 / 3.6, "mph": 0.44704, "kt": 0.5144444444444445, "ft/s": 0.3048}
_FORCE = {"N": 1.0, "kN": 1000.0, "lbf": 4.4482216152605, "kgf": 9.80665}
_MASS = {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "t": 1000.0}
_AREA = {"m2": 1.0, "cm2": 1e-4, "ft2": 0.09290304, "in2": 0.00064516}
_PRESSURE = {"Pa": 1.0, "kPa": 1000.0, "bar": 1e5, "psi": 6894.757293168, "atm": 101325.0, "lbf/ft2": 47.88025898033584}
_ANGLE = {"deg": 1.0, "rad": 57.29577951308232}


class UnitError(ValueError):
    pass


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a value between supported engineering units."""
    if from_unit == to_unit:
        return float(value)

    # Temperature requires offsets
    if from_unit in ("K", "degC", "degF") and to_unit in ("K", "degC", "degF"):
        k = _to_kelvin(value, from_unit)
        return _from_kelvin(k, to_unit)

    for table in (_LENGTH, _SPEED, _FORCE, _MASS, _AREA, _PRESSURE, _ANGLE):
        if from_unit in table and to_unit in table:
            base = float(value) * table[from_unit]
            return base / table[to_unit]
    raise UnitError(f"Unsupported conversion: {from_unit} -> {to_unit}")


def _to_kelvin(value: float, unit: str) -> float:
    if unit == "K":
        return float(value)
    if unit == "degC":
        return float(value) + 273.15
    return (float(value) - 32.0) * 5.0 / 9.0 + 273.15


def _from_kelvin(value: float, unit: str) -> float:
    if unit == "K":
        return value
    if unit == "degC":
        return value - 273.15
    return (value - 273.15) * 9.0 / 5.0 + 32.0


def m_to_ft(v: float) -> float:
    return v / 0.3048


def ft_to_m(v: float) -> float:
    return v * 0.3048


def ms_to_kt(v: float) -> float:
    return v / 0.5144444444444445


def kt_to_ms(v: float) -> float:
    return v * 0.5144444444444445


def ms_to_kmh(v: float) -> float:
    return v * 3.6


def kmh_to_ms(v: float) -> float:
    return v / 3.6


def n_to_lbf(v: float) -> float:
    return v / 4.4482216152605


def lbf_to_n(v: float) -> float:
    return v * 4.4482216152605


def deg_to_rad(deg: float) -> float:
    return float(deg) * 3.141592653589793 / 180.0


def rad_to_deg(rad: float) -> float:
    return float(rad) * 180.0 / 3.141592653589793


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Hermite smoothstep clamped to [0, 1]."""
    if edge0 == edge1:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)
