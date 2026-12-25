"""Feature engineering for surrogate AI prediction models.

The feature vector is derived *only* from wing geometry, airfoil section data
and atmospheric state. No aerodynamic target (CL, CD, L/D) is used as an input
feature, so the surrogate cannot trivially copy the answer.

Inputs (``core.models.AI_FEATURES``):
    thickness_ratio, camber_ratio, reynolds, mach, aoa_deg, aspect_ratio,
    taper_ratio, sweep_deg, twist_deg, dihedral_deg
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.models import AI_FEATURES, AI_TARGETS, WingDesign, FlightCondition
from core.atmosphere import isa_atmosphere
from geometry.wing import WingGeometry
from airfoils.database import get_properties


class FeatureError(ValueError):
    """Raised when a feature row cannot be constructed."""


def derive_features(design: WingDesign, flight: FlightCondition) -> dict[str, float]:
    """Compute the model feature dictionary for a design + flight condition."""
    design.validate()
    flight.validate()
    atm = isa_atmosphere(flight.altitude_m)
    geo = WingGeometry(design)
    props = get_properties(design.airfoil)
    v = float(flight.velocity_ms)
    reynolds = atm.density_kg_m3 * v * geo.mac / atm.dynamic_viscosity_pa_s
    mach = v / atm.speed_of_sound_ms
    feats = {
        "thickness_ratio": float(props.thickness_ratio),
        "camber_ratio": float(props.camber_ratio),
        "reynolds": float(reynolds),
        "mach": float(mach),
        "aoa_deg": float(flight.aoa_deg),
        "aspect_ratio": float(geo.aspect_ratio),
        "taper_ratio": float(geo.taper_ratio),
        "sweep_deg": float(design.sweep_deg),
        "twist_deg": float(design.twist_deg),
        "dihedral_deg": float(design.dihedral_deg),
    }
    return {k: feats[k] for k in AI_FEATURES}


def derive_targets(design: WingDesign, flight: FlightCondition) -> dict[str, float]:
    """Run the preliminary solver and return the three AI target values."""
    from aerodynamics.solver import analyze

    res = analyze(design, flight)
    return {"cl": float(res.cl), "cd": float(res.cd), "ld": float(res.cl_cd)}


def features_to_vector(features: dict[str, float], feature_names: list[str] | None = None) -> np.ndarray:
    names = feature_names or AI_FEATURES
    missing = [n for n in names if n not in features]
    if missing:
        raise FeatureError(f"Missing feature(s): {', '.join(missing)}")
    vec = np.array([float(features[n]) for n in names], dtype=float)
    if not np.all(np.isfinite(vec)):
        raise FeatureError("Feature vector contains NaN or infinite values.")
    return vec


def vector_to_features(vec: np.ndarray, names: list[str] | None = None) -> dict[str, float]:
    names = names or AI_FEATURES
    arr = np.asarray(vec, dtype=float).ravel()
    if len(arr) != len(names):
        raise FeatureError(f"Expected {len(names)} features, got {len(arr)}.")
    return {n: float(v) for n, v in zip(names, arr)}


def validate_feature_table(columns: list[str], targets: list[str] | None = None) -> list[str]:
    """Return a list of problems for an external CSV dataset (empty = OK)."""
    problems: list[str] = []
    cols = set(columns)
    lower_map = {c.lower(): c for c in columns}
    for f in AI_FEATURES:
        if f not in cols and f.lower() not in lower_map:
            problems.append(f"missing feature column '{f}'")
    for t in (targets or AI_TARGETS):
        if t not in cols and t.lower() not in lower_map:
            problems.append(f"missing target column '{t}'")
    return problems


def normalise_feature_row(row: dict[str, Any]) -> dict[str, float]:
    """Coerce a mapping to float features, raising FeatureError on bad data."""
    out: dict[str, float] = {}
    for name in AI_FEATURES:
        if name not in row:
            raise FeatureError(f"Missing feature '{name}'.")
        try:
            val = float(row[name])
        except (TypeError, ValueError) as exc:
            raise FeatureError(f"Feature '{name}' is not numeric: {row[name]!r}") from exc
        if not math.isfinite(val):
            raise FeatureError(f"Feature '{name}' is not finite.")
        out[name] = val
    return out
