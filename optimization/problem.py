"""Optimization problem definition: variables, constraints, objective.

A candidate is encoded as a vector ``u`` in the unit hypercube [0, 1]^d.
Continuous variables map linearly to [lower, upper]; categorical variables
(e.g. winglet type, airfoil) map to an index. This lets every optimiser work
on a uniform box while constraints are handled by an explicit, reported
penalty (feasible designs always outrank infeasible ones).

All evaluations call the preliminary aerodynamic solver; results are
PRELIMINARY ENGINEERING ESTIMATES, not validated CFD.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import math
from typing import Any

import numpy as np

from core.constants import G0, WINGLET_TYPES
from core.models import ValidationError, WingDesign, FlightCondition, AeroResult
from aerodynamics.solver import analyze


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------
OBJECTIVES = {
    "max_ld": ("Maximise cruise efficiency (L/D)", "L/D", True),
    "min_drag": ("Minimise total drag", "Drag [N]", True),
    "max_lift": ("Maximise generated lift", "Lift [N]", True),
    "min_area": ("Minimise wing reference area", "Area [m^2]", True),
}
# "better" direction: all stored as a value to MAXIMISE by the optimiser


@dataclass
class DesignVariable:
    name: str
    label: str = ""
    kind: str = "float"           # "float" or "choice"
    lower: float = 0.0
    upper: float = 1.0
    choices: tuple[str, ...] = ()
    unit: str = ""
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.name

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["choices"] = list(self.choices)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DesignVariable":
        d = dict(data)
        if "choices" in d:
            d["choices"] = tuple(d["choices"] or ())
        return cls(**d)

    def normalise(self, value: Any) -> float:
        """Encode a physical value into [0, 1]."""
        if self.kind == "choice":
            try:
                idx = list(self.choices).index(str(value))
            except ValueError:
                idx = 0
            return (idx + 0.5) / max(1, len(self.choices))
        lo, hi = float(self.lower), float(self.upper)
        if hi <= lo:
            return 0.5
        return float(np.clip((float(value) - lo) / (hi - lo), 0.0, 1.0))

    def decode(self, u: float) -> Any:
        u = float(np.clip(u, 0.0, 1.0))
        if self.kind == "choice":
            n = max(1, len(self.choices))
            idx = min(n - 1, int(u * n))
            return self.choices[idx]
        return float(self.lower) + u * (float(self.upper) - float(self.lower))

    def display(self, value: Any) -> str:
        if self.kind == "choice":
            return str(value)
        return f"{float(value):.4g}{(' ' + self.unit) if self.unit else ''}"


# Default continuous/categorical variables around a design.
def default_variables(design: WingDesign, include_winglet: bool = True) -> list[DesignVariable]:
    cr = float(design.root_chord_m)
    ct = float(max(design.tip_chord_m, 0.5 * cr * 0.5))
    # Keep the tip chord bound feasible even for very tapered base designs.
    ct_upper = max(1.6 * max(ct, 0.3 * cr), 0.6 * cr)
    variables = [
        DesignVariable("span_m", "Wingspan", "float", 0.6 * design.span_m, 1.5 * design.span_m, unit="m"),
        DesignVariable("root_chord_m", "Root chord", "float", max(0.3 * cr, 0.6 * cr), 1.5 * cr, unit="m"),
        DesignVariable("tip_chord_m", "Tip chord", "float", max(0.05 * cr, 0.5 * ct), ct_upper, unit="m"),
        DesignVariable("sweep_deg", "Quarter-chord sweep", "float",
                       max(-5.0, design.sweep_deg - 15.0), min(55.0, design.sweep_deg + 15.0), unit="deg"),
        DesignVariable("twist_deg", "Tip twist (negative = washout)", "float",
                       max(-6.0, design.twist_deg - 4.0), min(3.0, design.twist_deg + 4.0), unit="deg"),
        DesignVariable("aoa_deg", "Angle of attack", "float",
                       max(0.0, design_aoa_ref(design) - 4.0), min(12.0, design_aoa_ref(design) + 6.0), unit="deg"),
    ]
    if include_winglet:
        variables.append(DesignVariable("winglet_type", "Winglet configuration", "choice",
                                        choices=tuple(WINGLET_TYPES.keys())))
        variables.append(DesignVariable("winglet_height_m", "Winglet height", "float",
                                        0.0, max(0.6 * cr, 0.05), unit="m"))
    return variables


def design_aoa_ref(design: WingDesign) -> float:
    """A nominal trim AoA for a design (legacy UAV default 6 deg)."""
    return 5.0


@dataclass
class Constraints:
    max_span_m: float | None = None
    min_lift_n: float | None = None
    max_drag_n: float | None = None
    min_area_m2: float | None = None
    max_area_m2: float | None = None
    min_aspect_ratio: float | None = None
    max_aspect_ratio: float | None = None
    min_stall_margin_deg: float | None = None
    max_mach: float | None = 0.85

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Constraints":
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        clean = {k: (None if v is None else float(v)) for k, v in data.items() if k in allowed}
        return cls(**clean)

    @classmethod
    def default_for(cls, design: WingDesign, flight: FlightCondition) -> "Constraints":
        """Feasible-looking default constraints around the base design."""
        cr, ct = design.root_chord_m, design.tip_chord_m
        area = 0.5 * (cr + ct) * design.span_m
        ar = design.span_m ** 2 / area
        weight = design.mass_kg * G0
        return cls(
            max_span_m=round(1.5 * design.span_m, 3),
            min_lift_n=round(0.75 * weight, 2),
            max_drag_n=None,
            min_area_m2=round(0.5 * area, 4),
            max_area_m2=round(2.0 * area, 4),
            min_aspect_ratio=round(max(2.0, 0.6 * ar), 2),
            max_aspect_ratio=round(1.8 * ar, 2),
            min_stall_margin_deg=1.0,
            max_mach=0.85,
        )


@dataclass
class CandidateEvaluation:
    vector: np.ndarray
    design: WingDesign
    flight: FlightCondition
    result: AeroResult | None
    objective: float | None
    fitness: float
    feasible: bool
    violations: list[str]
    violation_norm: float
    penalty: float = 0.0

    def metrics_dict(self) -> dict[str, Any]:
        if self.result is None:
            return {}
        r = self.result
        return {
            "cl": r.cl, "cd": r.cd, "ld": r.cl_cd, "cd0": r.cd0, "cdi": r.cdi,
            "cd_wave": r.cd_wave, "lift_n": r.lift_n, "drag_n": r.drag_n,
            "area_m2": r.area_m2, "aspect_ratio": r.aspect_ratio,
            "stall_margin_deg": r.stall_margin_deg, "mach": r.mach,
            "reynolds": r.reynolds, "stalled": r.stalled, "oswald_e": r.oswald_e,
            "warnings": list(r.warning_list),
        }

    def to_summary(self, rank: int | None = None) -> dict[str, Any]:
        d = {
            "rank": rank,
            "fitness": float(self.fitness),
            "objective": float(self.objective) if self.objective is not None else None,
            "feasible": bool(self.feasible),
            "violations": list(self.violations),
            "design": self.design.to_dict(),
            "flight": self.flight.to_dict(),
            "metrics": self.metrics_dict(),
            "vector": [float(v) for v in self.vector],
        }
        return d


class OptimizationProblem:
    """Encapsulates variables, constraints, objective and evaluation."""

    def __init__(self, base_design: WingDesign, flight: FlightCondition,
                 variables: list[DesignVariable] | None = None,
                 constraints: Constraints | None = None,
                 objective: str = "max_ld",
                 name: str = "Wing optimization"):
        if objective not in OBJECTIVES:
            raise ValueError(f"Unknown objective '{objective}'. Choose from {sorted(OBJECTIVES)}.")
        self.base_design = base_design
        self.flight = flight
        self.variables = [v for v in (variables or default_variables(base_design)) if v.enabled]
        if not self.variables:
            raise ValueError("At least one enabled design variable is required.")
        seen = set()
        for v in self.variables:
            if v.name in seen:
                raise ValueError(f"Duplicate variable '{v.name}'.")
            seen.add(v.name)
            if v.kind == "choice":
                if not v.choices:
                    raise ValueError(f"Choice variable '{v.name}' has no options.")
            elif v.kind == "float":
                if not (math.isfinite(v.lower) and math.isfinite(v.upper)) or v.upper <= v.lower:
                    raise ValueError(f"Variable '{v.name}' needs finite bounds with upper > lower.")
            else:
                raise ValueError(f"Variable '{v.name}' has unknown kind '{v.kind}'.")
        self.constraints = constraints or Constraints.default_for(base_design, flight)
        self.objective = objective
        self.name = name
        self._cache: dict[bytes, CandidateEvaluation] = {}
        # Reference objective from the base design (unmodified). Placeholders are
        # set first because _evaluate_design normalises fitness against them.
        self.obj_ref = 0.0
        self.obj_scale = 1.0
        base_eval = self._evaluate_design(self.base_design, self.flight, self.base_vector())
        self.obj_ref = float(base_eval.objective) if base_eval.objective is not None else 0.0
        self.obj_scale = max(abs(self.obj_ref), 1e-9) if abs(self.obj_ref) > 1e-6 else 1.0

    # -------------------------------------------------------------- encoding
    @property
    def dimension(self) -> int:
        return len(self.variables)

    def base_vector(self) -> np.ndarray:
        u = np.empty(self.dimension)
        for i, v in enumerate(self.variables):
            val = getattr(self.base_design, v.name) if v.name != "aoa_deg" else self.flight.aoa_deg
            u[i] = v.normalise(val)
        return u

    def decode(self, u: np.ndarray) -> tuple[WingDesign, FlightCondition]:
        u = np.clip(np.asarray(u, dtype=float).ravel(), 0.0, 1.0)
        if len(u) != self.dimension:
            raise ValueError(f"Expected vector of length {self.dimension}, got {len(u)}.")
        design_changes: dict[str, Any] = {}
        flight_changes: dict[str, float] = {}
        for i, v in enumerate(self.variables):
            val = v.decode(float(u[i]))
            if v.name == "aoa_deg":
                flight_changes["aoa_deg"] = float(val)
            elif v.name == "winglet_height_m":
                design_changes[v.name] = float(val)
            else:
                design_changes[v.name] = val
        design = self.base_design.clone(**design_changes)
        flight = self.flight.clone(**flight_changes)
        # Coupled bounds / consistency corrections
        if "winglet_height_m" in design_changes:
            if design.winglet_type == "none":
                design.winglet_height_m = 0.0
            elif design.winglet_type == "fence":
                design.winglet_height_m = float(min(design.winglet_height_m, 0.15 * design.root_chord_m))
        elif design.winglet_type == "none":
            design.winglet_height_m = 0.0
        # Keep tip chord physically sensible relative to root chord
        if design.tip_chord_m > 2.5 * design.root_chord_m:
            design.tip_chord_m = 2.5 * design.root_chord_m
        return design, flight

    # ------------------------------------------------------------ evaluation
    def objective_value(self, res: AeroResult) -> float:
        if self.objective == "max_ld":
            return float(res.cl_cd)
        if self.objective == "min_drag":
            return float(-res.drag_n)
        if self.objective == "max_lift":
            return float(res.lift_n)
        if self.objective == "min_area":
            return float(-res.area_m2)
        raise ValueError(self.objective)

    @property
    def objective_label(self) -> str:
        return OBJECTIVES[self.objective][1]

    def constraint_report(self, design: WingDesign, flight: FlightCondition,
                          res: AeroResult | None, validation_errors: list[str] | None = None
                          ) -> tuple[bool, list[str], float]:
        """Return (feasible, violation messages, normalised violation total)."""
        c = self.constraints
        msgs: list[str] = []
        if validation_errors:
            msgs.extend(f"Invalid design: {e}" for e in validation_errors)
            return False, msgs, 5.0 + 0.1 * len(validation_errors)
        if res is None:
            return False, ["Aerodynamic analysis failed."], 10.0
        norm = 0.0

        def viol(amount: float, scale: float) -> float:
            return max(0.0, amount) / max(scale, 1e-9)

        if c.max_span_m is not None and design.span_m > c.max_span_m:
            n = viol(design.span_m - c.max_span_m, c.max_span_m)
            norm += n
            msgs.append(f"Wingspan {design.span_m:.3f} m exceeds {c.max_span_m:.3f} m")
        if c.min_lift_n is not None and res.lift_n < c.min_lift_n:
            n = viol(c.min_lift_n - res.lift_n, max(1.0, c.min_lift_n))
            norm += n
            msgs.append(f"Lift {res.lift_n:.1f} N below required {c.min_lift_n:.1f} N")
        if c.max_drag_n is not None and res.drag_n > c.max_drag_n:
            n = viol(res.drag_n - c.max_drag_n, max(1.0, c.max_drag_n))
            norm += n
            msgs.append(f"Drag {res.drag_n:.2f} N exceeds limit {c.max_drag_n:.2f} N")
        if c.min_area_m2 is not None and res.area_m2 < c.min_area_m2:
            n = viol(c.min_area_m2 - res.area_m2, c.min_area_m2)
            norm += n
            msgs.append(f"Area {res.area_m2:.3f} m2 below {c.min_area_m2:.3f} m2")
        if c.max_area_m2 is not None and res.area_m2 > c.max_area_m2:
            n = viol(res.area_m2 - c.max_area_m2, c.max_area_m2)
            norm += n
            msgs.append(f"Area {res.area_m2:.3f} m2 exceeds {c.max_area_m2:.3f} m2")
        if c.min_aspect_ratio is not None and res.aspect_ratio < c.min_aspect_ratio:
            n = viol(c.min_aspect_ratio - res.aspect_ratio, c.min_aspect_ratio)
            norm += n
            msgs.append(f"Aspect ratio {res.aspect_ratio:.2f} below {c.min_aspect_ratio:.2f}")
        if c.max_aspect_ratio is not None and res.aspect_ratio > c.max_aspect_ratio:
            n = viol(res.aspect_ratio - c.max_aspect_ratio, c.max_aspect_ratio)
            norm += n
            msgs.append(f"Aspect ratio {res.aspect_ratio:.2f} exceeds {c.max_aspect_ratio:.2f}")
        if c.min_stall_margin_deg is not None:
            deficit = c.min_stall_margin_deg - res.stall_margin_deg
            if res.stalled:
                deficit = max(deficit, c.min_stall_margin_deg + 1.0)
            if deficit > 0:
                n = viol(deficit, max(1.0, c.min_stall_margin_deg))
                norm += n
                msgs.append(
                    f"Stall margin {res.stall_margin_deg:.2f} deg below {c.min_stall_margin_deg:.2f} deg"
                    + (" (STALLED)" if res.stalled else "")
                )
        if c.max_mach is not None and res.mach > c.max_mach:
            n = viol(res.mach - c.max_mach, c.max_mach)
            norm += n
            msgs.append(f"Mach {res.mach:.3f} exceeds {c.max_mach:.3f}")
        return (len(msgs) == 0), msgs, float(norm)

    def _evaluate_design(self, design: WingDesign, flight: FlightCondition, vector: np.ndarray) -> CandidateEvaluation:
        errs = design.validation_errors()
        ferrs = flight.validation_errors()
        res: AeroResult | None = None
        obj: float | None = None
        if not errs and not ferrs:
            try:
                res = analyze(design, flight)
                obj = self.objective_value(res)
            except Exception as exc:  # noqa: BLE001 - report as infeasible, keep optimiser alive
                errs = [f"Analysis error: {exc}"]
                res = None
        feasible, violations, vnorm = self.constraint_report(design, flight, res, errs + ferrs)
        if feasible:
            fitness = (float(obj) - self.obj_ref) / self.obj_scale
            penalty = 0.0
        else:
            # Any infeasible candidate ranks below any feasible candidate.
            penalty = 20.0 + 20.0 * min(vnorm, 40.0)
            fitness = -penalty
        return CandidateEvaluation(
            vector=np.asarray(vector, dtype=float).copy(), design=design, flight=flight,
            result=res, objective=obj, fitness=float(fitness), feasible=feasible,
            violations=violations, violation_norm=float(vnorm), penalty=float(penalty),
        )

    def evaluate(self, u: np.ndarray) -> CandidateEvaluation:
        u = np.clip(np.asarray(u, dtype=float).ravel(), 0.0, 1.0)
        key = np.round(u, 10).tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        design, flight = self.decode(u)
        ev = self._evaluate_design(design, flight, u)
        if len(self._cache) > 20000:
            self._cache.clear()
        self._cache[key] = ev
        return ev

    @property
    def n_evaluations(self) -> int:
        return len(self._cache)

    # -------------------------------------------------------------- (de)ser
    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "objective": self.objective,
            "objective_label": self.objective_label,
            "base_design": self.base_design.to_dict(),
            "flight": self.flight.to_dict(),
            "variables": [v.to_dict() for v in self.variables],
            "constraints": self.constraints.to_dict(),
        }

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.describe(), fh, indent=2, default=float)

    @classmethod
    def from_describe(cls, data: dict[str, Any]) -> "OptimizationProblem":
        return cls(
            base_design=WingDesign.from_dict(data["base_design"]),
            flight=FlightCondition.from_dict(data["flight"]),
            variables=[DesignVariable.from_dict(v) for v in data["variables"]],
            constraints=Constraints.from_dict(data.get("constraints")),
            objective=data.get("objective", "max_ld"),
            name=data.get("name", "Wing optimization"),
        )


def jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars / dataclasses to JSON-friendly objects."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
