"""Engineering report builder and exporters for WING-OPT AI.

Builds a structured, source-tagged report dictionary from the outputs of the
other modules and renders it to:

* PDF (ReportLab, numbered sections, tables, embedded charts)
* CSV (key/value metrics table)
* JSON (full structured payload)

Every number in the report keeps its provenance label so preliminary
estimates, ML surrogate predictions and real CFD solver output are never
blended without attribution.
"""
from __future__ import annotations

from datetime import datetime, timezone
import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports" / "output"

REPORT_TITLE = "WING-OPT AI Engineering Report"
DISCLAIMER = (
    "This report contains preliminary engineering estimates produced by reduced-order analytical "
    "models, optional statistical surrogate (machine-learning) predictions, and - only when a real "
    "solver run is present - OpenFOAM RANS results. Preliminary estimates are not validated "
    "aerodynamic data. Structural strength, flutter/aeroelasticity, fatigue, manufacturing tolerances "
    "and certification aspects have NOT been analysed. Do not use this report as a substitute for "
    "wind-tunnel testing, validated CFD and approved structural analysis."
)

PROVENANCE_LABELS = {
    "PRELIMINARY_ENGINEERING_ESTIMATE": "Preliminary engineering estimate (reduced-order analytical model)",
    "SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD": "Semi-empirical preliminary estimate for winglet effect (NOT CFD)",
    "ML_SURROGATE_PREDICTION": "Statistical ML surrogate prediction (not physics simulation)",
    "OPENFOAM_SOLVER_OUTPUT": "Real OpenFOAM solver output (steady RANS; not mesh-independent unless verified)",
    "IMPORTED_EXTERNAL_OUTPUT": "Imported external data (unverified origin)",
    "IMPORTED_CSV": "Imported user CSV (unverified origin)",
    "INVISCID_PANEL_METHOD": "Inviscid 2-D vortex panel method (preliminary, no viscosity)",
}


def _safe(v: Any) -> Any:
    """Convert numpy / dataclass-ish values into JSON-safe primitives."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [_safe(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): _safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    if hasattr(v, "to_dict"):
        return _safe(v.to_dict())
    return str(v)


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "n/a"
    if f != 0 and (abs(f) >= 1e5 or abs(f) < 1e-3):
        return f"{f:.{digits}e}"
    return f"{f:.{digits}f}"


# ===========================================================================
# Report assembly
# ===========================================================================
def build_report(
    design: Any,
    flight: Any,
    aero: Any | None = None,
    *,
    alpha_results: Sequence[Any] | None = None,
    velocity_results: Sequence[tuple[float, Any]] | None = None,
    spanwise: dict[str, Any] | None = None,
    airfoil_shape: Any | None = None,
    panel: Any | None = None,
    winglet_rows: Sequence[dict[str, Any]] | None = None,
    ai_report: dict[str, Any] | None = None,
    ai_prediction: Any | None = None,
    ai_comparison: dict[str, Any] | None = None,
    optimization: dict[str, Any] | None = None,
    cfd_summary: dict[str, Any] | None = None,
    cfd_summary_model: dict[str, Any] | None = None,
    cfd_summary_cfd: dict[str, Any] | None = None,
    project_name: str = "Untitled project",
    title: str | None = None,
    analyst: str = "",
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble a source-tagged report dictionary.

    ``aero`` is the result of :func:`aerodynamics.solver.analyze` (optional but
    expected for the performance section).  Every optional input becomes a
    section only when supplied.
    """
    from geometry.wing import WingGeometry
    from core.atmosphere import isa_atmosphere

    now = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    geo = WingGeometry(design)
    atm = isa_atmosphere(float(flight.altitude_m))
    sections: list[dict[str, Any]] = []

    # ---- 1. Study overview ------------------------------------------------
    sections.append({
        "id": "overview",
        "number": 1,
        "title": "Study overview",
        "provenance": "MIXED",
        "paragraphs": [
            f"Project: {project_name}",
            f"Wing design: {design.name} (preset or custom configuration)",
            f"Flight condition: V = {_fmt(flight.velocity_ms, 2)} m/s, altitude = {_fmt(flight.altitude_m, 1)} m, "
            f"angle of attack = {_fmt(flight.aoa_deg, 2)} deg",
            f"Generated: {now}" + (f"   Analyst: {analyst}" if analyst else ""),
            "Scope: conceptual/preliminary wing sizing, aerodynamic performance estimation, surrogate-based "
            "prediction, optional design optimisation and optional OpenFOAM CFD case preparation. "
            "Structural design is outside the scope of this tool.",
        ],
        "metrics": [
            {"item": "Wing area", "value": _fmt(geo.area, 4), "unit": "m2", "source": "geometry"},
            {"item": "Wingspan", "value": _fmt(geo.span, 4), "unit": "m", "source": "geometry"},
            {"item": "Aspect ratio", "value": _fmt(geo.aspect_ratio, 3), "unit": "-", "source": "geometry"},
            {"item": "Mean aerodynamic chord", "value": _fmt(geo.mac, 4), "unit": "m", "source": "geometry"},
        ],
    })

    # ---- 2. Geometry --------------------------------------------------------
    sections.append({
        "id": "geometry",
        "number": 2,
        "title": "Wing geometry definition",
        "provenance": "GEOMETRY_DEFINITION",
        "paragraphs": [
            "Geometry is derived deterministically from the input parameters. Coordinate convention: "
            "x aft, y spanwise, z up; the wing is rotated nose-up by the angle of attack for CFD/Cp views."
        ],
        "metrics": [
            {"item": "Root chord", "value": _fmt(design.root_chord_m, 4), "unit": "m", "source": "input"},
            {"item": "Tip chord", "value": _fmt(design.tip_chord_m, 4), "unit": "m", "source": "input"},
            {"item": "Taper ratio", "value": _fmt(geo.taper_ratio, 4), "unit": "-", "source": "derived"},
            {"item": "Quarter-chord sweep", "value": _fmt(design.sweep_deg, 2), "unit": "deg", "source": "input"},
            {"item": "Twist (root vs tip)", "value": _fmt(design.twist_deg, 2), "unit": "deg", "source": "input"},
            {"item": "Dihedral", "value": _fmt(design.dihedral_deg, 2), "unit": "deg", "source": "input"},
            {"item": "Semi-span", "value": _fmt(geo.semi_span, 4), "unit": "m", "source": "derived"},
            {"item": "Airfoil", "value": str(getattr(design, "airfoil", "")), "unit": "-", "source": "input"},
            {"item": "Winglet type", "value": str(design.winglet_type), "unit": "-", "source": "input"},
            {"item": "Winglet height", "value": _fmt(design.winglet_height_m, 3), "unit": "m", "source": "input"},
            {"item": "Wetted/reference area", "value": _fmt(geo.area, 4), "unit": "m2", "source": "geometry"},
            {"item": "Mesh triangles (3D view)", "value": _fmt(getattr(geo, "mesh_triangles", None) if hasattr(geo, "mesh_triangles") else None), "unit": "-", "source": "geometry"},
        ],
    })

    # ---- 3. Flight condition & atmosphere -----------------------------------
    sections.append({
        "id": "atmosphere",
        "number": 3,
        "title": "Flight condition and standard atmosphere",
        "provenance": "ISA_1976_STANDARD_ATMOSPHERE",
        "paragraphs": [
            "Atmospheric properties use the International Standard Atmosphere (ISA) model at the specified "
            "altitude (troposphere 0-11 km and lower stratosphere 11-20 km implemented)."
        ],
        "metrics": [
            {"item": "Altitude", "value": _fmt(flight.altitude_m, 1), "unit": "m", "source": "input"},
            {"item": "True airspeed", "value": _fmt(flight.velocity_ms, 2), "unit": "m/s", "source": "input"},
            {"item": "Angle of attack", "value": _fmt(flight.aoa_deg, 2), "unit": "deg", "source": "input"},
            {"item": "Static temperature", "value": _fmt(atm.temperature_k, 2), "unit": "K", "source": "ISA"},
            {"item": "Static pressure", "value": _fmt(atm.pressure_pa, 1), "unit": "Pa", "source": "ISA"},
            {"item": "Density", "value": _fmt(atm.density_kg_m3, 5), "unit": "kg/m3", "source": "ISA"},
            {"item": "Dynamic viscosity", "value": _fmt(atm.dynamic_viscosity_pa_s, 4), "unit": "Pa.s", "source": "ISA (Sutherland)"},
            {"item": "Speed of sound", "value": _fmt(atm.speed_of_sound_ms, 2), "unit": "m/s", "source": "ISA"},
            {"item": "Mach number", "value": _fmt(float(flight.velocity_ms) / atm.speed_of_sound_ms, 4), "unit": "-", "source": "derived"},
        ],
    })

    # ---- 4. Preliminary aerodynamics ---------------------------------------
    if aero is not None:
        perf = [
            {"item": "Lift coefficient CL", "value": _fmt(aero.cl, 4), "unit": "-", "source": "preliminary model"},
            {"item": "Drag coefficient CD", "value": _fmt(aero.cd, 5), "unit": "-", "source": "preliminary model"},
            {"item": "Lift-to-drag ratio L/D", "value": _fmt(aero.cl_cd, 2), "unit": "-", "source": "preliminary model"},
            {"item": "Profile drag coefficient CD0", "value": _fmt(aero.cd0, 5), "unit": "-", "source": "preliminary model"},
            {"item": "Induced drag coefficient CDi", "value": _fmt(aero.cdi, 5), "unit": "-", "source": "preliminary model"},
            {"item": "Wave drag coefficient CDwave", "value": _fmt(aero.cd_wave, 5), "unit": "-", "source": "preliminary model"},
            {"item": "Oswald efficiency e", "value": _fmt(aero.oswald_e, 4), "unit": "-", "source": "preliminary model"},
            {"item": "Lift force", "value": _fmt(aero.lift_n, 2), "unit": "N", "source": "preliminary model"},
            {"item": "Drag force", "value": _fmt(aero.drag_n, 2), "unit": "N", "source": "preliminary model"},
            {"item": "Wing loading (L/A)", "value": _fmt(aero.wing_loading_n_m2 if hasattr(aero, "wing_loading_n_m2") else aero.lift_n / max(aero.area_m2, 1e-9), 2), "unit": "N/m2", "source": "derived"},
            {"item": "Lift-curve slope CL_alpha", "value": _fmt(aero.cl_alpha_per_rad, 4), "unit": "1/rad", "source": "preliminary model"},
            {"item": "Zero-lift angle alpha0", "value": _fmt(aero.alpha0_deg, 2), "unit": "deg", "source": "airfoil model"},
            {"item": "Stall angle (heuristic)", "value": _fmt(aero.alpha_stall_deg, 2), "unit": "deg", "source": "heuristic"},
            {"item": "Stall margin", "value": _fmt(aero.stall_margin_deg, 2), "unit": "deg", "source": "derived"},
            {"item": "Stalled flag (heuristic)", "value": _fmt(bool(aero.stalled)), "unit": "-", "source": "heuristic"},
            {"item": "Reynolds number (MAC)", "value": _fmt(aero.reynolds, 4), "unit": "-", "source": "derived"},
            {"item": "Mach number", "value": _fmt(aero.mach, 4), "unit": "-", "source": "derived"},
        ]
        notes = []
        if getattr(aero, "swept_correction", False):
            notes.append("Sweep correction applied to the lift-curve slope.")
        if getattr(aero, "compressibility_applied", False):
            notes.append("Prandtl-Glauert compressibility correction applied.")
        for w in list(getattr(aero, "warning_list", []) or []):
            notes.append(f"Model warning: {w}")
        if getattr(aero, "stalled", False):
            notes.append("Heuristic stall flag is active: post-stall estimates are not physically reliable.")
        notes.append(f"Provenance: {getattr(aero, 'provenance', 'PRELIMINARY_ENGINEERING_ESTIMATE')} - "
                     "these values are reduced-order estimates, not CFD or wind-tunnel data.")
        sections.append({
            "id": "performance",
            "number": 4,
            "title": "Preliminary aerodynamic performance (operating point)",
            "provenance": getattr(aero, "provenance", "PRELIMINARY_ENGINEERING_ESTIMATE"),
            "paragraphs": notes,
            "metrics": perf,
            "charts": ["alpha_sweep", "drag_breakdown", "spanwise"] if alpha_results else ["drag_breakdown", "spanwise"],
        })
        if getattr(aero, "winglet_estimate", None):
            we = aero.winglet_estimate
            sections.append({
                "id": "winglet_operating",
                "number": 4,
                "title": "Winglet effect at the operating point",
                "provenance": we.get("provenance", "SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD"),
                "paragraphs": [
                    "Winglet effects are semi-empirical preliminary estimates (induced-drag reduction plus "
                    "a profile-drag penalty for added wetted area). They are NOT CFD results.",
                ],
                "metrics": [
                    {"item": "Winglet configuration", "value": str(we.get("config", we.get("type", design.winglet_type))), "unit": "-", "source": "semi-empirical"},
                    {"item": "Effective aspect ratio", "value": _fmt(we.get("ar_eff", we.get("effective_aspect_ratio")), 3), "unit": "-", "source": "semi-empirical"},
                    {"item": "CDi reduction", "value": _fmt(we.get("cdi_reduction_pct"), 2), "unit": "%", "source": "semi-empirical"},
                    {"item": "Net L/D change", "value": _fmt(we.get("net_ld_change_pct"), 2), "unit": "%", "source": "semi-empirical"},
                ],
            })

    # ---- 5. Alpha / velocity sweep -----------------------------------------
    if alpha_results:
        rows = []
        for r in alpha_results:
            rows.append({
                "alpha_deg": round(float(r.aoa_deg), 3), "cl": round(float(r.cl), 5),
                "cd": round(float(r.cd), 6), "ld": round(float(r.cl_cd), 3),
                "cd0": round(float(r.cd0), 6), "cdi": round(float(r.cdi), 6),
                "cd_wave": round(float(r.cd_wave), 6), "stalled": bool(r.stalled),
                "provenance": r.provenance,
            })
        best = max(alpha_results, key=lambda r: r.cl_cd if not r.stalled else -1e9)
        sections.append({
            "id": "alpha_sweep",
            "number": 5,
            "title": "Angle-of-attack sweep (preliminary)",
            "provenance": "PRELIMINARY_ENGINEERING_ESTIMATE",
            "paragraphs": [
                f"Sweep from {_fmt(alpha_results[0].aoa_deg, 1)} to {_fmt(alpha_results[-1].aoa_deg, 1)} deg. "
                f"Best non-stalled L/D in the sweep is {_fmt(best.cl_cd, 2)} at alpha = {_fmt(best.aoa_deg, 2)} deg.",
            ],
            "table": {"columns": ["Alpha [deg]", "CL", "CD", "L/D", "CD0", "CDi", "CDwave", "Stalled"],
                      "rows": [[_fmt(x["alpha_deg"], 2), _fmt(x["cl"], 4), _fmt(x["cd"], 5), _fmt(x["ld"], 2),
                                _fmt(x["cd0"], 5), _fmt(x["cdi"], 5), _fmt(x["cd_wave"], 5), _fmt(x["stalled"])]
                               for x in rows[:: max(1, len(rows) // 17)]],
                      "raw": rows},
            "charts": ["alpha_sweep"],
        })
    if velocity_results:
        vs = []
        for v, r in velocity_results:
            vs.append({"velocity_ms": round(float(v), 3), "ld": round(float(r.cl_cd), 3),
                       "cl": round(float(r.cl), 5), "cd": round(float(r.cd), 6),
                       "drag_n": round(float(r.drag_n), 3), "mach": round(float(r.mach), 4),
                       "stalled": bool(r.stalled), "provenance": r.provenance})
        sections.append({
            "id": "velocity_sweep",
            "number": 5,
            "title": "Velocity sweep (constant angle of attack, preliminary)",
            "provenance": "PRELIMINARY_ENGINEERING_ESTIMATE",
            "paragraphs": [
                "Sweep at the fixed trim/operating angle of attack; CL and induced drag change with Reynolds "
                "number and Mach. Wave drag appears when the Korn/Lock critical Mach criterion is exceeded."
            ],
            "table": {"columns": ["V [m/s]", "Mach", "CL", "CD", "L/D", "Drag [N]"],
                      "rows": [[_fmt(x["velocity_ms"], 1), _fmt(x["mach"], 3), _fmt(x["cl"], 4), _fmt(x["cd"], 5),
                                _fmt(x["ld"], 2), _fmt(x["drag_n"], 2)]
                               for x in vs[:: max(1, len(vs) // 15)]],
                      "raw": vs},
            "charts": ["velocity_sweep"],
        })

    if winglet_rows:
        sections.append({
            "id": "winglet_comparison",
            "number": 6,
            "title": "Winglet / tip-device trade study (semi-empirical, NOT CFD)",
            "provenance": "SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD",
            "paragraphs": [
                "Compares clean wing, blended, canted, raked winglet and fence configurations at the same "
                "flight condition using a semi-empirical induced-drag reduction model with wetted-area penalty."
            ],
            "table": {"columns": ["Configuration", "L/D", "Net L/D change [%]", "CDi reduction [%]"],
                      "rows": [[str(x.get("label", "")), _fmt(x.get("ld"), 2), _fmt(x.get("net_ld_change_pct"), 2),
                                _fmt(x.get("cdi_reduction_pct"), 2)] for x in winglet_rows],
                      "raw": winglet_rows},
            "charts": ["winglet_comparison"],
        })

    # ---- Airfoil / panel -----------------------------------------------------
    if airfoil_shape is not None or panel is not None:
        items: list[dict[str, Any]] = []
        if airfoil_shape is not None:
            items += [
                {"item": "Airfoil name", "value": str(getattr(airfoil_shape, "name", "")), "unit": "-", "source": "airfoil database"},
                {"item": "Max thickness ratio", "value": _fmt(getattr(airfoil_shape, "thickness_ratio", None), 4), "unit": "-", "source": "geometry"},
                {"item": "Max camber", "value": _fmt(getattr(airfoil_shape, "max_camber", None), 4), "unit": "-", "source": "geometry"},
                {"item": "Camber location", "value": _fmt(getattr(airfoil_shape, "camber_location", None), 3), "unit": "x/c", "source": "geometry"},
                {"item": "Source", "value": str(getattr(airfoil_shape, "source", "n/a")), "unit": "-", "source": "airfoil database"},
            ]
        if panel is not None:
            items += [
                {"item": "Panel-method CL (alpha, inviscid)", "value": _fmt(getattr(panel, "cl", None), 4), "unit": "-", "source": "inviscid panel method"},
                {"item": "Panel-method CD (inviscid/finite thickness)", "value": _fmt(getattr(panel, "cd_inviscid", None), 5), "unit": "-", "source": "inviscid panel method"},
                {"item": "Panel-method Cm (quarter chord)", "value": _fmt(getattr(panel, "cm_quarter", None), 4), "unit": "-", "source": "inviscid panel method"},
                {"item": "Panel angle of attack", "value": _fmt(getattr(panel, "alpha_deg", None), 3), "unit": "deg", "source": "inviscid panel method"},
            ]
        sections.append({
            "id": "airfoil",
            "number": 6,
            "title": "Airfoil section data and inviscid panel solution",
            "provenance": "INVISCID_PANEL_METHOD" if panel is not None else "AIRFOIL_GEOMETRY",
            "paragraphs": [
                "The Hess-Smith vortex-panel solution is inviscid and incompressible. It estimates pressure "
                "distribution and lift slope only; it does not predict viscous drag or stall."
            ],
            "metrics": items,
            "charts": ["airfoil"] if airfoil_shape is not None else [],
        })

    # ---- AI ------------------------------------------------------------------
    if ai_report is not None or ai_prediction is not None:
        items = []
        paras = []
        if ai_report is not None:
            ds = ai_report.get("dataset", {}) or {}
            sp = ai_report.get("split", {}) or {}
            paras.append(
                f"Model: {ai_report.get('model_label', ai_report.get('algorithm', 'n/a'))} "
                f"(ID {ai_report.get('model_id', 'n/a')}); task: {ai_report.get('task', 'n/a')}; "
                f"trained {ai_report.get('trained_at', 'n/a')}."
            )
            paras.append(
                f"Dataset provenance: {ds.get('provenance', 'n/a')} - {ds.get('provenance_note', '')} "
                f"({_fmt(ds.get('n_samples'), 0)} rows, {_fmt(ds.get('n_designs'), 0)} designs)."
            )
            if sp:
                paras.append(
                    f"Split: {sp.get('method', 'grouped')} held-out {_fmt(sp.get('n_test'), 0)} rows / "
                    f"{_fmt(sp.get('n_groups_test'), 0)} design groups; training {_fmt(sp.get('n_train'), 0)} rows. "
                    "Groups (design families) never span train and test."
                )
            for t, m in (ai_report.get("metrics", {}) or {}).items():
                items += [
                    {"item": f"{t.upper()} held-out R2", "value": _fmt(m.get("r2"), 4), "unit": "-", "source": "AI test metrics"},
                    {"item": f"{t.upper()} held-out MAE", "value": _fmt(m.get("mae"), 5), "unit": "-", "source": "AI test metrics"},
                    {"item": f"{t.upper()} held-out RMSE", "value": _fmt(m.get("rmse"), 5), "unit": "-", "source": "AI test metrics"},
                ]
            for w in ai_report.get("warnings", []) or []:
                paras.append(f"Warning: {w}")
        if ai_prediction is not None:
            p = ai_prediction
            items += [
                {"item": "Surrogate CL", "value": _fmt(getattr(p, "cl", None), 4), "unit": "-", "source": "ML surrogate"},
                {"item": "Surrogate CD", "value": _fmt(getattr(p, "cd", None), 5), "unit": "-", "source": "ML surrogate"},
                {"item": "Surrogate L/D", "value": _fmt(getattr(p, "ld", None), 2), "unit": "-", "source": "ML surrogate"},
            ]
            band = getattr(p, "band", {}) or {}
            for t, b in band.items():
                items.append({"item": f"{t.upper()} 95% band", "value": f"{_fmt(b.get('lower'), 4)} to {_fmt(b.get('upper'), 4)}",
                              "unit": "-", "source": "AI RMSE-based band"})
            for w in getattr(p, "extrapolation_warnings", []) or []:
                paras.append(f"Extrapolation warning: {w}")
        if ai_comparison is not None:
            cmp_d = ai_comparison.get("comparison", ai_comparison) if isinstance(ai_comparison, dict) else {}
            for key, lab, digits in (("cl", "CL", 4), ("cd", "CD", 5), ("ld", "L/D", 2)):
                block = cmp_d.get(key) if isinstance(cmp_d.get(key), dict) else {}
                abs_d = cmp_d.get(f"{key}_diff", block.get("abs_diff"))
                rel_d = cmp_d.get(f"{key}_diff_pct", block.get("rel_diff_pct"))
                items.append({"item": f"Surrogate minus preliminary solver: d{lab}", "value": _fmt(abs_d, digits),
                              "unit": "-", "source": "comparison"})
                items.append({"item": f"Relative difference: {lab}", "value": _fmt(rel_d, 2), "unit": "%", "source": "comparison"})
        paras.append("ML predictions are statistical interpolations of the data they were trained on. They are "
                     "shown for comparison and exploration, not as validated physics. Bands are +/-1.96*test RMSE under "
                     "a normal-error assumption.")
        sections.append({
            "id": "ai",
            "number": 7,
            "title": "AI surrogate model: provenance, accuracy and prediction",
            "provenance": "ML_SURROGATE_PREDICTION",
            "paragraphs": paras,
            "metrics": items,
            "charts": ["ai_metrics", "ai_parity", "ai_importance"] if ai_report is not None else [],
        })

    # ---- Optimisation ---------------------------------------------------------
    if optimization is not None:
        h = optimization.get("history", []) or []
        items = [
            {"item": "Algorithm", "value": str(optimization.get("algorithm", "n/a")), "unit": "-", "source": "optimisation"},
            {"item": "Objective", "value": str(optimization.get("objective_label") or optimization.get("objective", "n/a")), "unit": "-", "source": "optimisation"},
            {"item": "Best objective", "value": _fmt(optimization.get("best_objective"), 3), "unit": "-", "source": "optimisation"},
            {"item": "Feasible", "value": _fmt(optimization.get("feasible")), "unit": "-", "source": "constraints"},
            {"item": "Evaluations", "value": _fmt(optimization.get("n_evaluations"), 0), "unit": "-", "source": "optimisation"},
            {"item": "Runtime", "value": _fmt(optimization.get("runtime_s"), 2), "unit": "s", "source": "optimisation"},
        ]
        if optimization.get("base_metrics"):
            bm = optimization["base_metrics"]
            items += [
                {"item": "Base design L/D (preliminary)", "value": _fmt(bm.get("ld"), 2), "unit": "-", "source": "preliminary model"},
                {"item": "Base design CL", "value": _fmt(bm.get("cl"), 4), "unit": "-", "source": "preliminary model"},
                {"item": "Base design CD", "value": _fmt(bm.get("cd"), 5), "unit": "-", "source": "preliminary model"},
                {"item": "Base design lift", "value": _fmt(bm.get("lift_n"), 2), "unit": "N", "source": "preliminary model"},
                {"item": "Base design area", "value": _fmt(bm.get("area_m2"), 4), "unit": "m2", "source": "geometry"},
            ]
        if optimization.get("best_metrics"):
            bm = optimization["best_metrics"]
            items += [
                {"item": "Optimised L/D (preliminary)", "value": _fmt(bm.get("ld"), 2), "unit": "-", "source": "preliminary model"},
                {"item": "Optimised CL", "value": _fmt(bm.get("cl"), 4), "unit": "-", "source": "preliminary model"},
                {"item": "Optimised CD", "value": _fmt(bm.get("cd"), 5), "unit": "-", "source": "preliminary model"},
                {"item": "Optimised lift", "value": _fmt(bm.get("lift_n"), 2), "unit": "N", "source": "preliminary model"},
                {"item": "Optimised area", "value": _fmt(bm.get("area_m2"), 4), "unit": "m2", "source": "geometry"},
            ]
        if optimization.get("best_design"):
            bd = optimization["best_design"]
            for k, lab in (("span_m", "span [m]"), ("root_chord_m", "root chord [m]"), ("tip_chord_m", "tip chord [m]"),
                           ("sweep_deg", "sweep [deg]"), ("twist_deg", "twist [deg]"), ("aoa_deg", "AoA [deg]"),
                           ("winglet_type", "winglet type"), ("winglet_height_m", "winglet height [m]")):
                if k in bd:
                    items.append({"item": f"Optimised {lab}", "value": _fmt(bd[k], 4) if not isinstance(bd[k], str) else bd[k],
                                  "unit": "-", "source": "optimisation"})
        paras = [
            "The optimiser calls the reduced-order preliminary solver directly as its evaluation function. "
            "Improvements are therefore measured within the model's own assumptions and do not guarantee "
            "real-world performance; selected designs should be re-analysed (CFD/wind tunnel).",
        ]
        if h:
            paras.append(f"Convergence history: {len(h)} records.")
        sections.append({
            "id": "optimization",
            "number": 8,
            "title": "Design optimisation",
            "provenance": "OPTIMIZATION_ON_PRELIMINARY_MODEL",
            "paragraphs": paras,
            "metrics": items,
            "charts": ["optimization_history"] + (["pareto"] if optimization.get("front") else []),
        })

    # ---- CFD -------------------------------------------------------------------
    cfd_any = cfd_summary or cfd_summary_model or cfd_summary_cfd
    if cfd_any is not None:
        cs = cfd_summary or cfd_summary_model or cfd_summary_cfd or {}
        prov = str(cs.get("provenance") or cfd_summary_model and cfd_summary_model.get("provenance") or "UNKNOWN")
        conv = cs.get("convergence") or {}
        coef = cs.get("coefficients")
        dim = cs.get("dimensional")
        mesh = cs.get("mesh") or {}
        run = cs.get("run") or {}
        items = [
            {"item": "Case name", "value": str(cs.get("name", "n/a")), "unit": "-", "source": "CFD record"},
            {"item": "Provenance", "value": prov, "unit": "-", "source": "CFD record"},
            {"item": "Solver", "value": "OpenFOAM simpleFoam, kOmegaSST, steady incompressible RANS", "unit": "-", "source": "case setup"},
            {"item": "Last run status", "value": _fmt(bool(run.get("ok"))) if run else "not run", "unit": "-", "source": "solver log"},
            {"item": "Solver iterations recorded", "value": _fmt(cs.get("iterations"), 0), "unit": "-", "source": "residuals"},
            {"item": "Mesh OK (checkMesh)", "value": _fmt(mesh.get("mesh_ok")) if mesh else "n/a", "unit": "-", "source": "checkMesh log"},
            {"item": "Mesh cells", "value": _fmt(mesh.get("cells"), 0) if mesh else "n/a", "unit": "-", "source": "checkMesh log"},
            {"item": "Convergence assessment", "value": str(conv.get("assessment", "n/a")), "unit": "-", "source": "post-processing"},
        ]
        if coef:
            items += [
                {"item": "CFD CL (final sample)", "value": _fmt(coef.get("cl"), 4), "unit": "-", "source": "OpenFOAM forceCoeffs"},
                {"item": "CFD CD (final sample)", "value": _fmt(coef.get("cd"), 5), "unit": "-", "source": "OpenFOAM forceCoeffs"},
                {"item": "CFD Cm pitch", "value": _fmt(coef.get("cm_pitch"), 4), "unit": "-", "source": "OpenFOAM forceCoeffs"},
            ]
        if dim:
            items += [
                {"item": "CFD lift", "value": _fmt(dim.get("lift_n"), 2), "unit": "N", "source": "OpenFOAM forceCoeffs"},
                {"item": "CFD drag", "value": _fmt(dim.get("drag_n"), 2), "unit": "N", "source": "OpenFOAM forceCoeffs"},
                {"item": "CFD L/D", "value": _fmt(dim.get("ld"), 2), "unit": "-", "source": "OpenFOAM forceCoeffs"},
            ]
        paras = [str(conv.get("text", ""))] if conv.get("text") else []
        paras += [f"Limitation: {x}" for x in (cs.get("limitations") or [])]
        paras += [f"Note: {x}" for x in (cs.get("notes") or [])]
        sections.append({
            "id": "cfd",
            "number": 9,
            "title": "CFD verification status",
            "provenance": prov,
            "paragraphs": paras,
            "metrics": items,
            "charts": ["cfd_residuals", "cfd_forces"] if coef else [],
            "cfd": cs,
        })

    # ---- Provenance summary ----------------------------------------------------
    used = []
    for s in sections:
        p = s.get("provenance", "")
        if p and p not in used and p != "MIXED":
            used.append(p)
    prov_rows = [[p, PROVENANCE_LABELS.get(p, p)] for p in used]
    sections.append({
        "id": "provenance",
        "number": 10,
        "title": "Evidence provenance summary",
        "provenance": "REPORT_METADATA",
        "paragraphs": [
            "Each evidence class used in this report is listed below. Preliminary estimates, ML surrogate "
            "prediction and CFD solver output are kept separate throughout the report and must not be "
            "interpreted as interchangeable."
        ],
        "table": {"columns": ["Provenance tag", "Meaning"], "rows": prov_rows, "raw": None},
    })
    sections.append({
        "id": "limitations",
        "number": 11,
        "title": "Limitations and disclaimer",
        "provenance": "REPORT_METADATA",
        "paragraphs": [DISCLAIMER] + [
            "Preliminary aerodynamics: Helmbold/DATCOM finite-wing lift slope with sweep and Prandtl-Glauert "
            "corrections, Raymer Oswald efficiency, airfoil polar drag with laminar bucket, Korn critical Mach and "
            "Lock wave drag, heuristic stall, Schrenk spanwise loading.",
            "Winglet effects are semi-empirical estimates calibrated for preliminary trade studies only.",
            "AI models are trained on synthetic data generated by the preliminary solver unless explicitly labelled "
            "USER_PROVIDED_CSV; grouped train/test separation prevents design-family leakage but the model can only "
            "be as good as its labels.",
            "OpenFOAM cases use automatic single-level snappyHexMesh refinement without prism boundary layers; results "
            "require mesh-independence, residual and force convergence verification before engineering use.",
            "No structural, aeroelastic, flutter, fatigue or manufacturing analysis is performed.",
        ],
    })

    # Sequential section numbering regardless of which optional sections exist.
    for idx, sec in enumerate(sections, start=1):
        sec["number"] = idx

    report: dict[str, Any] = {
        "title": title or REPORT_TITLE,
        "project_name": project_name,
        "analyst": analyst,
        "generated_at": now,
        "generator": "WING-OPT AI",
        "disclaimer": DISCLAIMER,
        "inputs": {"design": design.to_dict(), "flight": flight.to_dict()},
        "sections": sections,
        "provenance_tags": used,
        "meta": {
            "n_sections": len(sections),
            "has_preliminary_aero": aero is not None,
            "has_ai": ai_report is not None or ai_prediction is not None,
            "has_optimization": optimization is not None,
            "has_cfd": cfd_any is not None,
        },
    }
    return report


# ===========================================================================
# Chart helpers
# ===========================================================================
def _fig_to_png_bytes(fig: Any, dpi: int = 110) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.read()


def _build_charts(report: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, bytes]:
    """Render charts for the report from available inputs."""
    from visualization import plots as P

    ex = extra or {}
    charts: dict[str, bytes] = {}
    wanted = set()
    for s in report.get("sections", []):
        wanted.update(s.get("charts", []) or [])
    try:
        if "alpha_sweep" in wanted and ex.get("alpha_results"):
            charts["alpha_sweep"] = _fig_to_png_bytes(P.plot_alpha_sweep(ex["alpha_results"]))
        if "drag_breakdown" in wanted and ex.get("aero") is not None:
            charts["drag_breakdown"] = _fig_to_png_bytes(P.plot_drag_breakdown(ex["aero"]))
        if "velocity_sweep" in wanted and ex.get("velocity_results"):
            charts["velocity_sweep"] = _fig_to_png_bytes(P.plot_velocity_sweep(ex["velocity_results"]))
        if "spanwise" in wanted and ex.get("spanwise"):
            charts["spanwise"] = _fig_to_png_bytes(P.plot_spanwise_loading(ex["spanwise"]))
        if "winglet_comparison" in wanted and ex.get("winglet_rows"):
            charts["winglet_comparison"] = _fig_to_png_bytes(P.plot_winglet_comparison(ex["winglet_rows"]))
        if "airfoil" in wanted and ex.get("airfoil_shape") is not None:
            charts["airfoil"] = _fig_to_png_bytes(P.plot_airfoil(ex["airfoil_shape"], ex.get("panel")))
        if "ai_metrics" in wanted and ex.get("ai_report") is not None:
            charts["ai_metrics"] = _fig_to_png_bytes(P.plot_ai_metrics(ex["ai_report"]))
            for t in ("cl", "cd", "ld"):
                charts[f"ai_importance_{t}"] = _fig_to_png_bytes(P.plot_ai_importance(ex["ai_report"], t))
        if "optimization_history" in wanted and ex.get("optimization") is not None:
            charts["optimization_history"] = _fig_to_png_bytes(P.plot_optimization_history(ex["optimization"]))
            if ex["optimization"].get("front"):
                charts["pareto"] = _fig_to_png_bytes(P.plot_multiobjective(ex["optimization"]))
        if ex.get("cfd_summary"):
            res = (ex["cfd_summary"].get("residuals") or {})
            if res.get("iterations") and res.get("data"):
                charts["cfd_residuals"] = _fig_to_png_bytes(P.plot_cfd_residuals(res["iterations"], res["data"]))
            fh = ex["cfd_summary"].get("force_history")
            if fh and fh.get("time"):
                charts["cfd_forces"] = _fig_to_png_bytes(_plot_force_history(fh))
        if ex.get("cfd_field") is not None:
            charts["cfd_field"] = _fig_to_png_bytes(P.plot_cfd_field(ex["cfd_field"]))
    except Exception as exc:  # noqa: BLE001 - a chart failure must not kill the report
        charts.setdefault("_error", str(exc).encode("utf-8", errors="replace"))
    return charts


def _plot_force_history(fh: dict[str, Any]) -> Any:
    from visualization.plots import new_figure, _display_axes, C_CYAN, C_AMBER, MUTED
    fig, axes = new_figure((7.6, 3.2), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    t = np.asarray(fh.get("time", []), dtype=float)
    ax1.plot(t, np.asarray(fh.get("cl", []), dtype=float), color=C_CYAN, lw=1.8)
    ax1.set_title("Force history: CL")
    ax1.set_xlabel("Iteration / time")
    ax1.set_ylabel("CL")
    ax2.plot(t, np.asarray(fh.get("cd", []), dtype=float), color=C_AMBER, lw=1.8)
    ax2.set_title("Force history: CD")
    ax2.set_xlabel("Iteration / time")
    ax2.set_ylabel("CD")
    for a in (ax1, ax2):
        a.tick_params(colors=MUTED)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.20, wspace=0.30)
    return fig


# ===========================================================================
# PDF rendering
# ===========================================================================
def render_pdf(report: dict[str, Any], path: str | Path, chart_data: dict[str, bytes] | None = None,
               extra: dict[str, Any] | None = None) -> Path:
    """Render the report dictionary to a PDF using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    if extra is not None and chart_data is None:
        chart_data = _build_charts(report, extra)
    chart_data = chart_data or {}
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    NAVY = colors.HexColor("#12233f")
    ACCENT = colors.HexColor("#0e6ba8")
    LIGHT = colors.HexColor("#eef3f8")
    GREY = colors.HexColor("#5a6572")
    WARN = colors.HexColor("#fbe9d0")

    ss = getSampleStyleSheet()
    st_title = ParagraphStyle("wt", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22, leading=27,
                              textColor=NAVY, alignment=0, spaceAfter=4)
    st_sub = ParagraphStyle("ws", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=14,
                            textColor=GREY, spaceAfter=2)
    st_h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=17,
                           textColor=NAVY, spaceBefore=10, spaceAfter=5)
    st_h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=14,
                           textColor=ACCENT, spaceBefore=6, spaceAfter=2)
    st_body = ParagraphStyle("bd", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.4,
                             textColor=colors.HexColor("#1b2533"), spaceAfter=3)
    st_small = ParagraphStyle("sm", parent=st_body, fontSize=8.2, leading=10.8, textColor=GREY)
    st_cell = ParagraphStyle("ce", parent=st_body, fontSize=8.0, leading=10.2, spaceAfter=0)
    st_cellh = ParagraphStyle("ch", parent=st_cell, fontName="Helvetica-Bold", textColor=colors.white)
    st_warn = ParagraphStyle("wn", parent=st_body, fontSize=8.8, leading=11.8, textColor=colors.HexColor("#6b3f00"))
    st_code = ParagraphStyle("cd", parent=st_body, fontName="Courier", fontSize=7.6, leading=9.6)

    def esc(s: Any) -> str:
        t = str(s)
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def make_table(columns: Sequence[str], rows: Sequence[Sequence[Any]], widths: Sequence[float] | None = None,
                   header_bg: Any = NAVY) -> Table:
        data = [[Paragraph(esc(c), st_cellh) for c in columns]]
        for r in rows:
            data.append([Paragraph(esc(c), st_cell) for c in r])
        n = len(columns)
        if widths is None:
            widths = [1.0 / n] * n
        avail = A4[0] - 34 * mm
        colw = [avail * w for w in widths]
        t = Table(data, colWidths=colw, repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b9c4d0")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]
        for i in range(1, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
        t.setStyle(TableStyle(style))
        return t

    def metric_table(metrics: Sequence[dict[str, Any]]) -> Table:
        rows = [[esc(m.get("item", "")), esc(m.get("value", "")), esc(m.get("unit", "")), esc(m.get("source", ""))]
                for m in metrics]
        return make_table(["Quantity", "Value", "Unit", "Source / provenance class"], rows,
                          widths=[0.42, 0.20, 0.13, 0.25])

    def add_chart(story: list, key: str, caption: str, max_w_mm: float = 172.0) -> None:
        data = chart_data.get(key)
        if not data:
            return
        try:
            img = ImageReader(io.BytesIO(data))
            iw, ih = img.getSize()
            w = max_w_mm * mm
            h = w * ih / max(iw, 1)
            max_h = 105 * mm
            if h > max_h:
                h = max_h
                w = h * iw / max(ih, 1)
            story.append(Spacer(1, 3 * mm))
            story.append(KeepTogether([Image(io.BytesIO(data), width=w, height=h),
                                       Paragraph(esc(caption), st_small)]))
            story.append(Spacer(1, 2 * mm))
        except Exception:  # noqa: BLE001
            pass

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title=report.get("title", REPORT_TITLE),
                            author="WING-OPT AI", subject="Preliminary wing design engineering report")

    def on_page(canv: Any, d: Any) -> None:
        canv.saveState()
        canv.setStrokeColor(colors.HexColor("#c3ccd7"))
        canv.setLineWidth(0.5)
        canv.line(17 * mm, A4[1] - 13 * mm, A4[0] - 17 * mm, A4[1] - 13 * mm)
        canv.setFont("Helvetica", 7.5)
        canv.setFillColor(GREY)
        canv.drawString(17 * mm, A4[1] - 11.5 * mm, "WING-OPT AI - Engineering Report (preliminary estimates; see limitations)")
        canv.drawRightString(A4[0] - 17 * mm, A4[1] - 11.5 * mm, str(report.get("project_name", ""))[:60])
        canv.line(17 * mm, 13 * mm, A4[0] - 17 * mm, 13 * mm)
        canv.drawString(17 * mm, 9.5 * mm, "Generated " + str(report.get("generated_at", ""))[:19].replace("T", " ") + " UTC")
        canv.drawRightString(A4[0] - 17 * mm, 9.5 * mm, f"Page {d.page}")
        canv.restoreState()

    story: list[Any] = []
    # Cover
    story.append(Paragraph(esc(report.get("title", REPORT_TITLE)), st_title))
    story.append(Paragraph(esc(report.get("project_name", "")), st_sub))
    story.append(Spacer(1, 4 * mm))
    inputs = report.get("inputs", {})
    des = inputs.get("design", {})
    fl = inputs.get("flight", {})
    cover_rows = [
        ["Wing design", str(des.get("name", "n/a"))],
        ["Airfoil", str(des.get("airfoil", "n/a"))],
        ["Wingspan / root / tip chord", f"{_fmt(des.get('span_m'), 3)} m / {_fmt(des.get('root_chord_m'), 3)} m / {_fmt(des.get('tip_chord_m'), 3)} m"],
        ["Sweep / twist / dihedral", f"{_fmt(des.get('sweep_deg'), 2)} deg / {_fmt(des.get('twist_deg'), 2)} deg / {_fmt(des.get('dihedral_deg'), 2)} deg"],
        ["Winglet", f"{des.get('winglet_type', 'none')}, height {_fmt(des.get('winglet_height_m'), 3)} m"],
        ["Flight condition", f"V = {_fmt(fl.get('velocity_ms'), 2)} m/s, h = {_fmt(fl.get('altitude_m'), 1)} m, AoA = {_fmt(fl.get('aoa_deg'), 2)} deg"],
        ["Analyst", str(report.get("analyst") or "-")],
        ["Generated (UTC)", str(report.get("generated_at", ""))],
    ]
    story.append(make_table(["Item", "Value"], cover_rows, widths=[0.32, 0.68]))
    story.append(Spacer(1, 3 * mm))
    disc_tbl = Table([[Paragraph("<b>Disclaimer.</b> " + esc(report.get("disclaimer", DISCLAIMER)), st_warn)]],
                     colWidths=[A4[0] - 34 * mm])
    disc_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), WARN),
                                  ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9a55b")),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                                  ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(disc_tbl)
    story.append(Spacer(1, 3 * mm))
    toc_rows = [[str(s.get("number", "")), str(s.get("title", "")), str(s.get("provenance", ""))]
                for s in report.get("sections", [])]
    story.append(Paragraph("Contents", st_h2))
    story.append(make_table(["#", "Section", "Primary provenance"], toc_rows, widths=[0.06, 0.56, 0.38]))

    chart_captions = {
        "alpha_sweep": "Figure: CL, L/D, drag build-up and drag share versus angle of attack (preliminary model).",
        "drag_breakdown": "Figure: drag force components at the operating point (preliminary model).",
        "velocity_sweep": "Figure: L/D, drag force and Mach number versus airspeed at fixed angle of attack (preliminary model).",
        "spanwise": "Figure: chord and Schrenk-approximated section CL distribution along the semi-span.",
        "winglet_comparison": "Figure: tip-device comparison - net L/D change and induced drag reduction (semi-empirical).",
        "airfoil": "Figure: airfoil contour and inviscid panel-method pressure coefficient distribution.",
        "ai_metrics": "Figure: held-out test and grouped-CV R2 per target, with held-out parity for all targets.",
        "ai_importance_cl": "Figure: permutation feature importance for CL.",
        "ai_importance_cd": "Figure: permutation feature importance for CD.",
        "ai_importance_ld": "Figure: permutation feature importance for L/D.",
        "optimization_history": "Figure: optimiser convergence and objective history.",
        "pareto": "Figure: Pareto front (L/D versus wing area) and front convergence.",
        "cfd_residuals": "Figure: initial residuals per SIMPLE iteration parsed from the OpenFOAM solver log.",
        "cfd_forces": "Figure: force coefficient history from the OpenFOAM forceCoeffs function object.",
        "cfd_field": "Figure: imported OpenFOAM cell field (x-z projection).",
    }

    for si, sec in enumerate(report.get("sections", [])):
        story.append(PageBreak() if si > 0 else Spacer(1, 5 * mm))
        story.append(Paragraph(f"{sec.get('number', si + 1)}. {esc(sec.get('title', ''))}", st_h1))
        ptxt = PROVENANCE_LABELS.get(sec.get("provenance", ""), sec.get("provenance", ""))
        story.append(Paragraph(f"<b>Provenance:</b> {esc(sec.get('provenance', ''))} - {esc(ptxt)}", st_small))
        story.append(Spacer(1, 2 * mm))
        for p in sec.get("paragraphs", []) or []:
            if p:
                story.append(Paragraph(esc(p), st_body))
        if sec.get("metrics"):
            story.append(Spacer(1, 2 * mm))
            story.append(metric_table(sec["metrics"]))
        if sec.get("table"):
            tb = sec["table"]
            story.append(Spacer(1, 3 * mm))
            if tb.get("columns"):
                story.append(make_table(tb["columns"], tb["rows"]))
        for key in sec.get("charts", []) or []:
            if key == "ai_metrics":
                add_chart(story, "ai_metrics", chart_captions["ai_metrics"])
                for t in ("cl", "cd", "ld"):
                    add_chart(story, f"ai_importance_{t}", chart_captions[f"ai_importance_{t}"], max_w_mm=165)
            else:
                add_chart(story, key, chart_captions.get(key, key))
        # Section-specific extras
        if sec.get("id") == "cfd" and chart_data.get("cfd_field"):
            add_chart(story, "cfd_field", chart_captions["cfd_field"])
        if sec.get("id") == "limits" or sec.get("id") == "limitations":
            pass
    # Appendix: equations / model summary
    story.append(PageBreak())
    story.append(Paragraph("Appendix A. Preliminary model relations", st_h1))
    eq_lines = [
        "L = 0.5 * rho * V^2 * S * CL ;   D = 0.5 * rho * V^2 * S * CD ;   L/D = CL / CD",
        "CL(alpha) = CL_alpha_wing * (alpha - alpha0)   with alpha0 from cambered thin-airfoil / airfoil fit",
        "Helmbold lift slope: CL_alpha = 2*pi*AR / (2 + sqrt(AR^2*(1 + tan^2(sweep_c/2)/beta^2) + 4))",
        "Prandtl-Glauert factor beta for subsonic Mcrit > M > 0 (no supersonic model)",
        "CD = CD0(Re, CL) + CDi + CDwave ;   CDi = CL^2 / (pi * AR * e) ;   e = Raymer Oswald factor",
        "CDwave = 20 * (M - Mcrit)^4   for M > Mcrit (Lock's fourth-power rule, preliminary)",
        "Mcrit from Korn relation using airfoil design CL and sweep",
        "ISA: T = 288.15 - 0.0065*h (troposphere); p = p0*(T/T0)^(g/(R*L)); rho = p/(R*T)",
        "Sutherland: mu = mu0 * (T/T0)^1.5 * (T0 + S)/(T + S)",
        "AI metrics: R2 = 1 - SSres/SStot ;  MAE = mean|y - yhat| ;  RMSE = sqrt(mean((y - yhat)^2))",
        "Prediction band: yhat +/- 1.96 * RMSE_test (normal-error assumption; statistical only)",
        "Schrenk: CL_section(y) = 0.5*(CL_elliptic(y) + CL_planform(y))",
    ]
    for line in eq_lines:
        story.append(Paragraph(esc(line), st_code))
        story.append(Spacer(1, 1.2 * mm))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "ReportLab-generated document. Charts are rendered from the same data stored in this report; "
        "chart rendering errors never prevent report generation.", st_small))

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return out_path


# ===========================================================================
# Exporters
# ===========================================================================
def export_csv(report: dict[str, Any], path: str | Path) -> Path:
    """Write all metrics tables to a flat CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["Section", "Item", "Value", "Unit", "Source / provenance"])
        for sec in report.get("sections", []):
            for m in sec.get("metrics", []) or []:
                w.writerow([f"{sec.get('number', '')}. {sec.get('title', '')}", m.get("item", ""),
                            m.get("value", ""), m.get("unit", ""), m.get("source", "")])
    return out


def export_json(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def export_report_bundle(report: dict[str, Any], output_dir: str | Path, stem: str | None = None,
                         chart_data: dict[str, bytes] | None = None,
                         extra: dict[str, Any] | None = None) -> dict[str, str]:
    """Write PDF + CSV + JSON into ``output_dir`` and return their paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = stem or "wingopt_report"
    pdf = render_pdf(report, out / f"{name}.pdf", chart_data=chart_data, extra=extra)
    csv_p = export_csv(report, out / f"{name}.csv")
    js = export_json(report, out / f"{name}.json")
    return {"pdf": str(pdf), "csv": str(csv_p), "json": str(js)}


def render_report_with_artifacts(report: dict[str, Any], output_dir: str | Path,
                                 stem: str, extra: dict[str, Any] | None = None) -> dict[str, str]:
    """Convenience: build charts from ``extra`` then export the bundle."""
    charts = _build_charts(report, extra or {})
    return export_report_bundle(report, output_dir, stem=stem, chart_data=charts)
