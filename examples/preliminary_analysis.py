"""Example: preliminary aerodynamic study for the sample UAV wing.

Run from the project root:
    python examples/preliminary_analysis.py

Produces console output only (all numbers are preliminary reduced-order estimates,
not CFD, and are tagged as such).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from aerodynamics.solver import analyze, alpha_sweep, schrenk_spanwise_loading, velocity_sweep  # noqa: E402
from core.models import FlightCondition, WingDesign  # noqa: E402

EXAMPLES = ROOT / "examples"


def main() -> int:
    design = WingDesign.from_dict(json.loads((EXAMPLES / "sample_uav_design.json").read_text(encoding="utf-8")))
    flight = FlightCondition(velocity_ms=20.0, altitude_m=200.0, aoa_deg=5.0)

    result = analyze(design, flight)
    print(f"Design: {design.name}  airfoil {design.airfoil}  span {design.span_m:.2f} m")
    print(f"Flight: {flight.velocity_ms:.1f} m/s at {flight.altitude_m:.0f} m, AoA {flight.aoa_deg:.1f} deg")
    print(f"  CL = {result.cl:.3f}   CD = {result.cd:.4f}   L/D = {result.cl_cd:.2f}")
    print(f"  lift = {result.lift_n:.1f} N   drag = {result.drag_n:.2f} N")
    print(f"  provenance: {getattr(result, 'provenance', 'PRELIMINARY_ENGINEERING_ESTIMATE')}")

    sweep = alpha_sweep(design, flight, n=21)
    cl_max_row = max(sweep, key=lambda r: r.cl)
    print(f"  max CL in sweep: {cl_max_row.cl:.3f} at AoA {cl_max_row.aoa_deg:.1f} deg")

    vs = velocity_sweep(design, flight, n=11)
    ld_best = max(vs, key=lambda p: p[1].cl_cd)
    print(f"  best L/D in velocity sweep: {ld_best[1].cl_cd:.2f} at {ld_best[0]:.1f} m/s")

    loading = schrenk_spanwise_loading(design, result.cl, n=21)
    print(f"  spanwise loading stations: {len(loading.get('y_m', []))} (root-to-tip)")

    print("Winglet comparison (semi-empirical estimates, NOT CFD):")
    base_ld = result.cl_cd
    for wtype, height in (("none", 0.0), ("blended", 0.12), ("canted", 0.12), ("raked", 0.12), ("fence", 0.05)):
        d = design.clone(winglet_type=wtype, winglet_height_m=height)
        r = analyze(d, flight)
        change = (r.cl_cd / base_ld - 1.0) * 100.0
        print(f"  {wtype:8s} height={height:.2f} m -> L/D {r.cl_cd:6.2f} ({change:+.1f}% vs configured winglet baseline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
