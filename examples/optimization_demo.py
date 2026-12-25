"""Example: quick constrained GA wing optimisation (max L/D).

Run from the project root:
    python examples/optimization_demo.py

Uses a deliberately small budget (12 individuals x 5 generations) so it finishes in a
few seconds on a laptop CPU.  The fitness is evaluated with the preliminary
reduced-order solver only.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from aerodynamics.solver import analyze  # noqa: E402
from core.models import FlightCondition, WingDesign  # noqa: E402
from optimization.algorithms import run_ga  # noqa: E402
from optimization.problem import OptimizationProblem, Constraints  # noqa: E402


def main() -> int:
    design = WingDesign.preset("UAV")
    flight = FlightCondition(20.0, 200.0, 5.0)
    baseline = analyze(design, flight)

    problem = OptimizationProblem(design, flight, constraints=Constraints.default_for(design, flight), objective="max_ld")
    t0 = time.time()
    out = run_ga(problem, population_size=12, generations=5, seed=42)
    print(f"Baseline: L/D = {baseline.cl_cd:.2f}, area = {baseline.area_m2:.3f} m²")
    best_ld = out.best_metrics.get("ld", out.best_metrics.get("cl_cd", 0.0))
    print(f"GA best : L/D = {best_ld:.2f}, feasible = {out.feasible}, "
          f"evaluations = {out.n_evaluations}, runtime = {time.time() - t0:.1f} s")
    bd = out.best_design if isinstance(out.best_design, dict) else out.best_design.to_dict()
    print(f"Best design: {bd.get('name', 'optimised wing')}")
    print(f"  span {bd['span_m']:.3f} m, root {bd['root_chord_m']:.3f} m, "
          f"tip {bd['tip_chord_m']:.3f} m, winglet {bd['winglet_type']}")
    if out.violations:
        print("  constraint violations:", out.violations)
    print("Note: preliminary solver estimate only - re-analyse and validate the candidate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
