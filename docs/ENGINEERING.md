# Engineering Notes, Assumptions & Provenance

This document states exactly what the solvers do and do not represent. Nothing in
WING-OPT AI is a substitute for wind-tunnel testing, flight test, validated CFD, or
certification-grade structural analysis.

## 1. Preserved legacy behaviour

The original AI_UAV_Optimizer code used:

- ISA sea-level air density ρ = 1.225 kg/m³
- profile drag coefficient CD0 = 0.02
- Oswald efficiency e = 0.85
- lift slope in the legacy estimate CL = 0.11 × AoA(deg) (i.e. ≈ 6.3 per radian)

`aerodynamics/legacy.py::evaluate_design(span, chord, aoa_deg, velocity)` reproduces
that model exactly and is unit-tested against hand calculations.  The original
constants remain available in `core/constants.py` (`CD0_REF = 0.02`,
`OSWALD_E_REF = 0.85`, `CL_PER_DEG = 0.11`, `RHO_SL = 1.225`).  The legacy optimiser
is preserved in `optimization/legacy.py` (DEAP if installed, otherwise the built-in
random-search-compatible fallback) and the untouched originals in `legacy_migration/`.

## 2. Atmosphere (`core/atmosphere.py`)

ICAO standard atmosphere to 20 km (troposphere + lower stratosphere): T, p, ρ,
speed of sound, Sutherland dynamic viscosity, Mach and Reynolds number.  The user may
pick altitude and airspeed; the reported density is the ISA value at that altitude.
Real-day offsets are not modelled.

## 3. Preliminary reduced-order aerodynamic estimate (`aerodynamics/solver.py`)

**Geometry**
- Wing area S = b (c_root + c_tip) / 2, aspect ratio AR = b² / S
- Mean aerodynamic chord from the standard trapezoid formula; quarter-chord
  reference used for moment reference.
- Winglet span extension reduces induced drag via an effective aspect ratio and
  effective Oswald factor (see §5).

**Lift**
- 2D lift-curve slope from the airfoil database (default `cl_alpha ≈ 2π·0.9–1.0`
  per rad; reduced for thickness per Helmbold/Prandtl-Glauert-type factors).
- 3D finite-wing slope (Helmbold/Diederich form with sweep and Mach corrections).
- Effective angle of attack includes wing twist (linear washout) evaluated at the
  mean-twist span station.
- CL is capped at a wing CLmax derived from the airfoil CLmax with sweep, twist and
  Reynolds corrections; beyond the linear range an empirical stall roll-off is
  applied and stall margin reported.  The solver returns a defined CL/CD at any
  requested AoA, so off-design points are available for trends, but post-stall
  values are qualitative only.

**Drag**
- CD = CD0 + CDi + CDwave
- CD0: airfoil reference CD0 scaled with Reynolds number (turbulent vs laminar
  fraction blending), thickness/camber penalties, plus interference allowance.
- CDi = CL² / (π · AR_eff · e_eff) with Oswald e from aspect ratio and sweep.
- CDwave: empirical rise above drag-divergence Mach (sweep-aware).  Zero at the
  low-speed conditions typical of UAV work.
- Performance: L/D = CL/CD; lift = q·S·CL; drag = q·S·CD; q = ½ρV².

**Reported quantities** include CL, CD, CD0, CDi, CDwave, L/D, lift, drag, stall
margin, Mach, Reynolds number, dynamic pressure, wing loading and geometry metrics.
All values are tagged `PRELIMINARY_ENGINEERING_ESTIMATE` /
`PRELIMINARY_REDUCED_ORDER_ESTIMATE`.

**Spanwise loading**: Schrenk approximation (mean of elliptical and planform-shaped
distributions) normalised to the wing CL; gives root vs tip loading and load
distribution shape.

**Typical accuracy**: wing-level CL is reasonable in the linear range for attached
flow; CD is indicative (counts-level accuracy is not guaranteed); drag polars and
relative trends are the intended use.

## 4. Airfoils and panel method

- NACA 4-digit (thickness/camber analytic) and 5-digit (standard camber-line
  approximation) generators; UIUC 64-series coordinate files for "NACA 64-212" and
  "NACA 64A-010".
- Properties (alpha0, cl_alpha, cl_max, CD0 reference, laminar fraction) are
  engineering estimates compiled for the shape, not wind-tunnel-derived data.
- The panel method solves a source+vortex panel system for a given AoA and returns
  Cp(x/c), inviscid CL and moment.  It ignores viscosity and separation; used for
  visualisation and diagnostics only.  `solve_for_cl` iterates alpha for a target CL.

## 5. Winglets

Winglets (blended, canted, raked) are modelled with a semi-empirical estimate:
- effective span b_eff = b + 2·k(geometry)·h_winglet,
- effective aspect ratio and Oswald efficiency increments from cant, toe, sweep and
  height,
- small CD0 increment for wetted area.
Outputs: effective span/AR, Δe, ΔCD0, induced-drag reduction %, L/D ratio factor and
net L/D change %.  A `fence` comparison row is a small tip device proxy only.
Provenance: `SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD`.

## 6. AI surrogates

- **Data**: `generate_dataset` samples wing designs within class-typical ranges and
  flight conditions, evaluates them with the preliminary solver, and labels rows
  `SYNTHETIC_FROM_PRELIMINARY_SOLVER`.  No wind-tunnel, flight-test, or CFD data is
  bundled.
- **Features**: planform, airfoil properties, winglet parameters, mass, and flight
  condition (see `ai/features.py::AI_FEATURES`).
- **Targets**: CL, CD, L/D.
- **Evaluation**: grouped train/test split by design (`group_id`) and GroupKFold CV
  so conditions of the same design do not leak across splits.  Reported test metrics
  are R², MAE, RMSE per target plus per-fold CV metrics.
- **Bundled default model**: 260 designs × 8 conditions (2080 rows), seed 42; model
  selected by worst-target test R² among HistGradientBoosting, Random Forest, Extra
  Trees and XGBoost.  In the training run performed for this delivery, XGBoost was
  selected with test R² ≈ 0.96 (CL), 0.85 (CD), 0.73 (L/D).  These numbers mean the
  model reproduces the preliminary solver reasonably, **not** that it predicts real
  aerodynamics.
- **Prediction bands** are heuristic (label-based) and **extrapolation warnings** are
  emitted when inputs leave the training feature ranges.

## 7. Optimisation

- Design variables: span, root chord, tip chord, sweep, twist, AoA, winglet type
  (choice), winglet height.  Default bounds are class-aware around the current
  design; constraints: max span, minimum lift, max drag, area bounds, aspect-ratio
  bounds, minimum stall margin, max Mach.
- Fitness: objective value (max L/D, min drag, max lift, min area) minus penalty for
  constraint violation.  Feasibility is reported explicitly; the best feasible
  candidate is preferred over infeasible ones.
- GA: real-coded with tournament selection, blend crossover, Gaussian mutation,
  elitism.  DE: current-to-best/1/bin.  Bayesian: small Gaussian-process surrogate
  fitted to evaluations, Expected Improvement maximisation over a random candidate
  pool (CPU-heavy, ~2–4 min default).  NSGA-II-lite: DE variation with non-dominated
  ranking and crowding for the (max L/D, min area) front.
- Every evaluation calls the preliminary solver, so optimisation is only as good as
  §3; optimized designs must be re-analysed and validated.

## 8. CFD (OpenFOAM)

See `docs/CFD_GUIDE.md`.  In short: incompressible steady RANS k-ω SST with wall
functions, single-level snappyHexMesh, no prism layers.  Anything parsed from a real
solver run is tagged `OPENFOAM_SOLVER_OUTPUT`; convergence is assessed from residual
and force-coefficient stability and shown alongside the numbers.  A non-converged run
is flagged `NOT_CONVERGED` and must not be quoted as a converged CFD result.

## 9. Provenance and evidence table

| Output | Default provenance | Confidence |
|---|---|---|
| Atmosphere | ISA standard | High (standard model) |
| Preliminary aero | PRELIMINARY_ENGINEERING_ESTIMATE | Trend/estimate |
| Winglet effect | SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD | Comparative estimate |
| Synthetic dataset | SYNTHETIC_FROM_PRELIMINARY_SOLVER | Solver-generated labels |
| AI prediction | AI_SURROGATE_PREDICTION (+ model provenance) | Surrogate of solver |
| Optimisation | PRELIMINARY_SOLVER_IN_THE_LOOP | As good as solver |
| OpenFOAM results | OPENFOAM_SOLVER_OUTPUT + convergence assessment | Only if converged |
| Imported CSV field | IMPORTED_FIELD_CSV | Unverified user data |

## 10. Explicit non-goals / limitations

- No structural analysis, stress, buckling, aeroelasticity or flutter.
- No 6-DOF flight dynamics or control-surface design.
- No certification, airworthiness, or safety claim.
- No wind-tunnel correlation studies are included.
- Off-design/post-stall predictions are qualitative.
- CFD meshes are not mesh-independent.
