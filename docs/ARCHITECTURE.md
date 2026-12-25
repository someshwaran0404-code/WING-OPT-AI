# Architecture

## Layering

```
main.py
  └─ ui/                 PySide6 presentation layer
       ├─ theme.py       QSS + palette (dark aerospace theme)
       ├─ state.py       AppState (QObject): current project, design, flight, outputs
       ├─ widgets/       common.py (Card, MetricTile, PlotPanel, Worker, LogView, banners,
       │                 Interactive3DView software mesh renderer)
       ├─ pages/         BasePage + 7 workspaces
       └─ main_window.py Sidebar, top bar, menus, toolbar, status bar, page switching
  └─ core/               constants, ISA atmosphere, units, dataclasses, config loader
  └─ aerodynamics/       solver.py, winglets.py, legacy.py
  └─ airfoils/           naca.py (4/5-digit generators), database.py, panel.py (inviscid panel)
  └─ geometry/           wing.py (sections), mesh3d.py (TriMesh, OBJ/STL/STEP, PyVista)
  └─ ai/                 features.py, dataset.py, models.py, predict.py, registry.py
  └─ optimization/       problem.py, algorithms.py (GA/DE/Bayesian), multiobjective.py, legacy.py
  └─ cfd/                openfoam.py (detect/generate/run/parse/field)
  └─ visualization/      plots.py (Matplotlib builders), pyvista_view.py (optional)
  └─ reports/            generator.py (report dict + PDF/CSV/JSON)
  └─ database/           db.py (SQLite ProjectStore)
```

Dependencies point downward only: UI → domain packages → core/database.  No domain
module imports PySide6.

## Data flow

1. `AppState` owns `design: WingDesign`, `flight: FlightCondition` and outputs
   (`aero: AeroBundle`, `ai_report`, `ai_prediction`, `optimization`, `cfd_summary`,
   `cfd_field`, `last_report`, `last_report_files`).
2. Pages connect to `AppState` signals (`design_changed`, `aero_changed`,
   `ai_changed`, `optimization_changed`, `cfd_changed`, `report_changed`,
   `project_changed`) and re-render tables/plots.
3. Long-running work (AI dataset generation/training, optimisation, CFD generation/run,
   report rendering) runs in `Worker(QThread)` with progress callbacks, keeping the GUI
   responsive. `AppState.compute_aero` is fast enough (< 1–2 s) to run on the GUI thread.
4. Project persistence: `ProjectStore` (SQLite, `data/wingopt.sqlite3`) stores projects
   with a JSON `data` blob (design, flight, results snapshot, AI model id/report,
   optimisation, CFD pointer/summary, custom airfoil payload). Opening a project
   restores custom airfoils first, then design/flight, then recomputes the preliminary
   aero bundle when a saved result exists. Typed child tables also exist for designs,
   optimisations, AI models, CFD runs and reports.

## Key domain models (`core/models.py`)

- `WingDesign`: name, aircraft_class, airfoil, span/root/tip chord, sweep, dihedral,
  twist, winglet (type, height, cant, toe, sweep, taper), mass, n_sections. Methods:
  `preset`, `clone`, `to_dict`, `from_dict`, `validate`, `validation_errors`.
- `FlightCondition`: velocity_ms, altitude_m, aoa_deg (+ validation).
- `AeroResult`: full performance record with atmosphere state, CL, CD0, CDi, CDwave,
  CL·CD, geometry metrics; `to_dict()`.

## Airfoils

- Generators produce NACA 4-digit and 5-digit shapes analytically (cosine spacing).
- UIUC coordinate files (`naca6412.dat`, `naca64a010.dat`) are parsed as "NACA 64-212"
  and "NACA 64A-010".
- Each airfoil has an `AirfoilProperties` record (thickness, camber, alpha0, cl_alpha,
  cl_max, CD0 reference & Reynolds scaling, laminar fraction, source, description).
- Custom airfoils registered at runtime are cached and can be exported/imported as a
  JSON payload stored in projects.
- `panel.solve_panel` is a classic vortex-panel method for inviscid Cp/CL diagnostics;
  `solve_for_cl` iterates angle of attack to a target lift coefficient.

## AI pipeline (`ai/`)

- `features.derive_features(design, flight)` flattens design + flight into a
  fixed-order numeric feature vector; `derive_targets` produces CL, CD, L/D.
- `dataset.generate_dataset(...)` evaluates random designs across flight conditions
  with the preliminary solver, recording `group_id` (one per design), feature columns,
  targets, validity flag, and metadata (`source_type`, seed, counts, solver version).
- `models.train_model(dataset, TrainConfig)`:
  - drops invalid rows when `filter_valid`,
  - splits **by group** (`GroupShuffleSplit`) into train/test,
  - runs group-aware CV (`GroupKFold`) per target,
  - fits one estimator per target,
  - computes test R²/MAE/RMSE,
  - builds permutation feature importances,
  - persists bundle + report to `data/models/` via `registry`,
  - writes provenance/warnings into the report.
- `predict.PredictionEngine` loads a saved bundle, predicts CL/CD/L/D with heuristic
  prediction bands and range-based extrapolation warnings.
  `compare_with_solver` contrasts AI prediction with the preliminary solver.
- `registry` manages `data/models/<id>.joblib` + `<id>.json`, listing, deletion and
  `latest_model_id()`.

## Optimisation (`optimization/`)

- `OptimizationProblem` wraps design, flight, `Constraints` and variable definitions
  (float and choice kinds), maps a bounded vector `[0,1]^n` (or native units) to a
  candidate design, evaluates it with the preliminary solver, computes objective
  fitness (max L/D, min drag, max lift, min area) with constraint penalties.
- `run_ga`, `run_de`, `run_bayesian` (Gaussian-process surrogate + Expected
  Improvement over a random candidate pool) return `OptimizationOutput` with history,
  top candidates, best design/flight/metrics and runtime.
- `run_nsga2` (multi-objective DE-based NSGA-II-lite) returns `MultiObjectiveOutput`
  with a non-dominated front (L/D vs area), history and provenance.
- `optimization/legacy.py` preserves the original DEAP-based GA (`run_ga`), usable
  without touching the GUI.

## CFD (`cfd/openfoam.py`)

- `detect_openfoam()` looks for known install locations/environment, checks required
  executables and builds the environment call prefix.
- `generate_case()` writes `0/`, `constant/`, `system/`, STL geometry, `cfd_case.json`.
- `run_case()` executes steps in order with log capture, runtime cap and stop event.
- `parse_force_coeffs`, `parse_residuals`, `parse_mesh_info`, `summarize_case` turn
  logs/coefficient files into structured summaries with convergence assessment,
  limitations and provenance.
- `import_openfoam_field` / `import_field_csv` load field samples for visualisation.

## Reports (`reports/generator.py`)

`build_report(...)` composes an ordered report dictionary (inputs, sections, tables,
provenance tags, disclaimers). `render_report_with_artifacts` renders a Matplotlib
chart pack if requested, renders the PDF with ReportLab (Platypus, pagination,
tables), and writes CSV and JSON siblings.

## Testing

`tests/` contains unit/integration tests per package plus an offscreen UI smoke test
(`QT_QPA_PLATFORM=offscreen`). All tests are runnable with `python -m pytest tests -q`.
