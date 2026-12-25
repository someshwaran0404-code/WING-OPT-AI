# WING-OPT AI — User Manual

## 1. Getting started

1. Launch the application: `python main.py` (see README for interpreter notes).
2. The **Dashboard** opens with the default UAV wing design and flight condition
   (20 m/s, 200 m altitude, 5° AoA; editable in `config/defaults.json`).
3. Create a project with **New project…** or work unsaved; **Save** writes the project
   (design, flight, analysis snapshot, AI model reference, optimisation result, CFD
   pointer, custom airfoils) into the SQLite database `data/wingopt.sqlite3`.
4. Navigate the seven workspaces from the left sidebar. Every page is scrollable so
   the layout stays usable on 1366×768 laptop screens.

## 2. Dashboard

- **Project card** — project name, description, Save / Open / Delete, recent project
  list. Saving captures the current state; opening restores the design, flight
  condition, AI model selection, optimisation result, CFD summary and (if the project
  was saved after an analysis) recomputes the preliminary aerodynamic bundle for the
  restored design and flight condition.
- **Study pipeline** — shows which outputs exist (aero, AI, optimisation, CFD, report)
  and their provenance.
- **Quick actions** — jump to Wing Design, Aerodynamic Analysis, AI, Optimisation, CFD
  or Report.

## 3. Wing Design

- **Presets**: UAV, Commercial, Military (loads class-typical planform, airfoil,
  mass, winglet configuration, flight condition).
- **Airfoil**: choose from the built-in database (NACA 0006–0018, 2412/2415, 4412/4415,
  23012/23015, 64-212, 64A-010) or **Import airfoil file** (Selig `.dat` or CSV with
  `x,y` columns). Custom airfoils are stored with the project and restored on open.
- **Planform**: span, root/tip chord, sweep, dihedral, twist, mass, mesh sections.
- **Winglet**: type (none/blended/canted/raked/fence), height, cant, toe, sweep, taper.
- **Appearance**: live 3D wing preview (built-in software renderer; PyVista optional).
- **Outputs**: export OBJ/STL of the mesh, optional STEP (CadQuery), export/import the
  design as JSON.
- Validation errors are shown inline and block invalid states from downstream tools.

## 4. Aerodynamic Analysis

Press **Run preliminary analysis** (typically well under 1 second). Tabs:

1. **Polar & drag** — CL–α and L/D–α curves, drag build-up (CD0, induced, wave).
2. **Velocity sweep** — L/D, drag and thrust-power proxy versus airspeed.
3. **Spanwise & winglets** — Schrenk spanwise lift loading and winglet comparison
   (blended, canted, raked, fence, none) with L/D change percentages. All winglet
   values are semi-empirical estimates, not CFD.
4. **Airfoil & inviscid panel** — airfoil shape, panel-method Cp distribution and
   inviscid lift slope diagnostics at the operating CL.
5. **All quantities** — full result table (flight, atmosphere, performance).

From here you can send the design to the Optimisation or CFD pages.

## 5. AI Prediction

1. **Dataset tab** — generate a synthetic dataset (`designs × conditions`, seed).
   Rows are tagged `SYNTHETIC_FROM_PRELIMINARY_SOLVER`. External CSVs can be imported
   if they contain the feature columns and CL/CD/L/D targets.
2. **Train tab** — choose a model family (Random Forest, Extra Trees, Gradient
   Boosting, HistGradientBoosting, XGBoost if installed, MLP), test size, CV folds.
   Training uses a **grouped split by design** and GroupKFold so rows from one design
   never leak between train and test. The report shows R², MAE and RMSE per target
   (CL, CD, L/D), per-fold CV metrics, warnings and provenance.
3. **Predict tab** — pick a saved model, predict for the current design/flight, and see
   the comparison against the preliminary solver (absolute and relative differences).
   Extrapolation outside the training feature range raises warnings.

The default model is loaded from `data/default_model.json` at startup.

## 6. Optimisation

- Choose objective: max L/D, min drag, max lift, min area.
- Algorithm: Genetic Algorithm (real-coded, elitist), Differential Evolution,
  Bayesian Optimisation (GP + Expected Improvement), NSGA-II-lite (multi-objective:
  max L/D and min area Pareto front).
- Variables: span, root chord, tip chord, sweep, twist, AoA, winglet type, winglet
  height; bounds are derived from the current design; constraints include span,
  lift, drag, area, aspect ratio, stall margin and Mach.
- Results tabs: Overview (best design vs baseline, violations), Convergence history,
  Pareto/front or table, Top candidates. The optimised design can be applied back to
  the workspace.

## 7. CFD

- Status banner shows OpenFOAM detection (path, version, missing commands).
- **Create case** writes a complete OpenFOAM case directory under `data/cfd/`
  (blockMesh + snappyHexMesh + simpleFoam, forceCoeffs function object).
- **Run** executes blockMesh → snappyHexMesh → checkMesh → simpleFoam with a runtime
  cap; logs update live; **Stop** terminates early.
- **Load results** summarizes an existing case directory: force coefficients,
  residuals, mesh quality, convergence assessment and limitations. Results from a
  real solver run are tagged `OPENFOAM_SOLVER_OUTPUT`; if convergence criteria were
  not met the assessment is `NOT_CONVERGED` and coefficients are flagged indicative.
- Field visualisation: import Cp/p fields from the case or from a CSV file.
- Without OpenFOAM installed, case generation and result review still work.

## 8. Engineering Report

Select which evidence to include (preliminary aero, winglets, AI model + prediction +
comparison, optimisation, CFD summary; optionally use the last saved outputs of each).
**Build report** writes `PDF`, `CSV` and `JSON` into the chosen folder. Reports carry
the project name, analyst, timestamp, input tables, provenance tags, evidence summary
and limitations. Double-click a file row to open it.

## 9. Keyboard/UI conventions

- Dark professional theme (`ui/theme.py`): navy/charcoal panels, cyan accents,
  high-contrast plots with light titles.
- Each page header displays a breadcrumb; long tables scroll horizontally within
  their own card, not the page.
- Status messages appear in the top bar; background jobs run in worker threads with
  progress or busy indicators and cancel buttons.

## 10. Troubleshooting

- **`ModuleNotFoundError`** — you are probably using a different Python than the one
  with dependencies installed. Use the explicit interpreter path from the README.
- **XGBoost row shows unavailable** — install `xgboost` or train a scikit-learn model
  in the AI tab.
- **CFD "OpenFOAM not found"** — install OpenFOAM or set its environment; case
  creation and review still work.
- **Black chart titles** — fixed: figures use a dark theme with explicit title colour.
- **Offscreen Qt shows boxes instead of text** — an offscreen-platform font issue on
  this machine; run with the normal platform.
