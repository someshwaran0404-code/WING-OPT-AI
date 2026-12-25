# WING-OPT AI

**Project overview site (screenshots, features, quick start):** https://someshwaran0404-code.github.io/WING-OPT-AI/

Professional aerospace desktop application for **wing design, preliminary aerodynamic
analysis, AI surrogate prediction, constrained optimisation, optional OpenFOAM CFD,
3D visualisation and engineering reports**. Built with Python 3.11+, PySide6 (Qt 6) and
scientific Python in an ANSYS Workbench / Siemens NX / CATIA-inspired dark workspace.

> **Engineering honesty:** every result is tagged with its provenance. Preliminary
> solver numbers are reduced-order engineering estimates, winglet numbers are
> semi-empirical estimates, AI predictions are trained on **synthetic labels from the
> preliminary solver** (not wind-tunnel or flight data), and CFD numbers are only
> labelled "validated" style evidence when OpenFOAM actually ran on the case. The
> application performs **no structural sizing** and makes no airworthiness claims.

---

## 1. Feature overview

| Workspace | What it does |
|---|---|
| **Dashboard** | Project creation/opening/saving (SQLite), recent projects, workspace overview, provenance reminders |
| **Wing Design** | 3 aircraft presets (UAV, Commercial, Military), 13 airfoils (NACA 4/5-digit generators + UIUC 64-series files), custom CSV/Selig `.dat` airfoil import, planform and winglet parameters, airfoil preview, 3D wing view (interactive software renderer + optional PyVista), OBJ/STL export, optional STEP via CadQuery, project save/load, JSON import/export |
| **Aerodynamic Analysis** | Preliminary reduced-order solver: CL/CD/L/D, lift/drag, drag breakdown, alpha sweep, velocity sweep, spanwise loading (Schrenk), winglet trade study (none/blended/canted/raked/fence), airfoil panel solver preview, launch to optimization/CFD |
| **AI Prediction** | Generate grouped synthetic datasets, import external CSV, train 6 model families (Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost if installed, MLP), report R²/MAE/RMSE, model registry, feature importance, prediction bands, comparison with the preliminary solver, extrapolation warnings |
| **Optimization** | Constrained wing optimisation (8 variables: span, root/tip chord, sweep, twist, AoA, winglet type, winglet height) with GA, Differential Evolution, Bayesian Optimisation (GP+EI) and NSGA-II-lite multi-objective (max L/D, min area) |
| **CFD** | OpenFOAM detection, case generation (snappyHexMesh + simpleFoam), run/stop with logs, force coefficient & residual parsing, colour-field import, honest convergence assessment; works without OpenFOAM for case generation and reviewing existing results |
| **Engineering Report** | Assembles design, atmosphere, aero, winglets, AI evidence, optimisation, CFD summaries and charts into PDF + CSV + JSON with provenance tags and limitations |

Extras: preserved legacy modules (`legacy_migration/`, `aerodynamics/legacy.py`,
`optimization/legacy.py`), configuration file, example scripts, CLI `--self-check`,
documentation in `docs/`.

---

## 2. Project location and structure

```
C:\Users\acer\WING-OPT-AI
├── main.py                       # application entry point (--self-check, --version, --project)
├── requirements.txt              # required dependencies
├── requirements-optional.txt     # deap, pyvista, pytest
├── config/defaults.json          # editable defaults (flight, AI, optimisation, CFD, storage)
├── core/                         # constants, atmosphere (ISA), units, dataclasses, config loader
├── aerodynamics/                 # preliminary solver, winglet estimates, legacy evaluate_design
├── airfoils/                     # NACA 4/5-digit generators, airfoil database, panel solver
├── geometry/                     # wing planform sections, 3D triangulated mesh, OBJ/STL/STEP export
├── ai/                           # synthetic dataset builder, features, training, registry, prediction
├── optimization/                 # constrained problem, GA / DE / Bayesian, NSGA-II-lite, legacy GA
├── cfd/                          # OpenFOAM detection, case generation, run, parsing, field import
├── visualization/                # Matplotlib figure builders (dark theme) + optional PyVista view
├── database/                     # SQLite project store (projects, designs, runs, reports)
├── reports/                      # report builder + PDF/CSV/JSON exporters
├── ui/                           # PySide6 theme, shared state, widgets, 7 workspace pages
├── scripts/train_default_model.py# builds synthetic dataset + bundled default surrogate
├── data/                         # SQLite DB, synthetic datasets, trained models, CFD cases
├── outputs/reports/              # default report output directory
├── docs/                         # USER_MANUAL, ARCHITECTURE, ENGINEERING, CFD_GUIDE
├── examples/                     # small runnable examples and sample design JSON
├── tests/                        # pytest suite
└── legacy_migration/             # untouched reference copies of the original optimizer code
```

The original project at `C:\Users\acer\OneDrive\Desktop\AI_UAV_Optimizer` was **not
modified**. Legacy behaviour is preserved through `aerodynamics/legacy.py`
(`evaluate_design`) and `optimization/legacy.py` (`run_ga`).

---

## 3. Installation

Python **3.11** is the verified interpreter (3.10–3.12 expected to work).

```powershell
cd C:\Users\acer\WING-OPT-AI
# use the interpreter where the dependencies are installed, e.g. Python 3.11:
C:\Users\acer\AppData\Local\Programs\Python\Python311\python.exe -m pip install -r requirements.txt
# optional extras (legacy DEAP GA, PyVista 3D fallback, pytest):
C:\Users\acer\AppData\Local\Programs\Python\Python311\python.exe -m pip install -r requirements-optional.txt
```

If a different Python is first on `PATH`, either invoke the interpreter explicitly as
above or create a virtual environment:

```powershell
C:\Users\acer\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No compilers, GPU, or OpenFOAM are required for the core application. OpenFOAM
(v2606 or another recent ESI/OpenFOAM.com Windows build) is auto-detected when
present at `C:\Users\acer\OpenFOAM\v2606` (or via environment variables).

---

## 4. Launch

```powershell
cd C:\Users\acer\WING-OPT-AI
C:\Users\acer\AppData\Local\Programs\Python\Python311\python.exe main.py
```

CLI options:

```powershell
python main.py --version          # print version
python main.py --self-check       # construct all 7 workspaces headlessly and exit
python main.py --project 3        # open SQLite project id 3 on start
```

Set `QT_QPA_PLATFORM=offscreen` for headless smoke runs. Note: on this machine the
offscreen Qt platform ships no fonts (text shows as boxes in offscreen screenshots);
the real `windows` platform renders normally.

Train / refresh the bundled default AI surrogate (writes `data/datasets/`,
`data/models/` and `data/default_model.json`):

```powershell
python scripts/train_default_model.py --designs 260 --conditions 8 --seed 42 --model auto --cv 4
```

Run the tests (use the same interpreter that has the dependencies installed):

```powershell
C:\Users\acer\AppData\Local\Programs\Python\Python311\python.exe -m pytest tests -q
# or, when the dependency-equipped Python is first on PATH:
python -m pytest tests -q
```

Expected: 81 passed, 1 skipped (the STEP export test skips when optional CadQuery is
not installed).

---

## 5. The bundled default AI model

`data/default_model.json` points at the surrogate selected by
`scripts/train_default_model.py` (default settings: 260 synthetic designs × 8 flight
conditions = 2080 rows, grouped 80/20 train/test split, group-aware CV, model selected by
worst-target R² among `hist_gradient_boosting`, `random_forest`, `extra_trees` and
`xgboost`). It is **synthetic**: the labels come from the preliminary reduced-order
solver, so the surrogate approximates that solver, not wind-tunnel or CFD truth.
If XGBoost is not installed, train a scikit-learn model in the AI workspace or re-run
the training script (the script skips unavailable model types automatically).

---

## 6. Known limitations

- **Preliminary analysis only.** The reduced-order solver is a semi-empirical estimate
  (airfoil CD0 scaling, finite-wing lift-line slope, sweep compressibility corrections,
  Oswald efficiency). It is not a Navier–Stokes solution and is not validated for
  certification.
- **Winglets** use semi-empirical factors ("SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD").
  `fence` is modelled as a small tip device for comparison only; it is not a real fence
  model.
- **AI models** are trained on synthetic solver labels. Reported R² is usually below 1,
  and L/D is the hardest target. The MLP model is weak on small data. Extrapolation
  beyond the training domain triggers warnings but no guarantee.
- **OpenFOAM** setup is a single-level automatic snappyHexMesh with no prism layers and
  no mesh-independence study. The real smoke run on this machine finished 15 iterations
  without convergence (max skewness ≈ 4.0, `mesh_ok: false`) and gave CL ≈ 0.434,
  CD ≈ 0.079; results are tagged `OPENFOAM_SOLVER_OUTPUT` with assessment
  `NOT_CONVERGED` and must not be treated as converged CFD.
- **Bayesian optimisation** with the Gaussian process surrogate is CPU-heavy (roughly
  2–4 minutes at default settings); use GA/DE for quick studies.
- **STEP export** requires optional CadQuery; OBJ/STL export always works.
- **No structural analysis**, no flutter/aeroelasticity, no 6-DOF flight dynamics, no
  wind-tunnel validation, no airworthiness claim.
- **Offscreen Qt fonts**: screenshots under `QT_QPA_PLATFORM=offscreen` lack fonts on
  this machine; use the normal Windows platform for visual checks.
- **Synthetic data storage**: datasets and trained joblib models are saved under
  `data/`; delete them freely and regenerate from the UI or training script.

---

## 7. Documentation

- `docs/USER_MANUAL.md` — workspace-by-workspace walkthrough and workflows
- `docs/ARCHITECTURE.md` — modules, data flow, state management, persistence
- `docs/ENGINEERING.md` — equations, assumptions, provenance levels, validation scope
- `docs/CFD_GUIDE.md` — OpenFOAM setup, case generation, smoke-test record, reading results

## 8. Provenance labels used in the app

| Label | Meaning |
|---|---|
| `PRELIMINARY_ENGINEERING_ESTIMATE` / `PRELIMINARY_REDUCED_ORDER_ESTIMATE` | Reduced-order solver estimate |
| `SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD` | Winglet effect estimate |
| `SYNTHETIC_FROM_PRELIMINARY_SOLVER` | AI training data generated from the reduced-order solver |
| `AI_SURROGATE_PREDICTION` | Model prediction with bands/warnings |
| `OPENFOAM_SOLVER_OUTPUT` | Parsed from a real OpenFOAM run (check convergence assessment) |
| `IMPORTED_FIELD_CSV` | User-imported field data (not verified) |
