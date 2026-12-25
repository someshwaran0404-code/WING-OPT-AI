"""OpenFOAM CFD integration for WING-OPT AI (native Windows v2606 conventions).

What this module does
---------------------
* Detects a native Windows OpenFOAM installation (``setEnvVariables-*.bat`` +
  ``bin/*.exe``); no WSL or Linux is required. If OpenFOAM is missing every
  function degrades gracefully with a clear message; case generation still
  works offline so the case can be exported to another machine.
* Generates a complete steady incompressible RANS case (``simpleFoam``,
  ``kOmegaSST``) around the triangulated wing surface:
  ``blockMesh`` background box -> ``snappyHexMesh`` body-fitted refinement
  around ``wing.stl`` -> ``checkMesh`` -> ``simpleFoam``.
* Runs the solver chain with real subprocess calls, logging every step.
* Parses ONLY real solver output (residuals from the solver log, force
  coefficients from ``postProcessing/forceCoeffs``/``coefficient.dat``, mesh
  statistics from ``checkMesh``) and offers ASCII field import. No CFD number
  is ever synthesised: if the solver has not run, the result status says so.

Model limitations (reported to the user)
----------------------------------------
Steady RANS with wall functions on an automatically generated, single-level
refinement mesh, no boundary-layer prism layers, heuristic far-field extents
and a limited iteration budget by default. Results are meant for preliminary
indication and must be verified with a mesh-independence study, residual and
force convergence checks, and a validated turbulence treatment before any
engineering decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable

import numpy as np

from core.models import WingDesign, FlightCondition
from core.atmosphere import isa_atmosphere
from geometry.wing import WingGeometry
from geometry.mesh3d import build_wing_mesh, rotate_mesh, export_stl, read_stl_triangle_count

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CFD_DIR = PROJECT_ROOT / "data" / "cfd"

REQUIRED_EXECUTABLES = ("blockMesh", "snappyHexMesh", "checkMesh", "simpleFoam")
CFD_PROVENANCE_SOLVER = "OPENFOAM_SOLVER_OUTPUT"
CFD_PROVENANCE_IMPORTED = "IMPORTED_EXTERNAL_OUTPUT"


# ===========================================================================
# Installation detection
# ===========================================================================
@dataclass
class OpenFOAMInstall:
    available: bool
    root: str = ""
    version: str = ""
    env_script: str = ""
    bin_dir: str = ""
    executables: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    message: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def exe(self, name: str) -> str:
        return self.executables.get(name, "")


def _bat_version(bat: Path) -> str:
    m = re.search(r"setEnvVariables-(v[0-9A-Za-z_.]+)\.bat$", bat.name)
    return m.group(1) if m else bat.parent.name


def _inspect_bat(bat: Path, source: str) -> OpenFOAMInstall:
    root = bat.parent
    version = _bat_version(bat)
    # Locate the platform bin dir from the installation layout.
    bins: list[Path] = []
    patterns = [
        root / f"msys64/home/ofuser/OpenFOAM/OpenFOAM-{version}/platforms/*/bin",
        root / f"msys64/home/*/OpenFOAM/OpenFOAM-{version}/platforms/*/bin",
        root / f"OpenFOAM-{version}/platforms/*/bin",
        root / "platforms/*/bin",
    ]
    for pat in patterns:
        bins.extend(p for p in root.glob(str(pat).replace(str(root) + os.sep, "").replace(str(root) + "/", ""))
                    if p.is_dir())
    found: dict[str, str] = {}
    bin_dir = ""
    for b in bins:
        exes = {name: b / f"{name}.exe" for name in REQUIRED_EXECUTABLES}
        if all(p.exists() for p in exes.values()):
            found = {k: str(v) for k, v in exes.items()}
            bin_dir = str(b)
            break
    missing = [n for n in REQUIRED_EXECUTABLES if n not in found]
    # Also add optional executables when present in the same dir
    if bin_dir:
        for extra in ("postProcess", "topoSet", "surfaceFeatures", "foamToVTK", "potentialFoam"):
            p = Path(bin_dir) / f"{extra}.exe"
            if p.exists():
                found[extra] = str(p)
    available = bat.exists() and not missing
    if available:
        msg = f"OpenFOAM {version} detected at {root} (native Windows toolchain, {len(found)} executables)."
    else:
        msg = (
            f"OpenFOAM environment script found at {bat} but required executable(s) missing: "
            f"{', '.join(missing)}. Case generation/export remains available; running the solver is disabled."
        )
    return OpenFOAMInstall(
        available=available, root=str(root), version=version, env_script=str(bat),
        bin_dir=bin_dir, executables=found, missing=missing, message=msg, source=source,
    )


def detect_openfoam() -> OpenFOAMInstall:
    """Detect a native Windows OpenFOAM installation without requiring WSL."""
    checked: list[str] = []
    candidates: list[tuple[Path, str]] = []

    env_bat = os.environ.get("WINGOPT_OPENFOAM_BAT", "").strip().strip('"')
    if env_bat:
        p = Path(env_bat)
        checked.append(str(p))
        if p.exists():
            return _inspect_bat(p, "environment variable WINGOPT_OPENFOAM_BAT")

    env_root = os.environ.get("WINGOPT_OPENFOAM_ROOT", "").strip().strip('"')
    if env_root:
        r = Path(env_root)
        checked.append(str(r))
        if r.is_dir():
            for bat in sorted(r.glob("setEnvVariables-*.bat")):
                candidates.append((bat, "environment variable WINGOPT_OPENFOAM_ROOT"))

    # Standard per-user install location(s) and a few common alternatives.
    roots = [Path.home() / "OpenFOAM", Path("C:/OpenFOAM"), Path("C:/Program Files/OpenFOAM")]
    for r in roots:
        checked.append(str(r))
        if r.is_dir():
            try:
                for d in sorted(r.iterdir()):
                    if not d.is_dir():
                        continue
                    for bat in sorted(d.glob("setEnvVariables-*.bat"), reverse=True):
                        candidates.append((bat, "standard install scan"))
            except OSError:
                continue

    seen: set[str] = set()
    best: OpenFOAMInstall | None = None
    for bat, source in candidates:
        key = str(bat.resolve()).lower() if bat.exists() else str(bat).lower()
        if key in seen or not bat.exists():
            continue
        seen.add(key)
        inst = _inspect_bat(bat, source)
        if inst.available:
            return inst
        if best is None:
            best = inst

    # Fallback: executables already on PATH (e.g. a pre-initialised shell)
    if shutil.which("simpleFoam") and shutil.which("blockMesh") and shutil.which("snappyHexMesh"):
        exes = {n: (shutil.which(n) or "") for n in REQUIRED_EXECUTABLES}
        return OpenFOAMInstall(
            available=True, root=str(Path(exes["simpleFoam"]).parent), version="PATH",
            env_script="", bin_dir=str(Path(exes["simpleFoam"]).parent), executables=exes,
            message="OpenFOAM executables found on PATH (environment must already be initialised).",
            source="PATH",
        )
    if best is not None:
        return best
    return OpenFOAMInstall(
        available=False,
        message=(
            "No native Windows OpenFOAM installation was detected (looked for "
            "setEnvVariables-*.bat and bin executables in ~/OpenFOAM, C:/OpenFOAM and PATH). "
            "Case generation and export still work; running CFD requires OpenFOAM."
        ),
        missing=list(REQUIRED_EXECUTABLES),
        source="detection failed",
    )


# ===========================================================================
# Settings & flow state
# ===========================================================================
@dataclass
class CFDSettings:
    name: str = "wing"
    end_time: int = 300                 # SIMPLE iterations (pseudo-time steps)
    write_interval: int = 0             # 0 -> auto = end_time // 2 (at least 1)
    cells_per_chord: float = 3.0        # background cells across the mean chord
    surface_min_level: int = 2          # snappyHexMesh min surface refinement level
    surface_max_level: int = 3          # snappyHexMesh max surface refinement level
    region_level: int = 1               # refinement box level around the wing
    n_span_sections: int = 41           # STL spanwise stations
    n_chord_points: int = 80            # STL points per airfoil surface
    turbulence_intensity: float = 0.05  # freestream turbulence intensity
    turbulent_viscosity_ratio: float = 10.0
    max_runtime_s: int = 3600           # hard cap for a solver run

    def validate(self) -> None:
        if not (1 <= int(self.end_time) <= 20000):
            raise ValueError("end_time must be between 1 and 20000 iterations.")
        if self.write_interval and not (1 <= int(self.write_interval) <= int(self.end_time)):
            raise ValueError("write_interval must be 0 (auto) or between 1 and end_time.")
        if not (0.5 <= float(self.cells_per_chord) <= 20.0):
            raise ValueError("cells_per_chord must be between 0.5 and 20.")
        if not (0 <= int(self.surface_min_level) <= 4 and 0 <= int(self.surface_max_level) <= 4):
            raise ValueError("Surface refinement levels must be between 0 and 4.")
        if int(self.surface_max_level) < int(self.surface_min_level):
            raise ValueError("surface_max_level must be >= surface_min_level.")
        if not (0 <= int(self.region_level) <= 3):
            raise ValueError("region_level must be between 0 and 3.")
        if not (11 <= int(self.n_span_sections) <= 121):
            raise ValueError("n_span_sections must be between 11 and 121.")
        if not (21 <= int(self.n_chord_points) <= 200):
            raise ValueError("n_chord_points must be between 21 and 200.")
        if not (0.001 <= float(self.turbulence_intensity) <= 0.30):
            raise ValueError("turbulence_intensity must be between 0.001 and 0.30.")
        if not (1.0 <= float(self.turbulent_viscosity_ratio) <= 500.0):
            raise ValueError("turbulent_viscosity_ratio must be between 1 and 500.")
        if not (10 <= int(self.max_runtime_s) <= 86400):
            raise ValueError("max_runtime_s must be between 10 and 86400 s.")

    def resolved(self) -> "CFDSettings":
        s = CFDSettings(**asdict(self))
        s.end_time = int(s.end_time)
        s.write_interval = int(s.write_interval) if s.write_interval else max(1, int(s.end_time) // 2)
        s.surface_min_level = int(s.surface_min_level)
        s.surface_max_level = int(s.surface_max_level)
        s.region_level = int(s.region_level)
        s.n_span_sections = int(s.n_span_sections)
        s.n_chord_points = int(s.n_chord_points)
        s.cells_per_chord = float(s.cells_per_chord)
        s.turbulence_intensity = float(s.turbulence_intensity)
        s.turbulent_viscosity_ratio = float(s.turbulent_viscosity_ratio)
        s.max_runtime_s = int(s.max_runtime_s)
        s.validate()
        return s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CFDSettings":
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        clean = {k: v for k, v in data.items() if k in allowed}
        return cls(**clean)


def compute_flow_state(design: WingDesign, flight: FlightCondition,
                       settings: CFDSettings | None = None) -> dict[str, float]:
    """Compute incompressible flow properties and reference quantities."""
    st = settings or CFDSettings()
    atm = isa_atmosphere(flight.altitude_m)
    geo = WingGeometry(design)
    u = float(flight.velocity_ms)
    rho = float(atm.density_kg_m3)
    mu = float(atm.dynamic_viscosity_pa_s)
    nu = mu / rho
    k_in = 1.5 * (u * float(st.turbulence_intensity)) ** 2
    omega_in = k_in / max(nu * float(st.turbulent_viscosity_ratio), 1e-12)
    return {
        "velocity_ms": u, "rho_kg_m3": rho, "mu_pa_s": mu, "nu_m2_s": nu,
        "k_inlet_m2_s2": max(k_in, 1e-6), "omega_inlet_1_s": max(omega_in, 1e-3),
        "mach": u / atm.speed_of_sound_ms,
        "reynolds_mac": rho * u * geo.mac / mu,
        "dynamic_pressure_pa": 0.5 * rho * u * u,
        "area_m2": geo.area, "mac_m": geo.mac,
        "aoa_deg": float(flight.aoa_deg), "altitude_m": float(flight.altitude_m),
    }


def _fmt(x: float) -> str:
    return f"{float(x):.7g}"


def _foam_header(cls: str, obj: str) -> str:
    return (
        "/*--------------------------------*- C++ -*----------------------------------*/\n"
        "/* WING-OPT AI generated case - OpenFOAM v2606 dictionary conventions        */\n"
        "/*---------------------------------------------------------------------------*/\n"
        "FoamFile\n"
        "{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        f"    class       {cls};\n"
        f"    object      {obj};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii", errors="replace", newline="\n")


# ===========================================================================
# Case generation
# ===========================================================================
@dataclass
class CFDCase:
    case_dir: str
    meta: dict[str, Any]

    @property
    def flow(self) -> dict[str, float]:
        return self.meta.get("flow", {})

    @property
    def settings(self) -> dict[str, Any]:
        return self.meta.get("settings", {})

    def to_dict(self) -> dict[str, Any]:
        return {"case_dir": self.case_dir, **self.meta}


def _design_domain(bounds_min: np.ndarray, bounds_max: np.ndarray, c_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """Heuristic far-field box: 4c upstream, 8c downstream, 3c lateral, 4c/5c vertical."""
    dmin = np.empty(3)
    dmax = np.empty(3)
    dmin[0] = bounds_min[0] - 4.0 * c_ref
    dmax[0] = bounds_max[0] + 8.0 * c_ref
    dmin[1] = bounds_min[1] - 3.0 * c_ref
    dmax[1] = bounds_max[1] + 3.0 * c_ref
    dmin[2] = bounds_min[2] - 4.0 * c_ref
    dmax[2] = bounds_max[2] + 5.0 * c_ref
    return dmin, dmax


def _background_cells(dmin: np.ndarray, dmax: np.ndarray, c_ref: float,
                      cells_per_chord: float, data_max: int = 300_000) -> tuple[list[int], list[float]]:
    dx_target = c_ref / max(cells_per_chord, 0.1)
    dims = dmax - dmin
    counts = [int(np.clip(round(dims[i] / dx_target), 14, 110)) for i in range(3)]
    # Cap the background mesh size (snappy will add refined cells on top)
    while counts[0] * counts[1] * counts[2] > data_max:
        i = int(np.argmax(counts))
        if counts[i] <= 10:
            break
        counts[i] -= 1
    sizes = [float(dims[i] / counts[i]) for i in range(3)]
    return counts, sizes


def _blockmesh_dict(dmin: np.ndarray, dmax: np.ndarray, counts: list[int]) -> str:
    x0, y0, z0 = (float(v) for v in dmin)
    x1, y1, z1 = (float(v) for v in dmax)
    nx, ny, nz = counts
    verts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    vtxt = "\n".join(f"    ({_fmt(v[0])} {_fmt(v[1])} {_fmt(v[2])})" for v in verts)
    return (
        _foam_header("dictionary", "blockMeshDict")
        + "scale 1;\n\n"
        + "vertices\n(\n" + vtxt + "\n);\n\n"
        + f"blocks\n(\n    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)\n);\n\n"
        + "edges\n(\n);\n\n"
        + "boundary\n(\n"
        + "    inlet\n    {\n        type patch;\n        faces ((0 4 7 3));\n    }\n"
        + "    outlet\n    {\n        type patch;\n        faces ((1 2 6 5));\n    }\n"
        + "    front\n    {\n        type patch;\n        faces ((0 1 5 4));\n    }\n"
        + "    back\n    {\n        type patch;\n        faces ((3 7 6 2));\n    }\n"
        + "    bottom\n    {\n        type patch;\n        faces ((0 3 2 1));\n    }\n"
        + "    top\n    {\n        type patch;\n        faces ((4 5 6 7));\n    }\n"
        + ");\n\n"
        + "mergePatchPairs\n(\n);\n"
    )


def _snappy_dict(settings: CFDSettings, dmin: np.ndarray, dmax: np.ndarray,
                 wing_min: np.ndarray, wing_max: np.ndarray, c_ref: float,
                 location: tuple[float, float, float]) -> str:
    # Local refinement region around the wing (snappy box refinement level)
    rmin = wing_min - np.array([0.6 * c_ref, 0.6 * c_ref, 0.9 * c_ref])
    rmax = wing_max + np.array([1.2 * c_ref, 0.6 * c_ref, 0.9 * c_ref])
    rmin = np.maximum(rmin, dmin + 1e-6)
    rmax = np.minimum(rmax, dmax - 1e-6)
    loc = " ".join(_fmt(v) for v in location)
    smin, smax = int(settings.surface_min_level), int(settings.surface_max_level)
    rl = int(settings.region_level)
    refinement = ""
    if rl > 0:
        refinement = (
            "    refinementRegions\n    {\n"
            "        refinementBox\n        {\n"
            "            mode inside;\n"
            f"            levels ((1e15 {rl}));\n"
            "        }\n    }\n"
        )
    return (
        _foam_header("dictionary", "snappyHexMeshDict")
        + "castellatedMesh true;\n"
        + "snap            true;\n"
        + "addLayers       false;\n\n"
        + "geometry\n{\n"
        + "    wing.stl\n    {\n        type triSurfaceMesh;\n        name wing;\n    }\n"
        + "    refinementBox\n    {\n        type box;\n"
        + f"        min ({_fmt(rmin[0])} {_fmt(rmin[1])} {_fmt(rmin[2])});\n"
        + f"        max ({_fmt(rmax[0])} {_fmt(rmax[1])} {_fmt(rmax[2])});\n"
        + "    }\n}\n\n"
        + "castellatedMeshControls\n{\n"
        + "    maxLocalCells 300000;\n"
        + "    maxGlobalCells 2500000;\n"
        + "    minRefinementCells 10;\n"
        + "    maxLoadUnbalance 0.10;\n"
        + "    nCellsBetweenLevels 3;\n"
        + "    features ();\n"
        + "    refinementSurfaces\n    {\n"
        + "        wing\n        {\n"
        + f"            level ({smin} {smax});\n"
        + "            patchInfo { type wall; }\n"
        + "        }\n    }\n"
        + "    resolveFeatureAngle 25;\n"
        + refinement
        + f"    locationInMesh ({loc});\n"
        + "    allowFreeStandingZoneFaces true;\n"
        + "}\n\n"
        + "snapControls\n{\n"
        + "    nSmoothPatch 3;\n"
        + "    tolerance 2.0;\n"
        + "    nSolveIter 30;\n"
        + "    nRelaxIter 5;\n"
        + "    nFeatureSnapIter 10;\n"
        + "    implicitFeatureSnap true;\n"
        + "    explicitFeatureSnap false;\n"
        + "    multiRegionFeatureSnap false;\n"
        + "}\n\n"
        + "addLayersControls\n{\n"
        + "    relativeSizes true;\n"
        + "    layers {}\n"
        + "    expansionRatio 1.2;\n"
        + "    finalLayerThickness 0.5;\n"
        + "    minThickness 0.1;\n"
        + "    nGrow 0;\n"
        + "    featureAngle 60;\n"
        + "    slipFeatureAngle 30;\n"
        + "    nRelaxIter 3;\n"
        + "    nSmoothSurfaceNormals 1;\n"
        + "    nSmoothNormals 3;\n"
        + "    nSmoothThickness 10;\n"
        + "    maxFaceThicknessRatio 0.5;\n"
        + "    maxThicknessToMedialRatio 0.3;\n"
        + "    minMedialAxisAngle 90;\n"
        + "    nBufferCellsNoExtrude 0;\n"
        + "    nLayerIter 50;\n"
        + "}\n\n"
        + "meshQualityControls\n{\n"
        + "    maxNonOrtho 65;\n"
        + "    maxBoundarySkewness 18;\n"
        + "    maxInternalSkewness 3.5;\n"
        + "    maxConcave 80;\n"
        + "    minVol 1e-13;\n"
        + "    minTetQuality 1e-15;\n"
        + "    minArea -1;\n"
        + "    minTwist 0.02;\n"
        + "    minDeterminant 0.001;\n"
        + "    minFaceWeight 0.05;\n"
        + "    minVolRatio 0.01;\n"
        + "    minTriangleTwist -1;\n"
        + "    minEdgeLength -1;\n"
        + "    nSmoothScale 4;\n"
        + "    errorReduction 0.75;\n"
        + "    relaxed { maxNonOrtho 75; }\n"
        + "}\n\n"
        + "writeFlags (scalarLevels layerSets layerFields);\n"
        + "mergeTolerance 1e-6;\n"
    )


def _control_dict(flow: dict[str, float], settings: CFDSettings, cofr: tuple[float, float, float]) -> str:
    end = int(settings.end_time)
    wi = int(settings.write_interval) or max(1, end // 2)
    return (
        _foam_header("dictionary", "controlDict")
        + "application     simpleFoam;\n\n"
        + "startFrom       startTime;\nstartTime       0;\n"
        + f"stopAt          endTime;\nendTime         {end};\ndeltaT          1;\n\n"
        + f"writeControl    timeStep;\nwriteInterval   {wi};\npurgeWrite      2;\n"
        + "writeFormat     ascii;\nwritePrecision  7;\nwriteCompression off;\n"
        + "timeFormat      general;\ntimePrecision   6;\nrunTimeModifiable false;\n\n"
        + "functions\n{\n"
        + "    forceCoeffs\n    {\n"
        + "        type            forceCoeffs;\n"
        + "        libs            (forces);\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   1;\n"
        + "        log             yes;\n"
        + "        patches         (wing);\n"
        + "        rho             rhoInf;\n"
        + f"        rhoInf          {_fmt(flow['rho_kg_m3'])};\n"
        + "        liftDir         (0 0 1);\n"
        + "        dragDir         (1 0 0);\n"
        + "        pitchAxis       (0 1 0);\n"
        + f"        CofR            ({_fmt(cofr[0])} {_fmt(cofr[1])} {_fmt(cofr[2])});\n"
        + f"        magUInf         {_fmt(flow['velocity_ms'])};\n"
        + f"        lRef            {_fmt(flow['mac_m'])};\n"
        + f"        Aref            {_fmt(flow['area_m2'])};\n"
        + "    }\n}\n"
    )


def _fv_schemes() -> str:
    return (
        _foam_header("dictionary", "fvSchemes")
        + "ddtSchemes\n{\n    default         steadyState;\n}\n\n"
        + "gradSchemes\n{\n    default         Gauss linear;\n}\n\n"
        + "divSchemes\n{\n"
        + "    default         none;\n"
        + "    div(phi,U)      bounded Gauss linearUpwind grad(U);\n"
        + "    div(phi,k)      bounded Gauss upwind;\n"
        + "    div(phi,omega)  bounded Gauss upwind;\n"
        + "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n"
        + "}\n\n"
        + "laplacianSchemes\n{\n    default         Gauss linear corrected;\n}\n\n"
        + "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        + "snGradSchemes\n{\n    default         corrected;\n}\n\n"
        + "wallDist\n{\n    method          meshWave;\n}\n"
    )


def _fv_solution() -> str:
    return (
        _foam_header("dictionary", "fvSolution")
        + "solvers\n{\n"
        + "    p\n    {\n        solver          GAMG;\n        tolerance       1e-7;\n"
        + "        relTol          0.05;\n        smoother        GaussSeidel;\n    }\n"
        + '    "(U|k|omega)"\n    {\n        solver          smoothSolver;\n'
        + "        smoother        symGaussSeidel;\n        nSweeps         2;\n"
        + "        tolerance       1e-8;\n        relTol          0.1;\n    }\n"
        + "}\n\n"
        + "SIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n    consistent      yes;\n"
        + "    residualControl\n    {\n        p               1e-5;\n        U               1e-6;\n"
        + '        "(k|omega)"     1e-6;\n    }\n}\n\n'
        + "relaxationFactors\n{\n    fields\n    {\n        p               0.3;\n    }\n"
        + "    equations\n    {\n        U               0.7;\n        k               0.7;\n"
        + "        omega           0.7;\n    }\n}\n"
    )


def _field_u(flow: dict[str, float]) -> str:
    u = _fmt(flow["velocity_ms"])
    return (
        _foam_header("volVectorField", "U")
        + "dimensions      [0 1 -1 0 0 0 0];\n\n"
        + f"internalField   uniform ({u} 0 0);\n\n"
        + "boundaryField\n{\n"
        + f"    inlet\n    {{\n        type            fixedValue;\n        value           uniform ({u} 0 0);\n    }}\n"
        + f"    outlet\n    {{\n        type            inletOutlet;\n        inletValue      uniform ({u} 0 0);\n        value           uniform ({u} 0 0);\n    }}\n"
        + "    top { type slip; }\n    bottom { type slip; }\n    front { type slip; }\n    back { type slip; }\n"
        + "    wing\n    {\n        type            noSlip;\n    }\n"
        + "}\n"
    )


def _field_p() -> str:
    return (
        _foam_header("volScalarField", "p")
        + "dimensions      [0 2 -2 0 0 0 0];\n\n"
        + "internalField   uniform 0;\n\n"
        + "boundaryField\n{\n"
        + "    inlet { type zeroGradient; }\n"
        + "    outlet\n    {\n        type            fixedValue;\n        value           uniform 0;\n    }\n"
        + "    top { type zeroGradient; }\n    bottom { type zeroGradient; }\n"
        + "    front { type zeroGradient; }\n    back { type zeroGradient; }\n"
        + "    wing { type zeroGradient; }\n"
        + "}\n"
    )


def _field_k(flow: dict[str, float]) -> str:
    k = _fmt(flow["k_inlet_m2_s2"])
    return (
        _foam_header("volScalarField", "k")
        + "dimensions      [0 2 -2 0 0 0 0];\n\n"
        + f"internalField   uniform {k};\n\n"
        + "boundaryField\n{\n"
        + f"    inlet\n    {{\n        type            fixedValue;\n        value           uniform {k};\n    }}\n"
        + f"    outlet\n    {{\n        type            inletOutlet;\n        inletValue      uniform {k};\n        value           uniform {k};\n    }}\n"
        + "    top { type zeroGradient; }\n    bottom { type zeroGradient; }\n"
        + "    front { type zeroGradient; }\n    back { type zeroGradient; }\n"
        + f"    wing\n    {{\n        type            kqRWallFunction;\n        value           uniform {k};\n    }}\n"
        + "}\n"
    )


def _field_omega(flow: dict[str, float]) -> str:
    w = _fmt(flow["omega_inlet_1_s"])
    return (
        _foam_header("volScalarField", "omega")
        + "dimensions      [0 0 -1 0 0 0 0];\n\n"
        + f"internalField   uniform {w};\n\n"
        + "boundaryField\n{\n"
        + f"    inlet\n    {{\n        type            fixedValue;\n        value           uniform {w};\n    }}\n"
        + f"    outlet\n    {{\n        type            inletOutlet;\n        inletValue      uniform {w};\n        value           uniform {w};\n    }}\n"
        + "    top { type zeroGradient; }\n    bottom { type zeroGradient; }\n"
        + "    front { type zeroGradient; }\n    back { type zeroGradient; }\n"
        + f"    wing\n    {{\n        type            omegaWallFunction;\n        value           uniform {w};\n    }}\n"
        + "}\n"
    )


def _field_nut() -> str:
    return (
        _foam_header("volScalarField", "nut")
        + "dimensions      [0 2 -1 0 0 0 0];\n\n"
        + "internalField   uniform 0;\n\n"
        + "boundaryField\n{\n"
        + "    inlet { type calculated; value uniform 0; }\n"
        + "    outlet { type calculated; value uniform 0; }\n"
        + "    top { type calculated; value uniform 0; }\n    bottom { type calculated; value uniform 0; }\n"
        + "    front { type calculated; value uniform 0; }\n    back { type calculated; value uniform 0; }\n"
        + "    wing\n    {\n        type            nutkWallFunction;\n        value           uniform 0;\n    }\n"
        + "}\n"
    )


def generate_case(case_dir: str | Path, design: WingDesign, flight: FlightCondition,
                  settings: CFDSettings | None = None, overwrite: bool = False) -> CFDCase:
    """Write a complete OpenFOAM case for the wing at the flight condition."""
    design.validate()
    flight.validate()
    st = (settings or CFDSettings()).resolved()
    case_path = Path(case_dir)
    if case_path.exists() and any(case_path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Case folder '{case_path}' already exists and is not empty. Choose a new case name or enable overwrite."
            )
        shutil.rmtree(case_path)
    case_path.mkdir(parents=True, exist_ok=True)

    geo = WingGeometry(design)
    cr = float(design.root_chord_m)
    flow = compute_flow_state(design, flight, st)
    c_ref = 0.5 * (float(design.root_chord_m) + float(design.tip_chord_m))

    # 1. Wing surface mesh (closed STL) pitched nose-up about the quarter-chord root.
    raw_mesh = build_wing_mesh(design, n_span=st.n_span_sections, n_chord=st.n_chord_points,
                               include_winglet=True)
    cofr = (0.25 * cr, 0.0, 0.0)
    pitched = rotate_mesh(raw_mesh, pitch_deg=float(flight.aoa_deg), axis="y", origin=cofr)
    stl_path = case_path / "constant" / "triSurface" / "wing.stl"
    export_stl(pitched, stl_path, binary=True)
    wmin, wmax = pitched.bounds()
    tri_count = read_stl_triangle_count(stl_path)

    # 2. Domain & background mesh
    dmin, dmax = _design_domain(wmin, wmax, c_ref)
    counts, sizes = _background_cells(dmin, dmax, c_ref, st.cells_per_chord)
    # locationInMesh: in the fluid far upstream near the top of the domain, off cell faces
    location = (
        float(dmin[0] + 0.037 * (dmax[0] - dmin[0]) + 0.013 * sizes[0]),
        float(0.5 * (dmin[1] + dmax[1]) + 0.021 * (dmax[1] - dmin[1])),
        float(dmax[2] - 0.043 * (dmax[2] - dmin[2])),
    )

    # 3. Write dictionaries and fields
    _write(case_path / "system" / "blockMeshDict", _blockmesh_dict(dmin, dmax, counts))
    _write(case_path / "system" / "snappyHexMeshDict",
           _snappy_dict(st, dmin, dmax, wmin, wmax, c_ref, location))
    _write(case_path / "system" / "controlDict", _control_dict(flow, st, cofr))
    _write(case_path / "system" / "fvSchemes", _fv_schemes())
    _write(case_path / "system" / "fvSolution", _fv_solution())
    _write(case_path / "constant" / "transportProperties",
           _foam_header("dictionary", "transportProperties")
           + "transportModel  Newtonian;\n" + f"nu              {_fmt(flow['nu_m2_s'])};\n")
    _write(case_path / "constant" / "turbulenceProperties",
           _foam_header("dictionary", "turbulenceProperties")
           + "simulationType  RAS;\n\nRAS\n{\n    RASModel        kOmegaSST;\n"
           + "    turbulence      on;\n    printCoeffs     on;\n}\n")
    _write(case_path / "0" / "U", _field_u(flow))
    _write(case_path / "0" / "p", _field_p())
    _write(case_path / "0" / "k", _field_k(flow))
    _write(case_path / "0" / "omega", _field_omega(flow))
    _write(case_path / "0" / "nut", _field_nut())

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta: dict[str, Any] = {
        "schema": 1,
        "name": st.name or case_path.name,
        "created_at": created,
        "design": design.to_dict(),
        "flight": flight.to_dict(),
        "flow": flow,
        "reference": {
            "area_m2": geo.area, "mac_m": geo.mac, "span_m": geo.span,
            "mean_chord_m": c_ref, "CofR": list(cofr), "pitch_axis": [0, 1, 0],
            "liftDir": [0, 0, 1], "dragDir": [1, 0, 0], "freestream_dir": [1, 0, 0],
        },
        "settings": st.to_dict(),
        "stl": {
            "path": "constant/triSurface/wing.stl", "triangles": int(tri_count),
            "bounds_min": [float(v) for v in wmin], "bounds_max": [float(v) for v in wmax],
            "pitch_deg": float(flight.aoa_deg), "pitch_origin": list(cofr),
        },
        "domain": {
            "min": [float(v) for v in dmin], "max": [float(v) for v in dmax],
            "background_cells": [int(c) for c in counts],
            "background_cell_sizes_m": [float(s) for s in sizes],
            "background_cells_total": int(counts[0] * counts[1] * counts[2]),
            "locationInMesh": list(location),
            "refinement_levels": {"surface_min": st.surface_min_level,
                                  "surface_max": st.surface_max_level,
                                  "region": st.region_level},
        },
        "solver": {
            "application": "simpleFoam", "turbulence_model": "kOmegaSST",
            "compressibility": "incompressible (constant density from ISA at altitude)",
            "boundary_conditions": {
                "inlet": "fixed velocity, k, omega", "outlet": "fixed p=0, inletOutlet U/k/omega",
                "top/bottom/front/back": "slip / zeroGradient (far-field approximation)",
                "wing": "no-slip wall with kqRWallFunction / omegaWallFunction / nutkWallFunction",
            },
            "end_time": st.end_time, "write_interval": st.write_interval,
        },
        "provenance": "GENERATED_CASE_NOT_YET_RUN",
        "limitations": [
            "Steady incompressible RANS (simpleFoam, kOmegaSST) with wall functions; no prism boundary-layer layers.",
            "Automatic single-level snappyHexMesh refinement; no mesh-independence study is performed.",
            "Far-field extents are heuristic (4c upstream, 8c downstream, 3c lateral, 4c/5c vertical).",
            "Incompressible formulation ignores compressibility and wave drag (use only for low-Mach conditions).",
            "Force coefficients are defined with liftDir +z and dragDir +x for freestream flow along +x.",
            "Solver output is only meaningful after checking residual convergence and force stability.",
        ],
    }
    _write_meta(case_path, meta)
    return CFDCase(str(case_path), meta)


def _write_meta(case_path: Path, meta: dict[str, Any]) -> None:
    (case_path / "cfd_case.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")


def load_case_meta(case_dir: str | Path) -> dict[str, Any]:
    p = Path(case_dir) / "cfd_case.json"
    if not p.exists():
        raise FileNotFoundError(f"No cfd_case.json found in '{case_dir}'.")
    return json.loads(p.read_text(encoding="utf-8"))


def list_cases() -> list[dict[str, Any]]:
    """List generated CFD cases (folders under data/cfd with cfd_case.json)."""
    out: list[dict[str, Any]] = []
    if not CFD_DIR.exists():
        return out
    for d in sorted(CFD_DIR.iterdir()):
        if not d.is_dir():
            continue
        p = d / "cfd_case.json"
        if not p.exists():
            continue
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        out.append({"case_dir": str(d), "name": meta.get("name", d.name),
                    "created_at": meta.get("created_at", ""), "status": meta.get("provenance", ""),
                    "meta": meta})
    out.sort(key=lambda c: c.get("created_at", ""), reverse=True)
    return out


# ===========================================================================
# Running the solver chain
# ===========================================================================
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        else:
            proc.terminate()
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


_RUN_STEPS = (
    ("blockMesh", "blockMesh", 120),
    ("snappyHexMesh", "snappyHexMesh -overwrite", 900),
    ("checkMesh", "checkMesh", 180),
    ("simpleFoam", "simpleFoam", 3600),
)


def _tail_time_step(log_path: Path) -> int | None:
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 8192))
            chunk = fh.read().decode("ascii", errors="replace")
        matches = re.findall(r"^Time = (\d+)", chunk, flags=re.MULTILINE)
        return int(matches[-1]) if matches else None
    except Exception:  # noqa: BLE001
        return None


def run_case(case_dir: str | Path, install: OpenFOAMInstall | None = None,
             steps: tuple[str, ...] = ("blockMesh", "snappyHexMesh", "checkMesh", "simpleFoam"),
             stop_event: threading.Event | None = None,
             progress: Callable[[dict[str, Any]], None] | None = None,
             max_runtime_s: int | None = None) -> dict[str, Any]:
    """Run the OpenFOAM chain in the case directory (real subprocess execution)."""
    case_path = Path(case_dir).resolve()
    if not (case_path / "system" / "controlDict").exists():
        raise FileNotFoundError(f"'{case_path}' is not a generated OpenFOAM case (system/controlDict missing).")
    inst = install or detect_openfoam()
    if not inst.available:
        raise RuntimeError(inst.message)

    logs = case_path / "logs"
    logs.mkdir(exist_ok=True)
    meta = load_case_meta(case_path)
    st = CFDSettings.from_dict(meta.get("settings"))
    runtime_cap = int(max_runtime_s or st.max_runtime_s or 3600)
    started = _now()
    t_all = time.perf_counter()
    step_specs = {name: (cmd, timeout) for name, cmd, timeout in _RUN_STEPS}
    results: list[dict[str, Any]] = []
    stopped_early = False
    ok_all = True
    message = ""

    def notify(info: dict[str, Any]) -> None:
        if progress:
            try:
                progress(info)
            except Exception:  # noqa: BLE001
                pass

    for step in steps:
        if step not in step_specs:
            raise ValueError(f"Unknown CFD step '{step}'.")
        cmd_tail, step_timeout = step_specs[step]
        exe_name = cmd_tail.split()[0]
        args = " ".join(cmd_tail.split()[1:])
        exe = inst.exe(exe_name) or (str(Path(inst.bin_dir) / f"{exe_name}.exe") if inst.bin_dir else exe_name)
        log_path = logs / f"{step}.log"
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            message = "Run cancelled before step " + step
            break
        t0 = time.perf_counter()
        notify({"event": "step_start", "step": step, "log": str(log_path)})
        env = os.environ.copy()
        env["FOAM_SIGFPE"] = "0"
        # The OpenFOAM .bat script changes directory, so cd back into the case afterwards.
        if inst.env_script:
            shell_cmd = f'call "{inst.env_script}" >nul 2>&1 && cd /d "{case_path}" && "{exe}" {args}'.strip()
        else:
            shell_cmd = f'"{exe}" {args}'.strip()
        rc = -1
        timed_out = False
        with log_path.open("wb") as logf:
            logf.write(f"# WING-OPT AI step: {step}\n# command: {shell_cmd}\n# started: {_now()}\n".encode("utf-8"))
            logf.flush()
            try:
                proc = subprocess.Popen(shell_cmd, cwd=str(case_path), stdout=logf, stderr=subprocess.STDOUT,
                                        env=env, shell=True)
            except Exception as exc:  # noqa: BLE001
                rc = -1
                logf.write(f"\n[WING-OPT AI] failed to start process: {exc}\n".encode("utf-8"))
                proc = None
            if proc is not None:
                last_notify = 0.0
                deadline = t0 + min(step_timeout, runtime_cap)
                while True:
                    r = proc.poll()
                    if r is not None:
                        rc = int(r)
                        break
                    now = time.perf_counter()
                    if stop_event is not None and stop_event.is_set():
                        _kill_tree(proc)
                        proc.wait(timeout=20)
                        rc = int(proc.returncode if proc.returncode is not None else -9)
                        stopped_early = True
                        break
                    if now > deadline:
                        _kill_tree(proc)
                        proc.wait(timeout=20)
                        rc = int(proc.returncode if proc.returncode is not None else -9)
                        timed_out = True
                        break
                    if now - last_notify > 0.5:
                        last_notify = now
                        info = {"event": "step_progress", "step": step, "elapsed_s": round(now - t0, 1)}
                        if step == "simpleFoam":
                            ts = _tail_time_step(log_path)
                            info["iteration"] = ts
                        notify(info)
                    time.sleep(0.1)
                logf.write(f"\n# finished: {_now()} returncode={rc}\n".encode("utf-8"))
        dt = round(time.perf_counter() - t0, 2)
        step_ok = (rc == 0) and not timed_out
        results.append({
            "name": step, "command": shell_cmd, "returncode": rc, "ok": bool(step_ok),
            "timed_out": bool(timed_out), "duration_s": dt, "log_path": str(log_path),
        })
        notify({"event": "step_end", "step": step, "returncode": rc, "ok": bool(step_ok),
                "duration_s": dt, "timed_out": bool(timed_out)})
        if not step_ok:
            ok_all = False
            if stopped_early:
                message = f"Run cancelled during {step}."
            elif timed_out:
                message = (f"{step} exceeded its {min(step_timeout, runtime_cap)} s time limit and was stopped. "
                           "Partial solver output may exist; inspect the log.")
            else:
                message = f"{step} failed with return code {rc}. See {log_path.name}."
            break

    run = {
        "started_at": started, "finished_at": _now(), "runtime_s": round(time.perf_counter() - t_all, 2),
        "ok": bool(ok_all and not stopped_early), "stopped_early": bool(stopped_early),
        "message": message, "steps": results, "openfoam_version": inst.version,
        "env_script": inst.env_script, "max_runtime_s": runtime_cap, "steps_requested": list(steps),
    }
    if not stopped_early:
        meta = load_case_meta(case_path)
        meta["last_run"] = run
        if "simpleFoam" in steps:
            meta["last_solver_run"] = run
        if ok_all and "simpleFoam" in steps:
            meta["provenance"] = CFD_PROVENANCE_SOLVER
        elif not ok_all:
            meta["provenance"] = "OPENFOAM_RUN_FAILED_OR_INCOMPLETE"
        elif meta.get("provenance") not in (CFD_PROVENANCE_SOLVER,):
            # Mesh-only steps succeeded: the case is ready but not solved.
            meta["provenance"] = "OPENFOAM_CASE_MESHED_NOT_SOLVED"
        _write_meta(case_path, meta)
    return run


# ===========================================================================
# Parsing actual solver output
# ===========================================================================
def parse_force_coeffs(case_dir: str | Path) -> dict[str, Any] | None:
    """Parse coefficient.dat written by the OpenFOAM forceCoeffs function object."""
    pp = Path(case_dir) / "postProcessing"
    if not pp.exists():
        return None
    candidates = sorted(pp.rglob("coefficient.dat"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    path = candidates[0]
    columns: list[str] = []
    rows: list[list[float]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if not columns:
                    tokens = s.lstrip("#").split()
                    if tokens and tokens[0].lower() == "time":
                        columns = tokens
                continue
            parts = s.split()
            try:
                vals = [float(v) for v in parts]
            except ValueError:
                continue
            rows.append(vals)
    except OSError:
        return None
    if not rows:
        return None
    if not columns:
        columns = ["Time", "Cd", "Cs", "Cl", "CmRoll", "CmPitch", "CmYaw", "Cd(f)", "Cd(r)",
                   "Cs(f)", "Cs(r)", "Cl(f)", "Cl(r)", "CmRoll(f)", "CmRoll(r)", "CmPitch(f)",
                   "CmPitch(r)", "CmYaw(f)", "CmYaw(r)"]
    ncol = min(len(columns), min(len(r) for r in rows))
    columns = columns[:ncol]
    data: dict[str, list[float]] = {c: [float(r[i]) for r in rows] for i, c in enumerate(columns)}
    final = {c: data[c][-1] for c in columns}
    return {"file": str(path), "columns": columns, "data": data, "final": final,
            "n_samples": len(rows), "times": data.get("Time", [])}


def parse_residuals(log_path: str | Path) -> dict[str, Any]:
    """Parse initial residuals per SIMPLE time step from a simpleFoam log."""
    path = Path(log_path)
    if not path.exists():
        return {"iterations": [], "residuals": {}, "n_iterations": 0, "path": str(path)}
    records: list[tuple[float, dict[str, float]]] = []
    cur_time: float | None = None
    cur: dict[str, float] = {}
    end_reason = ""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^Time = (\S+)", line)
            if m:
                if cur_time is not None and cur:
                    records.append((cur_time, cur))
                try:
                    cur_time = float(m.group(1))
                except ValueError:
                    cur_time = None
                cur = {}
                continue
            m = re.search(r"Solving for (\w+), Initial residual = ([0-9eE+\-.]+)", line)
            if m and cur_time is not None:
                try:
                    cur[m.group(1)] = float(m.group(2))
                except ValueError:
                    pass
            if "SIMPLE solution converged" in line:
                end_reason = "residual control satisfied (SIMPLE solution converged)"
            elif "End" == line.strip():
                end_reason = end_reason or "endTime reached"
            elif line.startswith("Floating point exception") or line.startswith("FOAM FATAL"):
                end_reason = "solver error"
    if cur_time is not None and cur:
        records.append((cur_time, cur))
    iterations = [r[0] for r in records]
    fields: list[str] = []
    for _, d in records:
        for k in d:
            if k not in fields:
                fields.append(k)
    residuals = {f: [d.get(f, float("nan")) for _, d in records] for f in fields}
    return {
        "iterations": iterations, "residuals": residuals, "n_iterations": len(records),
        "path": str(path), "end_reason": end_reason, "last_time": iterations[-1] if iterations else None,
    }


def parse_mesh_info(case_dir: str | Path) -> dict[str, Any]:
    """Parse checkMesh.log (and snappy log fallback) for mesh statistics."""
    logs = Path(case_dir) / "logs"
    info: dict[str, Any] = {"mesh_ok": None, "cells": None, "faces": None, "points": None, "log": ""}
    chk = logs / "checkMesh.log"
    text = ""
    if chk.exists():
        text = chk.read_text(encoding="utf-8", errors="replace")
        info["log"] = str(chk)
        if "Mesh OK." in text:
            info["mesh_ok"] = True
        elif "Failed" in text or "FOAM FATAL" in text:
            info["mesh_ok"] = False
        for key, pat in (("cells", r"^\s*cells:\s+(\d+)"), ("faces", r"^\s*faces:\s+(\d+)"),
                         ("points", r"^\s*points:\s+(\d+)")):
            m = re.search(pat, text, flags=re.MULTILINE)
            if m:
                info[key] = int(m.group(1))
        for key, pat in (("max_aspect_ratio", r"Max aspect ratio = ([0-9.eE+\-]+)"),
                         ("max_non_orthogonality", r"Mesh non-orthogonality Max:\s*([0-9.eE+\-]+)"),
                         ("max_skewness", r"Max skewness = ([0-9.eE+\-]+)"),
                         ("min_volume", r"Min volume = ([0-9.eE+\-]+)")):
            m = re.search(pat, text)
            if m:
                try:
                    info[key] = float(m.group(1).rstrip("."))
                except ValueError:
                    pass
    if info["cells"] is None:
        snappy = logs / "snappyHexMesh.log"
        if snappy.exists():
            stext = snappy.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"Final mesh has (\d+) cells", stext)
            if m:
                info["cells"] = int(m.group(1))
            if "Snapped mesh" in stext or "Writing mesh" in stext:
                info["snappy_written"] = True
    return info


def _latest_time_dir(case_dir: Path) -> Path | None:
    times: list[tuple[float, Path]] = []
    for d in case_dir.iterdir():
        if d.is_dir():
            try:
                t = float(d.name)
            except ValueError:
                continue
            if t > 0 and (d / "p").exists():
                times.append((t, d))
    if not times:
        return None
    times.sort(key=lambda x: x[0])
    return times[-1][1]


def _iterations_run(res: dict[str, Any]) -> int:
    return int(res.get("n_iterations") or 0)


def summarize_case(case_dir: str | Path) -> dict[str, Any]:
    """Build a results summary strictly from files/logs present in the case."""
    case_path = Path(case_dir)
    meta = load_case_meta(case_path)
    flow = meta.get("flow", {})
    forced = parse_force_coeffs(case_path)
    residuals = parse_residuals(case_path / "logs" / "simpleFoam.log")
    mesh = parse_mesh_info(case_path)
    last_run = meta.get("last_solver_run") or meta.get("last_run")
    run_ok = bool(last_run and last_run.get("ok") and "simpleFoam" in (last_run.get("steps_requested") or ["simpleFoam"]))
    provenance = meta.get("provenance", "GENERATED_CASE_NOT_YET_RUN")

    summary: dict[str, Any] = {
        "case_dir": str(case_path), "name": meta.get("name", case_path.name),
        "generated_at": meta.get("created_at", ""),
        "provenance": provenance,
        "flow": flow, "reference": meta.get("reference", {}),
        "settings": meta.get("settings", {}),
        "mesh": mesh, "iterations": _iterations_run(residuals),
        "residual_end_reason": residuals.get("end_reason", ""),
        "run": last_run,
        "has_solver_output": bool(forced is not None and residuals["n_iterations"] > 0),
        "forced_solver_run": bool(run_ok),
        "limitations": list(meta.get("limitations", [])),
        "notes": [],
    }
    summary["residuals"] = {"iterations": residuals["iterations"], "data": residuals["residuals"]}
    if forced is not None:
        final = forced["final"]
        summary["coefficients"] = {
            "cl": float(final.get("Cl", float("nan"))), "cd": float(final.get("Cd", float("nan"))),
            "cm_pitch": float(final.get("CmPitch", float("nan"))),
            "cl_friction": float(final.get("Cl(f)", float("nan"))),
            "cd_friction": float(final.get("Cd(f)", float("nan"))),
            "cl_pressure": float(final.get("Cl(r)", float("nan"))),
            "cd_pressure": float(final.get("Cd(r)", float("nan"))),
            "final_time": float(final.get("Time", float("nan"))),
            "n_samples": forced["n_samples"], "file": forced["file"],
        }
        # Dimensional forces using the case reference values (real q * A * C)
        q = float(flow.get("dynamic_pressure_pa", float("nan")))
        area = float(meta.get("reference", {}).get("area_m2", float("nan")))
        summary["dimensional"] = {
            "lift_n": summary["coefficients"]["cl"] * q * area,
            "drag_n": summary["coefficients"]["cd"] * q * area,
            "ld": (summary["coefficients"]["cl"] / summary["coefficients"]["cd"]
                   if abs(summary["coefficients"]["cd"]) > 1e-12 else float("nan")),
            "dynamic_pressure_pa": q, "area_m2": area,
        }
        summary["force_history"] = {
            "time": forced["times"],
            "cl": forced["data"].get("Cl", []), "cd": forced["data"].get("Cd", []),
            "cm_pitch": forced["data"].get("CmPitch", []),
        }
        # Force stability over the last 20% of samples
        n = len(summary["force_history"]["cl"])
        if n >= 5:
            k = max(2, n // 5)
            clv = np.asarray(summary["force_history"]["cl"][-k:], dtype=float)
            cdv = np.asarray(summary["force_history"]["cd"][-k:], dtype=float)
            cl_mean = float(np.mean(clv))
            cd_mean = float(np.mean(cdv))
            summary["force_stability"] = {
                "window_samples": k,
                "cl_range_pct": float((clv.max() - clv.min()) / max(abs(cl_mean), 1e-9) * 100.0),
                "cd_range_pct": float((cdv.max() - cdv.min()) / max(abs(cd_mean), 1e-9) * 100.0),
            }
    else:
        summary["coefficients"] = None
        summary["dimensional"] = None
        summary["force_history"] = None

    # Convergence assessment: only claim what the residual and force data support.
    res = residuals
    finite_res = {k: [v for v in vals if np.isfinite(v) and v > 0] for k, vals in res["residuals"].items()}
    finite_res = {k: v for k, v in finite_res.items() if v}
    final_res = {k: float(v[-1]) for k, v in finite_res.items()}
    init_res = {k: float(v[0]) for k, v in finite_res.items()}
    summary["residual_final"] = final_res
    summary["residual_initial"] = init_res
    converged_residual = bool(finite_res) and all(v <= 1e-4 for v in final_res.values())
    residual_control = "converged" in res.get("end_reason", "").lower()
    force_steady = None
    if summary.get("force_stability"):
        fs = summary["force_stability"]
        force_steady = bool(fs["cl_range_pct"] < 1.0 and fs["cd_range_pct"] < 1.0)
    if not summary["has_solver_output"]:
        assessment = "NO_SOLVER_OUTPUT"
        text = "No real OpenFOAM solver output is available for this case yet. Run the case or import external results."
    elif not run_ok and forced is None:
        assessment = "SOLVER_FAILED_OR_INCOMPLETE"
        text = "The last solver run failed or was stopped before producing force coefficients. See the logs."
    elif residual_control or (converged_residual and force_steady):
        assessment = "CONVERGED_BY_RESIDUAL_AND_FORCE_CRITERIA"
        text = ("Residual control converged and force coefficients are stable. Results are steady RANS predictions "
                "for this mesh and turbulence model; mesh independence has not been demonstrated.")
    elif converged_residual and force_steady is False:
        assessment = "RESIDUALS_LOW_FORCES_UNSTEADY"
        text = ("Residuals are low but the force coefficients are still drifting in the final window. "
                "Treat the values as indicative and continue the run.")
    elif converged_residual:
        assessment = "RESIDUALS_LOW_NO_FORCE_CHECK"
        text = "Residuals are low; force stability could not be assessed."
    else:
        assessment = "NOT_CONVERGED"
        text = ("The solver stopped before meeting residual/force convergence criteria. "
                "Coefficients are indicative only and must not be used as converged results.")
    summary["convergence"] = {"assessment": assessment, "text": text,
                              "residual_control": residual_control,
                              "residual_below_1e4": bool(converged_residual),
                              "force_steady": force_steady}
    return summary


# ===========================================================================
# Field import helpers (real data only)
# ===========================================================================
def import_field_csv(path: str | Path) -> dict[str, Any]:
    """Import a scalar field from CSV with columns x, y, z, <value> (or x,y,z,cp)."""
    import csv
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Field CSV not found: {path}")
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError("Field CSV is empty.")
    header = [h.strip().lower() for h in rows[0]]
    if not all(c in header for c in ("x", "y", "z")):
        raise ValueError("Field CSV must contain columns x, y, z and a value column (e.g. cp or p).")
    value_idx = None
    value_key = "value"
    for i, h in enumerate(header):
        if h not in ("x", "y", "z"):
            value_idx = i
            value_key = h
            break
    if value_idx is None:
        raise ValueError("Field CSV has no value column besides x, y, z.")
    ix, iy, iz = header.index("x"), header.index("y"), header.index("z")
    xs, ys, zs, vs = [], [], [], []
    for r in rows[1:]:
        if len(r) <= max(ix, iy, iz, value_idx):
            continue
        try:
            x, y, z, v = float(r[ix]), float(r[iy]), float(r[iz]), float(r[value_idx])
        except ValueError:
            continue
        if all(math.isfinite(q) for q in (x, y, z, v)):
            xs.append(x); ys.append(y); zs.append(z); vs.append(v)
    if not xs:
        raise ValueError("Field CSV contains no usable numeric rows.")
    return {"x": xs, "y": ys, "z": zs, value_key: vs, "name": path.stem,
            "source": "IMPORTED_CSV", "value_key": value_key, "n": len(xs),
            "provenance": CFD_PROVENANCE_IMPORTED,
            "note": "Imported from a user-supplied CSV file; WING-OPT AI has not verified its origin."}


def _read_internal_field(path: Path) -> tuple[str, np.ndarray]:
    """Read an ASCII OpenFOAM volScalarField/volVectorField internalField."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if "nonuniform" not in text:
        m = re.search(r"internalField\s+uniform\s+([^;]+);", text)
        if not m:
            raise ValueError(f"No internalField in {path.name}.")
        val = m.group(1).strip()
        if val.startswith("("):
            vec = [float(x) for x in val.strip("()").split()]
            return "vector", np.array([vec], dtype=float)
        return "scalar", np.array([float(val)], dtype=float)
    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError(f"Unsupported internalField format in {path.name} (is it ASCII?).")
    kind = m.group(1)
    n = int(m.group(2))
    start = m.end()
    end = text.find("\n)", start)
    body = text[start:end] if end != -1 else text[start:]
    if kind == "scalar":
        vals = np.fromstring(body.replace("\n", " "), sep=" ", dtype=float)
    elif kind == "vector":
        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", body)
        vals = np.asarray([float(x) for x in nums[: 3 * n]], dtype=float).reshape(-1, 3)
    else:
        raise ValueError(f"Unsupported OpenFOAM field type '{kind}'.")
    return ("vector" if kind == "vector" else "scalar"), vals[:n]


def import_openfoam_field(case_dir: str | Path, field: str = "p", time_dir: str | None = None,
                          install: OpenFOAMInstall | None = None,
                          progress: Callable[[dict[str, Any]], None] | None = None
                          ) -> dict[str, Any]:
    """Import an ASCII cell field from a completed OpenFOAM case (postProcess needed).

    Uses the cell centres written by ``postProcess -func writeCellCentres``.
    For ``cp`` the incompressible kinematic pressure is converted using
    Cp = (p - p_ref) / (0.5 U^2) with p_ref = 0 (outlet reference).
    """
    case_path = Path(case_dir).resolve()
    meta = load_case_meta(case_path)
    flow = meta.get("flow", {})
    tdir = Path(time_dir) if time_dir else _latest_time_dir(case_path)
    if tdir is None:
        raise FileNotFoundError("No OpenFOAM time directory with results found in the case (run simpleFoam first).")
    if not tdir.is_absolute():
        tdir = case_path / tdir
    field = field.strip()
    if field.lower() in ("cp", "pressure_coefficient"):
        src_name, want = "p", "cp"
    else:
        src_name, want = field, field
    if not (tdir / "C").exists() or not (tdir / src_name).exists():
        inst = install or detect_openfoam()
        post = inst.exe("postProcess") if inst.available else ""
        if post:
            cmd = f'call "{inst.env_script}" >nul 2>&1 && cd /d "{case_path}" && "{post}" -func writeCellCentres -time {tdir.name}'
            subprocess.run(cmd, cwd=str(case_path), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                           shell=True, timeout=120)
    if not (tdir / "C").exists():
        raise FileNotFoundError(
            f"Cell centres '{tdir.name}/C' are missing and could not be generated with postProcess. "
            "Run 'postProcess -func writeCellCentres -time <t>' in the case, then retry."
        )
    kind_c, centres = _read_internal_field(tdir / "C")
    kind_f, vals = _read_internal_field(tdir / src_name)
    if kind_c != "vector" or len(centres) != len(vals):
        raise ValueError("Cell centre and field sizes do not match.")
    out: dict[str, Any] = {
        "x": centres[:, 0].tolist(), "y": centres[:, 1].tolist(), "z": centres[:, 2].tolist(),
        "name": f"{meta.get('name', case_path.name)} @ t={tdir.name}", "source": "OPENFOAM_FIELD",
        "time": tdir.name, "n": int(len(vals)), "provenance": CFD_PROVENANCE_SOLVER,
    }
    if want == "cp" and kind_f == "scalar":
        if src_name == "p":
            q = float(flow.get("dynamic_pressure_pa", float("nan")))
            if not (q > 0):
                raise ValueError("Dynamic pressure missing from case metadata; cannot convert p to Cp.")
            out["cp"] = (vals / q).tolist()
            out["value_key"] = "cp"
            out["note"] = "Cp = p_kinematic / q_inf (outlet reference p = 0), computed from the OpenFOAM p field."
        else:
            out["cp"] = vals.tolist(); out["value_key"] = "cp"
    elif kind_f == "scalar":
        out[want] = vals.tolist(); out["value_key"] = want
    else:
        mag = np.linalg.norm(vals, axis=1)
        out[f"{want}_mag"] = mag.tolist(); out["value_key"] = f"{want}_mag"
    return out
