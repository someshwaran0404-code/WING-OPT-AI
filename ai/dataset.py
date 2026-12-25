"""Dataset generation, provenance and loading for AI surrogate models.

IMPORTANT PROVENANCE NOTE
-------------------------
The built-in dataset generator does **not** contain wind-tunnel, flight-test
or CFD measurements. It evaluates the preliminary engineering solver
(``aerodynamics.solver.analyze``) over a designed sampling plan of wing
geometries and flight conditions. Every generated dataset therefore carries
``source_type = "SYNTHETIC_FROM_PRELIMINARY_SOLVER"`` and that label is copied
into every trained model report. Models trained on it learn to approximate
the preliminary solver, not reality. A user-supplied CSV dataset is labelled
``"USER_PROVIDED_CSV"`` and the user is responsible for its provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from core.models import AI_FEATURES, AI_TARGETS, WingDesign, FlightCondition
from core.atmosphere import isa_atmosphere
from core.constants import AIRCRAFT_PRESETS
from airfoils.database import builtin_airfoil_names, get_properties
from aerodynamics.solver import analyze
from ai.features import derive_features, validate_feature_table
from ai.registry import DATASETS_DIR

SYNTHETIC_SOURCE = "SYNTHETIC_FROM_PRELIMINARY_SOLVER"
USER_CSV_SOURCE = "USER_PROVIDED_CSV"

# Keep in sync with the ranges validated in core.models / core.constants.
ALL_COLUMNS = AI_FEATURES + AI_TARGETS + [
    "group_id", "source_type", "stalled", "mach_valid", "in_validity",
    "winglet_type", "airfoil", "aircraft_class",
]


@dataclass
class DatasetBundle:
    """DataFrame + provenance metadata."""

    frame: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.meta = dict(self.meta or {})
        self.meta.setdefault("source_type", SYNTHETIC_SOURCE)
        self.meta.setdefault("n_rows", int(len(self.frame)))
        self.meta.setdefault("n_groups", int(self.frame["group_id"].nunique()) if "group_id" in self.frame else 0)
        self.meta.setdefault("features", list(AI_FEATURES))
        self.meta.setdefault("targets", list(AI_TARGETS))
        if "created_at" not in self.meta:
            self.meta["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def valid_frame(self, filter_valid: bool = True) -> pd.DataFrame:
        if not filter_valid or "in_validity" not in self.frame:
            return self.frame
        return self.frame[self.frame["in_validity"].astype(bool)].reset_index(drop=True)


def _airfoil_range() -> list[str]:
    return builtin_airfoil_names()


def _sample_design(rng: np.random.Generator, idx: int, aircraft_class: str | None) -> WingDesign:
    """Sample a geometrically valid wing design for the synthetic sampling plan."""
    names = _airfoil_range()
    airfoil = names[int(rng.integers(0, len(names)))]
    for _ in range(50):
        if aircraft_class in AIRCRAFT_PRESETS:
            span = float(rng.uniform(0.7, 1.3) * AIRCRAFT_PRESETS[aircraft_class]["span_m"])
            cr = float(rng.uniform(0.7, 1.3) * AIRCRAFT_PRESETS[aircraft_class]["root_chord_m"])
            cls = aircraft_class
        else:
            # Log-uniform span over small UAV to transport scale
            span = float(np.exp(rng.uniform(np.log(0.8), np.log(60.0))))
            # target aspect ratio in [4, 14]
            ar_target = float(rng.uniform(4.0, 14.0))
            s_ref = span * span / ar_target
            cr = 2.0 * s_ref / (span * (1.0 + rng.uniform(0.25, 0.95)))
            cls = str(rng.choice(["UAV", "Commercial", "Military"]))
        taper = float(rng.uniform(0.28, 0.95))
        ct = cr * taper
        sweep = float(rng.uniform(-5.0, 40.0)) if cls != "Military" else float(rng.uniform(0.0, 48.0))
        dihedral = float(rng.uniform(-3.0, 8.0))
        twist = float(rng.uniform(-4.0, 2.0))
        wtype = str(rng.choice(["none", "blended", "canted", "raked", "fence"], p=[0.35, 0.25, 0.15, 0.15, 0.10]))
        h = 0.0 if wtype == "none" else float(rng.uniform(0.08, 0.9) * cr)
        if wtype == "fence":
            h = min(h, 0.15 * cr)
        cant = float(rng.uniform(35.0, 80.0))
        toe = float(rng.uniform(-3.0, 3.0))
        wtaper = float(rng.uniform(0.25, 0.7))
        if cls == "UAV":
            mass = float(rng.uniform(1.0, 15.0) * (span / 2.0) ** 2)
        elif cls == "Commercial":
            mass = float(rng.uniform(20000.0, 90000.0) * (span / 35.8) ** 2)
        else:
            mass = float(rng.uniform(4000.0, 20000.0) * (span / 9.5) ** 2)
        try:
            d = WingDesign(
                name=f"Sampled {idx:04d}", aircraft_class=cls, airfoil=airfoil,
                span_m=span, root_chord_m=cr, tip_chord_m=ct, sweep_deg=sweep,
                dihedral_deg=dihedral, twist_deg=twist, winglet_type=wtype,
                winglet_height_m=h, winglet_cant_deg=cant, winglet_toe_deg=toe,
                winglet_sweep_deg=float(rng.uniform(20.0, 55.0)), winglet_taper=wtaper,
                mass_kg=mass, n_sections=21,
            )
        except Exception:  # noqa: BLE001 - resample on bad draw
            continue
        if not d.validation_errors():
            return d
    # Deterministic safe fallback (should be practically unreachable)
    return WingDesign.preset("UAV", name=f"Sampled {idx:04d}")


def _sample_conditions(rng: np.random.Generator, design: WingDesign, n: int) -> list[FlightCondition]:
    """Sample flight conditions around the wing's natural speed regime."""
    atm0 = isa_atmosphere(0.0)
    span = design.span_m
    # Choose a plausible reference speed band from wing loading / scale
    if design.aircraft_class == "UAV":
        v_ref = float(rng.uniform(12.0, 35.0))
        alt_ref = float(rng.uniform(0.0, 3000.0))
    elif design.aircraft_class == "Commercial":
        v_ref = float(rng.uniform(160.0, 250.0))
        alt_ref = float(rng.uniform(6000.0, 12000.0))
    else:
        v_ref = float(rng.uniform(180.0, 320.0))
        alt_ref = float(rng.uniform(5000.0, 12000.0))
    out: list[FlightCondition] = []
    for _ in range(n):
        v = float(np.clip(v_ref * rng.uniform(0.75, 1.15), 8.0, 335.0))
        alt = float(np.clip(alt_ref + rng.uniform(-1500.0, 1500.0), 0.0, 13000.0))
        a = float(rng.uniform(-4.0, 12.0))
        out.append(FlightCondition(v, alt, a))
    del atm0, span
    return out


def generate_dataset(n_designs: int = 80, n_conditions: int = 8, seed: int = 42,
                     aircraft_class: str | None = None,
                     progress: Callable[[int, int, str], None] | None = None) -> DatasetBundle:
    """Generate a synthetic dataset by evaluating the preliminary solver.

    Sampling plan
    -------------
    * Each *design* (geometry + airfoil) forms one ``group_id``.
    * ``n_conditions`` flight conditions (velocity / altitude / AoA) are
      evaluated per design.
    * ``in_validity`` marks attached-flow subcritical points; models are
      trained on those rows by default.
    """
    n_designs = max(4, int(n_designs))
    n_conditions = max(2, int(n_conditions))
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []
    design_records: list[dict[str, Any]] = []
    total = n_designs * n_conditions
    done = 0
    for i in range(n_designs):
        design = _sample_design(rng, i, aircraft_class)
        gid = f"D{i:04d}"
        design_records.append({"group_id": gid, **design.to_dict()})
        for j, fc in enumerate(_sample_conditions(rng, design, n_conditions)):
            try:
                feats = derive_features(design, fc)
                res = analyze(design, fc)
            except Exception:  # noqa: BLE001 - skip invalid sample
                done += 1
                continue
            in_valid = (not res.stalled) and res.mach <= 0.85 and res.cl > 0.02
            rows.append({
                "group_id": gid,
                **feats,
                "cl": float(res.cl), "cd": float(res.cd), "ld": float(res.cl_cd),
                "stalled": bool(res.stalled), "mach_valid": bool(res.mach <= 0.85),
                "in_validity": bool(in_valid), "winglet_type": design.winglet_type,
                "airfoil": design.airfoil, "aircraft_class": design.aircraft_class,
                "source_type": SYNTHETIC_SOURCE, "_design_index": i, "_cond_index": j,
            })
            done += 1
        if progress:
            progress(done, total, f"Evaluated design {i + 1}/{n_designs}")
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("Dataset generation produced no valid samples.")
    meta = {
        "name": f"prelim_{n_designs}x{n_conditions}_seed{seed}",
        "source_type": SYNTHETIC_SOURCE,
        "description": (
            "Synthetic dataset produced by evaluating the WING-OPT AI preliminary "
            "engineering solver over a designed geometry/condition sampling plan. "
            "NOT wind-tunnel, flight-test or CFD data. Learned models approximate "
            "the preliminary solver only."
        ),
        "seed": int(seed),
        "n_designs": n_designs,
        "n_conditions": n_conditions,
        "aircraft_class_filter": aircraft_class,
        "sample_plan": "random design sampling + n_conditions operating points per design",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "valid_rows": int(frame["in_validity"].sum()),
        "stalled_rows": int(frame["stalled"].sum()),
        "designs": design_records,
    }
    return DatasetBundle(frame, meta)


def save_dataset(bundle: DatasetBundle, name: str | None = None) -> tuple[Path, Path]:
    """Save dataset CSV + metadata JSON into data/datasets."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    base = (name or bundle.meta.get("name") or "dataset").replace(" ", "_")
    base = "".join(c for c in base if c.isalnum() or c in "_-.")[:60] or "dataset"
    csv_path = DATASETS_DIR / f"{base}.csv"
    meta_path = DATASETS_DIR / f"{base}.meta.json"
    bundle.frame.to_csv(csv_path, index=False)
    import json
    bundle.meta["n_rows"] = int(len(bundle.frame))
    meta_path.write_text(json.dumps(bundle.meta, indent=2, default=float), encoding="utf-8")
    return csv_path, meta_path


def load_external_csv(path: str | Path, group_column: str | None = None) -> DatasetBundle:
    """Load a user-provided dataset CSV with the required feature/target columns.

    The dataset is labelled ``USER_PROVIDED_CSV``. No claims are made about its
    origin; the user is responsible for the data's provenance.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    # Case-insensitive column harmonisation
    rename = {}
    lower = {c.lower(): c for c in df.columns}
    for wanted in AI_FEATURES + AI_TARGETS:
        if wanted not in df.columns and wanted.lower() in lower:
            rename[lower[wanted.lower()]] = wanted
    df = df.rename(columns=rename)
    problems = validate_feature_table(list(df.columns))
    if problems:
        raise ValueError("Dataset CSV is missing required columns: " + "; ".join(problems))
    for col in AI_FEATURES + AI_TARGETS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=AI_FEATURES + AI_TARGETS).reset_index(drop=True)
    dropped = before - len(df)
    if df.empty:
        raise ValueError("Dataset CSV has no rows with complete numeric features and targets.")
    # Group assignment: explicit column, else infer from geometry columns, else row-unique
    gcol = group_column or ("group_id" if "group_id" in df.columns else ("design_id" if "design_id" in df.columns else None))
    if gcol:
        df["group_id"] = df[gcol].astype(str)
    else:
        geo_cols = ["aspect_ratio", "taper_ratio", "thickness_ratio", "camber_ratio", "sweep_deg", "twist_deg"]
        df["group_id"] = df[geo_cols].round(4).astype(str).agg("|".join, axis=1)
    df["source_type"] = USER_CSV_SOURCE
    df["stalled"] = df.get("stalled", False)
    if "mach_valid" not in df:
        df["mach_valid"] = df["mach"] <= 0.85
    df["in_validity"] = True
    meta = {
        "name": path.stem,
        "source_type": USER_CSV_SOURCE,
        "description": (
            f"User-provided dataset loaded from '{path.name}'. Provenance is not "
            "verified by WING-OPT AI; all reported metrics depend entirely on this data."
        ),
        "source_file": str(path),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dropped_incomplete_rows": int(dropped),
        "n_rows": int(len(df)),
        "n_groups": int(df["group_id"].nunique()),
    }
    return DatasetBundle(df, meta)


def list_saved_datasets() -> list[Path]:
    if not DATASETS_DIR.exists():
        return []
    return sorted(DATASETS_DIR.glob("*.csv"))
