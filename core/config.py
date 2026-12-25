"""Application configuration loader.

``config/defaults.json`` is the single human-editable configuration file shipped
with the project.  The loader is intentionally forgiving: missing keys or a
missing/corrupt file fall back to the built-in defaults used by the original
code, so the application always starts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "defaults.json"

BUILTIN_DEFAULTS: dict[str, Any] = {
    "defaults": {
        "aircraft_class": "UAV",
        "airfoil": "NACA 23012",
        "velocity_ms": 20.0,
        "altitude_m": 200.0,
        "aoa_deg": 5.0,
        "analyst": "",
    },
    "preliminary_solver": {
        "cd0_ref": 0.02,
        "oswald_e_ref": 0.85,
        "cl_per_degree": 0.11,
    },
    "ai": {
        "default_model_file": "data/default_model.json",
        "train": {"model_type": "hist_gradient_boosting", "test_size": 0.2, "cv_splits": 4, "random_state": 42},
        "dataset": {"n_designs": 260, "n_conditions": 8, "seed": 42},
    },
    "optimization": {"algorithm": "ga", "objective": "max_ld", "population_size": 32, "generations": 20, "seed": 42},
    "cfd": {
        "end_time": 300,
        "write_interval": 50,
        "cells_per_chord": 24,
        "surface_min_level": 2,
        "surface_max_level": 2,
        "region_level": 1,
        "n_span_sections": 14,
        "n_chord_points": 40,
        "turbulence_intensity": 0.05,
        "turbulent_viscosity_ratio": 10.0,
        "max_runtime_s": 300,
    },
    "storage": {
        "database": "data/wingopt.sqlite3",
        "datasets_dir": "data/datasets",
        "models_dir": "data/models",
        "cfd_dir": "data/cfd",
        "reports_dir": "outputs/reports",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_app_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the merged configuration (built-in defaults + JSON overrides)."""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    cfg: dict[str, Any] = json.loads(json.dumps(BUILTIN_DEFAULTS))  # deep copy
    try:
        if cfg_path.exists():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = _deep_merge(cfg, raw)
    except Exception:  # noqa: BLE001 - config must never block startup
        pass
    return cfg


def get_defaults(path: str | Path | None = None) -> dict[str, Any]:
    """Convenience accessor for the ``defaults`` block."""
    d = load_app_config(path).get("defaults", {})
    return d if isinstance(d, dict) else {}
