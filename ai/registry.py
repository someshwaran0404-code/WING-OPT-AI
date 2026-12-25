"""Model registry: persistence of trained AI surrogates and their reports.

Trained models are stored as joblib bundles in ``data/models`` together with
a JSON report (metrics, provenance, training metadata). The JSON report is
what the GUI lists; the joblib bundle is loaded only when predicting.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
DATASETS_DIR = DATA_DIR / "datasets"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

SCHEMA_VERSION = 1
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")


def _ensure_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)


def make_model_id(model_type: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = re.sub(r"[^A-Za-z0-9_]", "_", model_type)[:30]
    candidate = f"{base}_{stamp}"
    n = 1
    while (MODELS_DIR / f"{candidate}.json").exists():
        n += 1
        candidate = f"{base}_{stamp}_{n}"
    return candidate


def _check_id(model_id: str) -> str:
    if not _SAFE_ID.match(model_id or ""):
        raise ValueError(f"Invalid model id: {model_id!r}")
    return model_id


def model_file(model_id: str) -> Path:
    return MODELS_DIR / f"{_check_id(model_id)}.joblib"


def report_file(model_id: str) -> Path:
    return MODELS_DIR / f"{_check_id(model_id)}.json"


def save_model(model_id: str, bundle: dict[str, Any]) -> Path:
    """Persist the joblib bundle and its JSON report."""
    _ensure_dirs()
    model_id = _check_id(model_id)
    report = bundle.get("report", {})
    report = {**report, "model_id": model_id}
    bundle["report"] = report
    joblib.dump(bundle, model_file(model_id), compress=3)
    report_file(model_id).write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return model_file(model_id)


def load_report(model_id: str) -> dict[str, Any]:
    path = report_file(model_id)
    if not path.exists():
        raise FileNotFoundError(f"No trained model '{model_id}' in the registry.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(model_id: str) -> dict[str, Any]:
    """Load the full joblib bundle (estimators + report)."""
    path = model_file(model_id)
    if not path.exists():
        raise FileNotFoundError(f"Model file missing for '{model_id}'.")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "estimators" not in bundle:
        raise ValueError(f"Corrupt model bundle '{model_id}'.")
    return bundle


def list_models() -> list[dict[str, Any]]:
    """List model reports, newest first."""
    if not MODELS_DIR.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(MODELS_DIR.glob("*.json")):
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - skip unreadable/corrupt reports
            continue
        if not isinstance(rep, dict) or "metrics" not in rep:
            continue
        if not (MODELS_DIR / f"{rep.get('model_id', path.stem)}.joblib").exists():
            continue
        out.append(rep)
    out.sort(key=lambda r: str(r.get("trained_at", "")), reverse=True)
    return out


def delete_model(model_id: str) -> bool:
    """Delete a model from the registry. Returns True if anything was removed."""
    removed = False
    for path in (model_file(model_id), report_file(model_id)):
        if path.exists():
            try:
                path.unlink()
                removed = True
            except OSError:
                pass
    return removed


def latest_model_id() -> str | None:
    models = list_models()
    return models[0]["model_id"] if models else None
