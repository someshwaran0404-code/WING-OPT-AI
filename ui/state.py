"""Shared application state for WING-OPT AI.

``AppState`` is a QObject that owns the current project, wing design, flight
condition and the latest analysis outputs.  Pages subscribe to its signals and
call its methods; it never performs long-running work on the GUI thread except
the fast reduced-order aerodynamic sweep (a few seconds at most).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from core.constants import AIRCRAFT_PRESETS
from core.models import FlightCondition, WingDesign, ValidationError
from database.db import ProjectStore

PRESET_LABELS = {k: str(v.get("label", k)) for k, v in AIRCRAFT_PRESETS.items()}


def _clean(v: Any) -> Any:
    """Make an object JSON-safe for persistence in project data."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, np.floating):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "to_dict"):
        return _clean(v.to_dict())
    return str(v)


@dataclass
class AeroBundle:
    """Everything produced by one preliminary aerodynamic analysis pass."""

    result: Any
    alpha_results: list[Any] = field(default_factory=list)
    velocity_results: list[tuple[float, Any]] = field(default_factory=list)
    spanwise: dict[str, Any] = field(default_factory=dict)
    winglet_rows: list[dict[str, Any]] = field(default_factory=list)
    airfoil_shape: Any = None
    panel: Any = None
    computed_at: str = ""
    design_snapshot: dict[str, Any] = field(default_factory=dict)
    flight_snapshot: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "computed_at": self.computed_at,
            "result": self.result.to_dict() if self.result is not None else None,
            "winglet_rows": self.winglet_rows,
            "panel": (self.panel.to_dict() if hasattr(self.panel, "to_dict")
                      else {k: getattr(self.panel, k) for k in ("cl", "cd_inviscid", "cm_quarter", "alpha_deg")}
                      if self.panel is not None else None),
            "design": self.design_snapshot,
            "flight": self.flight_snapshot,
        }


class AppState(QObject):
    # signals
    status = Signal(str)
    project_changed = Signal()
    project_list_changed = Signal()
    design_changed = Signal()
    flight_changed = Signal()
    aero_changed = Signal()
    ai_changed = Signal()
    optimization_changed = Signal()
    cfd_changed = Signal()
    report_changed = Signal()
    dirty_changed = Signal(bool)

    def __init__(self, store: ProjectStore | None = None) -> None:
        super().__init__()
        self.store = store or ProjectStore()
        self.project_id: int | None = None
        self.project_name: str = ""
        self.project_description: str = ""
        self.analyst: str = ""
        self.dirty: bool = False

        # Core inputs (configured default preset, UAV unless config says otherwise)
        from core.config import get_defaults

        _cfg = get_defaults()
        _cls = str(_cfg.get("aircraft_class", "UAV"))
        if _cls not in AIRCRAFT_PRESETS:
            _cls = "UAV"
        self.design: WingDesign = WingDesign.preset(_cls)
        self.flight: FlightCondition = FlightCondition(float(_cfg.get("velocity_ms", 20.0)),
                                                       float(_cfg.get("altitude_m", 200.0)),
                                                       float(_cfg.get("aoa_deg", 5.0)))
        self.analyst = str(_cfg.get("analyst", "") or "")

        # Analysis outputs
        self.aero: AeroBundle | None = None
        self.ai_model_id: str | None = self._default_model_id()
        self.ai_report: dict[str, Any] | None = self._load_report_safe(self.ai_model_id)
        self.ai_prediction: dict[str, Any] | None = None
        self.ai_comparison: dict[str, Any] | None = None
        self.optimization: dict[str, Any] | None = None
        self.cfd_case_dir: str | None = None
        self.cfd_summary: dict[str, Any] | None = None
        self.cfd_field: dict[str, Any] | None = None
        self.last_report: dict[str, Any] | None = None
        self.last_report_files: dict[str, str] | None = None

    # ------------------------------------------------------------------
    # Default model helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _default_model_id() -> str | None:
        try:
            from ai import registry
            pointer = registry.DATA_DIR / "default_model.json"
            if not pointer.exists():
                return None
            mid = str(json.loads(pointer.read_text(encoding="utf-8")).get("model_id", "") or "")
            if mid and (registry.MODELS_DIR / f"{mid}.joblib").exists() and (registry.MODELS_DIR / f"{mid}.json").exists():
                return mid
        except Exception:  # noqa: BLE001
            pass
        return None

    @staticmethod
    def _load_report_safe(model_id: str | None) -> dict[str, Any] | None:
        if not model_id:
            return None
        try:
            from ai import registry
            return registry.load_report(model_id)
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # Status / dirty
    # ------------------------------------------------------------------
    def set_status(self, text: str) -> None:
        self.status.emit(text)

    def set_dirty(self, value: bool = True) -> None:
        if self.dirty != value:
            self.dirty = value
            self.dirty_changed.emit(value)

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def list_projects(self) -> list[dict[str, Any]]:
        return self.store.list_projects()

    def new_project(self, name: str, description: str = "") -> int:
        pid = self.store.create_project(name, description)
        self.open_project(pid)
        self.project_list_changed.emit()
        return pid

    def open_project(self, project_id: int) -> bool:
        rec = self.store.get_project(project_id)
        if rec is None:
            return False
        data = rec.get("data") or {}
        # Restore custom airfoils first so design references resolve.
        try:
            from airfoils import database as afdb  # local import avoids cycles
            afdb.load_custom_airfoil_payload(data.get("custom_airfoils"))
        except Exception:  # noqa: BLE001
            pass
        self.project_id = int(rec["id"])
        self.project_name = rec["name"]
        self.project_description = rec.get("description", "")
        self.analyst = str(data.get("analyst", ""))
        try:
            if data.get("design"):
                self.design = WingDesign.from_dict(data["design"])
            else:
                self.design = WingDesign.preset("UAV")
        except Exception:  # noqa: BLE001
            self.design = WingDesign.preset("UAV")
        try:
            if data.get("flight"):
                self.flight = FlightCondition.from_dict(data["flight"])
            else:
                self.flight = FlightCondition(20.0, 200.0, 5.0)
        except Exception:  # noqa: BLE001
            self.flight = FlightCondition(20.0, 200.0, 5.0)
        self.aero = None
        self.ai_model_id = data.get("ai_model_id") or self._default_model_id()
        self.ai_report = data.get("ai_report") or self._load_report_safe(self.ai_model_id)
        self.ai_prediction = None
        self.ai_comparison = None
        self.optimization = data.get("optimization")
        self.cfd_case_dir = data.get("cfd_case_dir")
        self.cfd_summary = data.get("cfd_summary")
        self.cfd_field = None
        self.last_report = None
        self.last_report_files = None
        # Restore preliminary aerodynamic results by recomputing them quietly for the
        # saved design/flight when the project had a stored aero summary (fast, < 1 s).
        if data.get("results"):
            try:
                self.compute_aero()
            except Exception:  # noqa: BLE001
                self.aero = None
        self.set_dirty(False)
        self.project_changed.emit()
        self.design_changed.emit()
        self.flight_changed.emit()
        self.aero_changed.emit()
        self.ai_changed.emit()
        self.optimization_changed.emit()
        self.cfd_changed.emit()
        self.report_changed.emit()
        self.set_status(f"Opened project '{self.project_name}'.")
        return True

    def save_project(self, *, quiet: bool = False) -> bool:
        """Persist the current state into the project row (creates one if none)."""
        if self.project_id is None:
            base = self.project_name or self.design.name or "Untitled project"
            if not base.strip():
                base = "Untitled project"
            self.project_id = self.store.create_project(base, self.project_description or "Created automatically")
            self.project_name = base
            self.project_list_changed.emit()
        payload = {
            "design": self.design.to_dict(),
            "flight": self.flight.to_dict(),
            "results": self.aero.summary_dict() if self.aero else None,
            "analyst": self.analyst,
            "ai_model_id": self.ai_model_id,
            "ai_report": _clean(self.ai_report) if self.ai_report else None,
            "optimization": _clean(self.optimization) if self.optimization else None,
            "cfd_case_dir": self.cfd_case_dir,
            "cfd_summary": _clean(self.cfd_summary) if self.cfd_summary else None,
        }
        try:
            from airfoils import database as afdb
            payload["custom_airfoils"] = afdb.custom_airfoil_payload()
        except Exception:  # noqa: BLE001
            pass
        ok = self.store.update_project(self.project_id, data=payload)
        if ok:
            self.set_dirty(False)
            if not quiet:
                self.set_status(f"Project '{self.project_name}' saved to {self.store.db_path.name}.")
        return ok

    def rename_project(self, name: str, description: str | None = None) -> None:
        name = name.strip()
        if not name:
            return
        self.project_name = name
        if description is not None:
            self.project_description = description
        if self.project_id is not None:
            self.store.update_project(self.project_id, name=name, description=self.project_description)
            self.project_list_changed.emit()

    def delete_project(self, project_id: int) -> bool:
        ok = self.store.delete_project(project_id)
        if ok and project_id == self.project_id:
            self.project_id = None
            self.project_name = ""
        if ok:
            self.project_list_changed.emit()
        return ok

    # ------------------------------------------------------------------
    # Design & flight
    # ------------------------------------------------------------------
    def set_design(self, design: WingDesign, *, mark_dirty: bool = True) -> None:
        self.design = design
        if mark_dirty:
            self.set_dirty(True)
        self.design_changed.emit()

    def apply_preset(self, aircraft_class: str, *, keep_flight: bool = False) -> WingDesign:
        d = WingDesign.preset(aircraft_class)
        self.design = d
        if not keep_flight:
            p = AIRCRAFT_PRESETS.get(aircraft_class, {})
            self.flight = FlightCondition(float(p.get("velocity_ms", 20.0)),
                                          float(p.get("altitude_m", 0.0)),
                                          float(p.get("aoa_deg", 3.0)))
        self.set_dirty(True)
        self.design_changed.emit()
        self.flight_changed.emit()
        self.aero = None
        self.aero_changed.emit()
        self.set_status(f"Loaded preset: {PRESET_LABELS.get(aircraft_class, aircraft_class)}.")
        return d

    def set_flight(self, flight: FlightCondition, *, mark_dirty: bool = True) -> None:
        self.flight = flight
        if mark_dirty:
            self.set_dirty(True)
        self.flight_changed.emit()

    def invalidate_aero(self) -> None:
        if self.aero is not None:
            self.aero = None
            self.aero_changed.emit()

    # ------------------------------------------------------------------
    # Preliminary aerodynamics
    # ------------------------------------------------------------------
    def compute_aero(self) -> AeroBundle:
        """Run the preliminary analysis package (reduced-order model only)."""
        from aerodynamics.solver import analyze, alpha_sweep, velocity_sweep, schrenk_spanwise_loading
        from airfoils.database import get_shape
        from airfoils.panel import solve_for_cl

        design = self.design
        flight = self.flight
        self.set_status("Running preliminary aerodynamic analysis ...")
        result = analyze(design, flight)
        al = alpha_sweep(design, flight, n=41)
        ve = velocity_sweep(design, flight, n=31)
        sp = schrenk_spanwise_loading(design, result.cl, n=81)

        # Winglet trade study at the same flight condition
        base_design = design.clone(winglet_type="none", winglet_height_m=0.0)
        base_res = analyze(base_design, flight)
        rows: list[dict[str, Any]] = []
        height = float(design.winglet_height_m) if design.winglet_height_m > 0 else 0.12
        for config in ("none", "blended", "canted", "raked", "fence"):
            if config == "none":
                dd = design.clone(winglet_type="none", winglet_height_m=0.0)
            else:
                h = 0.05 if config == "fence" else height
                dd = design.clone(winglet_type=config, winglet_height_m=float(h))
            rr = analyze(dd, flight)
            we = rr.winglet_estimate or {}
            rows.append({
                "label": config,
                "ld": float(rr.cl_cd),
                "cl": float(rr.cl),
                "cd": float(rr.cd),
                "cdi": float(rr.cdi),
                "net_ld_change_pct": float((rr.cl_cd / max(base_res.cl_cd, 1e-9) - 1.0) * 100.0) if config != "none" else 0.0,
                "cdi_reduction_pct": float(we.get("cdi_reduction_pct", 0.0) or 0.0) if config != "none" else 0.0,
                "provenance": we.get("provenance", "SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD") if config != "none" else "PRELIMINARY_ENGINEERING_ESTIMATE",
            })

        shape = None
        panel = None
        try:
            shape = get_shape(design.airfoil, n_points=120)
            panel = solve_for_cl(shape, float(result.cl), alpha_guess_deg=float(flight.aoa_deg))
        except Exception:  # noqa: BLE001 - airfoil panel is optional diagnostics
            panel = None

        bundle = AeroBundle(
            result=result, alpha_results=al, velocity_results=ve, spanwise=sp, winglet_rows=rows,
            airfoil_shape=shape, panel=panel,
            computed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            design_snapshot=design.to_dict(), flight_snapshot=flight.to_dict(),
        )
        self.aero = bundle
        self.set_dirty(True)
        self.aero_changed.emit()
        self.set_status(
            f"Preliminary analysis complete: CL = {result.cl:.3f}, CD = {result.cd:.4f}, "
            f"L/D = {result.cl_cd:.2f} (estimates, not CFD)."
        )
        return bundle

    # ------------------------------------------------------------------
    # AI prediction helpers
    # ------------------------------------------------------------------
    def set_ai_result(self, model_id: str, report: dict[str, Any] | None = None,
                      prediction: dict[str, Any] | None = None, comparison: dict[str, Any] | None = None) -> None:
        self.ai_model_id = model_id
        self.ai_report = report
        if prediction is not None:
            self.ai_prediction = prediction
        if comparison is not None:
            self.ai_comparison = comparison
        self.set_dirty(True)
        self.ai_changed.emit()

    def run_ai_prediction(self) -> dict[str, Any]:
        """Predict the current design/flight with the selected model and compare to the solver."""
        from ai.predict import compare_with_solver
        from ai import registry

        if not self.ai_model_id:
            raise RuntimeError("No AI model selected. Train or load a model first.")
        out = compare_with_solver(self.design, self.flight, self.ai_model_id)
        self.ai_prediction = out["prediction"]
        self.ai_comparison = out["comparison"]
        if self.ai_report is None:
            self.ai_report = registry.load_report(self.ai_model_id)
        self.set_dirty(True)
        self.ai_changed.emit()
        return out

    # ------------------------------------------------------------------
    # Optimisation / CFD / report notifications
    # ------------------------------------------------------------------
    def set_optimization(self, output: dict[str, Any] | None) -> None:
        self.optimization = _clean(output) if output else None
        self.set_dirty(True)
        self.optimization_changed.emit()

    def set_cfd(self, case_dir: str | None = None, summary: dict[str, Any] | None = None,
                field: dict[str, Any] | None = None) -> None:
        if case_dir is not None:
            self.cfd_case_dir = case_dir
        if summary is not None:
            self.cfd_summary = _clean(summary)
        if field is not None:
            self.cfd_field = field
        self.set_dirty(True)
        self.cfd_changed.emit()

    def set_report(self, report: dict[str, Any] | None, files: dict[str, str] | None = None) -> None:
        self.last_report = report
        self.last_report_files = files
        self.report_changed.emit()

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def current_design_label(self) -> str:
        return f"{self.design.name} ({self.design.aircraft_class})"

    def flight_label(self) -> str:
        return f"V={self.flight.velocity_ms:.1f} m/s, h={self.flight.altitude_m:.0f} m, AoA={self.flight.aoa_deg:.1f} deg"
