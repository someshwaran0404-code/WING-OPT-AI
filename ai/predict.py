"""Surrogate AI prediction engine.

Loads a trained model bundle from the registry and predicts CL, CD and L/D for
a wing design and flight condition. Predictions come with an approximate
uncertainty band derived from the held-out RMSE of the training report, and
with extrapolation warnings when inputs lie outside the training ranges.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from core.models import AI_FEATURES, AI_TARGETS, WingDesign, FlightCondition
from ai.features import derive_features, features_to_vector, FeatureError
from ai import registry


@dataclass
class PredictionResult:
    model_id: str
    model_type: str
    model_label: str
    trained_at: str
    dataset_source: str
    features: dict[str, float]
    cl: float
    cd: float
    ld: float
    band: dict[str, dict[str, float]]       # target -> {lower, upper, rmse}
    extrapolation_warnings: list[str]
    provenance: str = "ML_SURROGATE_PREDICTION"
    note: str = (
        "Statistical surrogate prediction. Check the model report for held-out R^2/MAE/RMSE "
        "and dataset provenance; not a substitute for analysis, wind tunnel or validated CFD."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def warnings(self) -> list[str]:
        return list(self.extrapolation_warnings)


class PredictionEngine:
    """Thin wrapper around one trained bundle."""

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or registry.latest_model_id()
        if not self.model_id:
            raise FileNotFoundError(
                "No trained AI model is available. Open the AI Prediction workspace and train a model first."
            )
        self.bundle = registry.load_model(self.model_id)
        self.report: dict[str, Any] = self.bundle.get("report", {})
        self.features: list[str] = list(self.bundle.get("features", AI_FEATURES))
        self.targets: list[str] = list(self.bundle.get("targets", AI_TARGETS))
        self.estimators: dict[str, Any] = self.bundle["estimators"]
        if self.features != list(AI_FEATURES) or any(t not in self.estimators for t in AI_TARGETS):
            raise ValueError(
                f"Model '{self.model_id}' was trained with an incompatible feature/target schema; retrain it."
            )

    # ------------------------------------------------------------------ input
    def _check_extrapolation(self, features: dict[str, float]) -> list[str]:
        out: list[str] = []
        ranges = self.report.get("feature_ranges", {})
        for name in self.features:
            r = ranges.get(name)
            if not r:
                continue
            v = float(features[name])
            lo, hi = float(r.get("p05", r["min"])), float(r.get("p95", r["max"]))
            if v < float(r["min"]) or v > float(r["max"]):
                out.append(
                    f"'{name}' = {v:.4g} is outside the training range [{float(r['min']):.4g}, {float(r['max']):.4g}]: "
                    "extrapolation, prediction is unreliable."
                )
            elif v < lo or v > hi:
                out.append(
                    f"'{name}' = {v:.4g} lies in the outer 5% tail of the training data; treat the prediction with caution."
                )
        return out

    def predict_features(self, features: dict[str, float]) -> dict[str, Any]:
        x = features_to_vector(features, self.features).reshape(1, -1)
        values: dict[str, float] = {}
        band: dict[str, dict[str, float]] = {}
        metrics = self.report.get("metrics", {})
        for target in self.targets:
            pred = float(np.asarray(self.estimators[target].predict(x), dtype=float).ravel()[0])
            values[target] = pred
            rmse = float(metrics.get(target, {}).get("rmse", float("nan")))
            if np.isfinite(rmse):
                band[target] = {"rmse": rmse, "lower": pred - 1.96 * rmse, "upper": pred + 1.96 * rmse}
            else:
                band[target] = {"rmse": float("nan"), "lower": float("nan"), "upper": float("nan")}
        return {"values": values, "band": band, "extrapolation": self._check_extrapolation(features)}

    def predict(self, design: WingDesign, flight: FlightCondition) -> PredictionResult:
        features = derive_features(design, flight)
        res = self.predict_features(features)
        vals = res["values"]
        return PredictionResult(
            model_id=self.model_id,
            model_type=str(self.report.get("model_type", "")),
            model_label=str(self.report.get("model_label", self.report.get("model_type", ""))),
            trained_at=str(self.report.get("trained_at", "")),
            dataset_source=str(self.report.get("dataset", {}).get("source_type", "UNKNOWN")),
            features=features,
            cl=float(vals["cl"]), cd=float(vals["cd"]), ld=float(vals["ld"]),
            band=res["band"], extrapolation_warnings=res["extrapolation"],
        )


def compare_with_solver(design: WingDesign, flight: FlightCondition,
                        model_id: str | None = None) -> dict[str, Any]:
    """Predict with the surrogate and compare against the preliminary solver."""
    from aerodynamics.solver import analyze

    engine = PredictionEngine(model_id)
    pred = engine.predict(design, flight)
    ref = analyze(design, flight)
    ref_vals = {"cl": ref.cl, "cd": ref.cd, "ld": ref.cl_cd}
    pred_vals = {"cl": pred.cl, "cd": pred.cd, "ld": pred.ld}
    diff = {}
    for k in ("cl", "cd", "ld"):
        ref_abs = abs(ref_vals[k]) if abs(ref_vals[k]) > 1e-12 else 1e-12
        diff[k] = {
            "solver": float(ref_vals[k]), "ai": float(pred_vals[k]),
            "abs_diff": float(pred_vals[k] - ref_vals[k]),
            "rel_diff_pct": float(100.0 * (pred_vals[k] - ref_vals[k]) / ref_abs),
        }
    return {"prediction": pred.to_dict(), "comparison": diff, "solver_warnings": list(ref.warning_list)}
