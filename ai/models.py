"""Training and evaluation of AI surrogate models for WING-OPT AI.

Design principles
-----------------
* **No train/test leakage**: rows are grouped by wing design family
  (``group_id``). The held-out test set contains *entire design families*
  never seen during training (``GroupShuffleSplit``), and cross-validation
  uses ``GroupKFold`` over the same groups.
* **Honest metrics**: R^2, MAE and RMSE are reported per target on the
  held-out designs; no metric is computed on training data.
* **Provenance**: the report records the dataset source (synthetic from the
  preliminary solver vs. user-provided CSV) and a warning is attached to
  models trained on synthetic data.
* **Optional dependencies**: XGBoost is used when importable; otherwise the
  model type is listed as unavailable with a clear reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.models import AI_FEATURES, AI_TARGETS
from ai.dataset import DatasetBundle, SYNTHETIC_SOURCE, USER_CSV_SOURCE
from ai import registry

MODEL_LABELS = {
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "gradient_boosting": "Gradient Boosting",
    "hist_gradient_boosting": "Histogram Gradient Boosting",
    "xgboost": "XGBoost (CPU hist)",
    "mlp": "Neural Network (MLP)",
}
MODEL_NOTES = {
    "random_forest": "Bagged decision trees; robust baseline, handles unscaled features.",
    "extra_trees": "Randomised trees; faster variance reduction, good for small tabular sets.",
    "gradient_boosting": "Sequential shallow trees; smooth on small to medium datasets.",
    "hist_gradient_boosting": "Histogram-binned boosting; fast on CPU and larger tables.",
    "xgboost": "Gradient-boosted trees via optional XGBoost package (CPU hist).",
    "mlp": "Feed-forward neural network with standard-scaled inputs; CPU only.",
}


def model_unavailable_reason(model_type: str) -> str | None:
    """Return a human-readable reason if a model type cannot be used."""
    if model_type not in MODEL_LABELS:
        return f"Unknown model type '{model_type}'."
    if model_type == "xgboost":
        try:
            import xgboost  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return f"xgboost is not importable ({exc.__class__.__name__}). Install it with 'pip install xgboost'."
    return None


def available_model_types() -> list[str]:
    return [m for m in MODEL_LABELS if model_unavailable_reason(m) is None]


def unavailable_model_types() -> dict[str, str]:
    return {m: r for m in MODEL_LABELS if (r := model_unavailable_reason(m)) is not None}


@dataclass
class TrainConfig:
    model_type: str = "random_forest"
    test_size: float = 0.20
    cv_splits: int = 4
    random_state: int = 42
    filter_valid: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    save: bool = True
    model_id: str | None = None


def default_params(model_type: str, random_state: int = 42) -> dict[str, Any]:
    """Default hyperparameters (also documented in each model report)."""
    n_jobs = -1
    if model_type == "random_forest":
        return dict(n_estimators=220, max_depth=None, min_samples_leaf=1, max_features=1.0,
                    n_jobs=n_jobs, random_state=random_state)
    if model_type == "extra_trees":
        return dict(n_estimators=260, max_depth=None, min_samples_leaf=1, max_features=1.0,
                    n_jobs=n_jobs, random_state=random_state)
    if model_type == "gradient_boosting":
        return dict(n_estimators=240, learning_rate=0.05, max_depth=3, subsample=0.9,
                    min_samples_leaf=2, random_state=random_state)
    if model_type == "hist_gradient_boosting":
        return dict(max_iter=260, learning_rate=0.07, max_leaf_nodes=31, min_samples_leaf=10,
                    l2_regularization=0.1, early_stopping=False, random_state=random_state)
    if model_type == "xgboost":
        return dict(n_estimators=320, learning_rate=0.06, max_depth=5, subsample=0.9,
                    colsample_bytree=0.9, reg_lambda=1.0, tree_method="hist",
                    n_jobs=n_jobs, random_state=random_state, verbosity=0)
    if model_type == "mlp":
        return dict(hidden_layer_sizes=(80, 48), activation="relu", solver="adam",
                    alpha=1e-3, learning_rate_init=3e-3, max_iter=700, tol=1e-4,
                    n_iter_no_change=25, early_stopping=False, random_state=random_state)
    raise ValueError(f"Unknown model type '{model_type}'.")


def build_estimator(model_type: str, random_state: int = 42, params: dict[str, Any] | None = None):
    """Create a fresh (unfitted) estimator for one target."""
    reason = model_unavailable_reason(model_type)
    if reason:
        raise RuntimeError(reason)
    hp = default_params(model_type, random_state)
    if params:
        for k, v in params.items():
            if k not in hp:
                raise ValueError(f"Unknown hyperparameter '{k}' for {model_type}. Allowed: {sorted(hp)}")
            hp[k] = v
    if model_type == "mlp":
        from sklearn.compose import TransformedTargetRegressor
        hp = dict(hp)
        hidden = tuple(int(h) for h in hp.pop("hidden_layer_sizes"))
        mlp = MLPRegressor(hidden_layer_sizes=hidden, **hp)
        # Scaling the target with StandardScaler inside the pipeline is fitted on
        # the training fold only, so it cannot leak test information.
        target_scaled = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
        return Pipeline([("features", StandardScaler()), ("model", target_scaled)])
    if model_type == "random_forest":
        return RandomForestRegressor(**hp)
    if model_type == "extra_trees":
        return ExtraTreesRegressor(**hp)
    if model_type == "gradient_boosting":
        return GradientBoostingRegressor(**hp)
    if model_type == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**hp)
    if model_type == "xgboost":
        from xgboost import XGBRegressor  # local import: optional dependency
        return XGBRegressor(**hp)
    raise ValueError(f"Unknown model type '{model_type}'.")


def _final_estimator(est):
    """Return the underlying estimator that exposes feature_importances_ (if any)."""
    from sklearn.compose import TransformedTargetRegressor
    if isinstance(est, Pipeline):
        est = est.named_steps["model"]
    if isinstance(est, TransformedTargetRegressor):
        est = est.regressor_
    return est


def _metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "n": int(len(y_true)),
    }


def _feature_importance(est, X_test: np.ndarray, y_test: np.ndarray, feature_names: list[str],
                        random_state: int, model_type: str) -> dict[str, float] | None:
    final = _final_estimator(est)
    if hasattr(final, "feature_importances_"):
        imp = np.asarray(final.feature_importances_, dtype=float)
        if imp.shape == (len(feature_names),) and np.all(np.isfinite(imp)):
            return {n: float(v) for n, v in zip(feature_names, imp)}
    # Fallback for estimators without native tree importances (e.g. MLP, and
    # HistGradientBoosting on newer scikit-learn releases): permutation
    # importance measured on the held-out partition only (no train leakage).
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = permutation_importance(est, X_test, y_test, n_repeats=3,
                                       random_state=random_state, scoring="neg_mean_absolute_error")
        imp = np.maximum(r.importances_mean, 0.0)
        total = float(imp.sum())
        if total > 0:
            imp = imp / total
        if imp.shape == (len(feature_names),) and np.all(np.isfinite(imp)):
            return {n: float(v) for n, v in zip(feature_names, imp)}
    except Exception:  # noqa: BLE001
        pass
    return None


def train_model(dataset: DatasetBundle, config: TrainConfig | None = None,
                progress: Callable[[str], None] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train surrogate models (one estimator per target) and evaluate them.

    Returns ``(bundle, report)``. If ``config.save`` is true the bundle is
    persisted through the registry.
    """
    cfg = config or TrainConfig()
    reason = model_unavailable_reason(cfg.model_type)
    if reason:
        raise RuntimeError(reason)

    t_start = time.perf_counter()
    frame = dataset.valid_frame(cfg.filter_valid).copy()
    feature_names = list(AI_FEATURES)
    target_names = list(AI_TARGETS)
    for col in feature_names + target_names:
        if col not in frame.columns:
            raise ValueError(f"Dataset is missing required column '{col}'.")
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_names + target_names)
    frame = frame.reset_index(drop=True)
    n_filtered = int(len(dataset.frame) - len(frame))
    if len(frame) < 20:
        raise ValueError(
            f"Not enough usable rows to train ({len(frame)} rows after filtering). "
            "Generate a larger dataset or check the CSV columns/validity."
        )
    if "group_id" not in frame.columns:
        frame["group_id"] = np.arange(len(frame)).astype(str)
    groups = frame["group_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError(
            "At least two design groups are required for a leakage-free grouped split; "
            "found only one group_id."
        )

    X = frame[feature_names].to_numpy(dtype=float)
    n = len(frame)
    gss = GroupShuffleSplit(n_splits=1, test_size=float(cfg.test_size), random_state=int(cfg.random_state))
    train_idx, test_idx = next(gss.split(X, groups=groups))
    if len(test_idx) < 2 or len(train_idx) < 5:
        raise ValueError("Grouped train/test split produced too few rows; increase dataset size or test_size.")
    X_train, X_test = X[train_idx], X[test_idx]
    groups_train = groups[train_idx]
    groups_test = groups[test_idx]

    # Grouped cross-validation on the training partition only.
    n_train_groups = int(len(np.unique(groups_train)))
    cv_splits = min(int(cfg.cv_splits), n_train_groups)
    cv_usable = cv_splits >= 2

    estimators: dict[str, Any] = {}
    metrics: dict[str, dict[str, float]] = {}
    cv_metrics: dict[str, dict[str, float]] = {}
    importance: dict[str, dict[str, float]] = {}
    hp_used: dict[str, Any] = {}
    test_predictions: dict[str, dict[str, list[float]]] = {}

    for ti, target in enumerate(target_names):
        if progress:
            progress(f"Training {MODEL_LABELS[cfg.model_type]} for target '{target}' ({ti + 1}/{len(target_names)})")
        y = frame[target].to_numpy(dtype=float)
        y_train, y_test = y[train_idx], y[test_idx]

        est = build_estimator(cfg.model_type, int(cfg.random_state), cfg.params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            est.fit(X_train, y_train)
            y_pred = est.predict(X_test)
        estimators[target] = est
        metrics[target] = _metric_block(y_test, np.asarray(y_pred, dtype=float).ravel())
        # Keep a capped sample of held-out predictions for parity plots/diagnostics.
        y_pred_flat = np.asarray(y_pred, dtype=float).ravel()
        n_pts = len(y_test)
        if n_pts > 250:
            sel = np.linspace(0, n_pts - 1, 250).astype(int)
        else:
            sel = np.arange(n_pts)
        test_predictions[target] = {
            "actual": [round(float(v), 6) for v in y_test[sel]],
            "predicted": [round(float(v), 6) for v in y_pred_flat[sel]],
        }
        hp_used[target] = default_params(cfg.model_type, int(cfg.random_state))
        if cfg.params:
            hp_used[target].update(cfg.params)

        if cv_usable and target in [t for t in target_names]:
            gkf = GroupKFold(n_splits=cv_splits)
            fold_r2, fold_mae, fold_rmse = [], [], []
            for tr, va in gkf.split(X_train, y_train, groups=groups_train):
                cv_est = build_estimator(cfg.model_type, int(cfg.random_state), cfg.params)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=UserWarning)
                    cv_est.fit(X_train[tr], y_train[tr])
                    cv_pred = np.asarray(cv_est.predict(X_train[va]), dtype=float).ravel()
                fold_r2.append(float(r2_score(y_train[va], cv_pred)))
                fold_mae.append(float(mean_absolute_error(y_train[va], cv_pred)))
                fold_rmse.append(float(np.sqrt(mean_squared_error(y_train[va], cv_pred))))
            cv_metrics[target] = {
                "r2_mean": float(np.mean(fold_r2)), "r2_std": float(np.std(fold_r2)),
                "mae_mean": float(np.mean(fold_mae)), "mae_std": float(np.std(fold_mae)),
                "rmse_mean": float(np.mean(fold_rmse)), "rmse_std": float(np.std(fold_rmse)),
                "n_splits": int(cv_splits),
            }

        fi = _feature_importance(est, X_test, y_test, feature_names, int(cfg.random_state), cfg.model_type)
        if fi:
            importance[target] = fi

    # Summary aggregates across targets
    summary = {
        "mean_r2": float(np.mean([m["r2"] for m in metrics.values()])),
        "mean_mae": float(np.mean([m["mae"] for m in metrics.values()])),
        "mean_rmse": float(np.mean([m["rmse"] for m in metrics.values()])),
    }
    if cv_metrics:
        summary["cv_mean_r2"] = float(np.mean([m["r2_mean"] for m in cv_metrics.values()]))
        summary["cv_mean_mae"] = float(np.mean([m["mae_mean"] for m in cv_metrics.values()]))

    feature_ranges = {
        name: {"min": float(frame[name].min()), "max": float(frame[name].max()),
               "mean": float(frame[name].mean()), "std": float(frame[name].std(ddof=0)),
               "p05": float(frame[name].quantile(0.05)), "p95": float(frame[name].quantile(0.95))}
        for name in feature_names
    }

    source_type = dataset.meta.get("source_type", SYNTHETIC_SOURCE)
    warnings_list: list[str] = []
    if source_type == SYNTHETIC_SOURCE:
        warnings_list.append(
            "TRAINED ON SYNTHETIC DATA generated by the preliminary engineering solver. "
            "The metrics measure how well the ML model reproduces the preliminary solver, "
            "NOT agreement with wind-tunnel, flight-test or CFD data."
        )
    elif source_type == USER_CSV_SOURCE:
        warnings_list.append(
            "TRAINED ON USER-PROVIDED CSV DATA. WING-OPT AI has not verified the provenance, "
            "units or quality of this dataset; metrics are only as meaningful as the data."
        )
    if len(frame) < 200:
        warnings_list.append("Small dataset (<200 usable rows): metrics have high variance and models may generalise poorly.")
    if len(unique_groups) < 10:
        warnings_list.append("Fewer than 10 design groups: the held-out test split is small; interpret test metrics cautiously.")
    if cfg.model_type == "mlp":
        warnings_list.append(
            "MLP inputs are standard-scaled; predictions far outside the training feature ranges "
            "(see feature_ranges) are unreliable."
        )
    if summary["mean_r2"] < 0.80 and cfg.filter_valid:
        warnings_list.append(
            "Held-out mean R^2 is below 0.80: the surrogate does not reproduce the solver well at this "
            "dataset size/settings. Consider more design groups, more samples, or a different model."
        )

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model_id = cfg.model_id or registry.make_model_id(cfg.model_type)
    report: dict[str, Any] = {
        "schema_version": registry.SCHEMA_VERSION,
        "model_id": model_id,
        "model_type": cfg.model_type,
        "model_label": MODEL_LABELS[cfg.model_type],
        "model_note": MODEL_NOTES[cfg.model_type],
        "trained_at": now,
        "training_seconds": round(time.perf_counter() - t_start, 3),
        "targets": target_names,
        "features": feature_names,
        "metrics": metrics,
        "cv_metrics": cv_metrics,
        "summary": summary,
        "feature_importance": importance,
        "test_predictions": test_predictions,
        "feature_ranges": feature_ranges,
        "hyperparameters": {target: {k: _jsonable(v) for k, v in hp_used[target].items()} for target in target_names},
        "dataset": {
            "name": dataset.meta.get("name", "dataset"),
            "source_type": source_type,
            "description": dataset.meta.get("description", ""),
            "seed": dataset.meta.get("seed"),
            "n_designs": dataset.meta.get("n_designs"),
            "n_conditions": dataset.meta.get("n_conditions"),
            "rows_in_source": int(len(dataset.frame)),
            "rows_used": int(n),
            "rows_filtered_out": int(n_filtered),
            "filter_valid_applied": bool(cfg.filter_valid),
            "stalled_rows_excluded": int(frame["stalled"].astype(bool).sum()) if "stalled" in frame else 0,
            "n_groups_total": int(len(unique_groups)),
            "usable_targets_note": "Rows with non-finite features/targets were dropped.",
        },
        "split": {
            "method": "sklearn.model_selection.GroupShuffleSplit (one split)",
            "group_column": "group_id",
            "group_definition": "Each design family (geometry + airfoil) is one group; all operating points of a design stay in exactly one of train/test.",
            "test_size_requested": float(cfg.test_size),
            "n_rows_train": int(len(train_idx)),
            "n_rows_test": int(len(test_idx)),
            "n_groups_train": n_train_groups,
            "n_groups_test": int(len(np.unique(groups_test))),
            "overlap_groups": int(len(set(groups_train.tolist()) & set(groups_test.tolist()))),
            "test_group_ids": sorted(set(groups_test.tolist()))[:50],
            "cv_method": (f"GroupKFold(n_splits={cv_splits}) on the training partition only" if cv_usable
                          else "not enough training groups for grouped CV"),
            "random_state": int(cfg.random_state),
        },
        "provenance": {
            "source_type": source_type,
            "synthetic": source_type == SYNTHETIC_SOURCE,
            "trust_level": ("PRELIMINARY_SURROGATE_OF_PRELIMINARY_SOLVER" if source_type == SYNTHETIC_SOURCE
                            else "USER_DATA_UNVERIFIED"),
        },
        "warnings": warnings_list,
        "disclaimer": (
            "This model is a statistical surrogate. It does not replace aerodynamic analysis, "
            "wind-tunnel testing or validated CFD and must not be used as a certified performance guarantee."
        ),
    }
    bundle = {
        "schema_version": registry.SCHEMA_VERSION,
        "estimators": estimators,
        "features": feature_names,
        "targets": target_names,
        "report": report,
    }
    if cfg.save:
        registry.save_model(model_id, bundle)
    return bundle, report


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v
