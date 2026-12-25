"""AI pipeline tests: features, dataset generation, grouped training, registry, prediction."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture()
def isolated_registry(tmp_path, monkeypatch):
    """Redirect dataset/model storage to a temporary directory."""
    from ai import registry
    from ai import dataset as ds_module

    data_dir = tmp_path / "data"
    models_dir = data_dir / "models"
    datasets_dir = data_dir / "datasets"
    models_dir.mkdir(parents=True)
    datasets_dir.mkdir(parents=True)
    monkeypatch.setattr(registry, "DATA_DIR", data_dir)
    monkeypatch.setattr(registry, "MODELS_DIR", models_dir)
    monkeypatch.setattr(registry, "DATASETS_DIR", datasets_dir)
    # dataset.py holds its own reference to the datasets directory
    monkeypatch.setattr(ds_module, "DATASETS_DIR", datasets_dir)
    return {"data": data_dir, "models": models_dir, "datasets": datasets_dir}


def test_features_are_finite_and_stable(uav_design, flight):
    from ai.features import AI_FEATURES, AI_TARGETS, derive_features, derive_targets, features_to_vector, vector_to_features, validate_feature_table

    feats = derive_features(uav_design, flight)
    assert set(AI_FEATURES) <= set(feats)
    vec = features_to_vector(feats)
    assert vec.shape == (len(AI_FEATURES),)
    assert np.all(np.isfinite(vec))
    back = vector_to_features(vec)
    for k in AI_FEATURES:
        assert back[k] == pytest.approx(float(feats[k]))

    targets = derive_targets(uav_design, flight)
    assert set(AI_TARGETS) <= set(targets)
    assert targets["cl"] > 0.3 and targets["cd"] > 0.01 and targets["ld"] == pytest.approx(targets["cl"] / targets["cd"])

    assert validate_feature_table(list(AI_FEATURES) + list(AI_TARGETS)) == []
    assert validate_feature_table(["span_m"]) != []  # missing many required columns


def test_generate_and_save_dataset(isolated_registry):
    from ai import dataset as ds

    events = []
    bundle = ds.generate_dataset(n_designs=6, n_conditions=3, seed=7, aircraft_class="UAV",
                                 progress=lambda i, n, msg: events.append((i, n, msg)))
    df = bundle.frame
    assert len(df) == 18
    assert bundle.meta["source_type"] == "SYNTHETIC_FROM_PRELIMINARY_SOLVER"
    assert bundle.meta["n_rows"] == 18
    assert bundle.meta["n_groups"] == 6
    assert bundle.meta["n_conditions"] == 3
    assert df["group_id"].nunique() == 6
    for col in ("cl", "cd", "ld", "thickness_ratio", "camber_ratio", "aspect_ratio",
                "taper_ratio", "reynolds", "mach", "aoa_deg", "sweep_deg", "twist_deg"):
        assert col in df.columns, f"missing dataset column {col}"
    # validity/target columns are numeric and finite for evaluated rows
    assert df["group_id"].dtype in (object, str) or df["group_id"].nunique() == 6
    assert np.all(np.isfinite(df["cl"].to_numpy(dtype=float)))
    assert np.all(np.isfinite(df["aspect_ratio"].to_numpy(dtype=float)))
    assert events, "progress callback should be called"
    # every design group has exactly n_conditions rows
    counts = df.groupby("group_id").size()
    assert (counts == 3).all()

    csv_path, meta_path = ds.save_dataset(bundle, name="unit_test_ds")
    assert csv_path.exists() and meta_path.exists()
    assert csv_path.parent == isolated_registry["datasets"]
    assert csv_path in ds.list_saved_datasets()

    # round-trip via external CSV loader
    loaded = ds.load_external_csv(csv_path)
    assert len(loaded.frame) == 18
    assert loaded.frame["group_id"].nunique() == 6
    assert loaded.meta.get("n_rows") == 18


def test_train_model_grouped_split_no_leakage(isolated_registry):
    from ai import dataset as ds, models as aim

    # 20 designs x 4 conditions leaves enough valid rows after filtering for a 20-row minimum
    bundle = ds.generate_dataset(n_designs=20, n_conditions=4, seed=11, aircraft_class="UAV")
    n_rows = len(bundle.frame)
    assert n_rows == 80
    n_groups = bundle.frame["group_id"].nunique()
    assert n_groups == 20

    rep = None
    for mt in ("hist_gradient_boosting", "random_forest"):
        if mt in aim.unavailable_model_types():
            continue
        cfg = aim.TrainConfig(model_type=mt, test_size=0.25, cv_splits=2, random_state=42, save=False)
        trained_bundle, rep = aim.train_model(bundle, cfg)
        assert rep is not None
        break
    assert rep is not None, "no AI model type available to train"

    split = rep["split"]
    assert "GroupShuffleSplit" in split["method"]
    assert split["overlap_groups"] == 0
    assert split["n_groups_test"] >= 1 and split["n_groups_train"] >= 1
    assert split["n_groups_test"] + split["n_groups_train"] == n_groups
    assert split["n_rows_test"] > 0 and split["n_rows_train"] >= 20
    assert split["n_rows_train"] + split["n_rows_test"] <= 80

    # test-only group ids must be unique and belong to the dataset groups; the
    # report guarantees zero group overlap between train and test partitions.
    all_groups = set(str(g) for g in bundle.frame["group_id"].unique())
    test_groups = set(str(g) for g in split.get("test_group_ids", []))
    assert len(test_groups) == split["n_groups_test"]
    assert test_groups <= all_groups
    assert split["overlap_groups"] == 0

    assert rep["provenance"]["source_type"] == "SYNTHETIC_FROM_PRELIMINARY_SOLVER"
    assert rep["provenance"]["synthetic"] is True
    for t in ("cl", "cd", "ld"):
        m = rep["metrics"][t]
        for k in ("r2", "mae", "rmse"):
            assert k in m and np.isfinite(m[k])
        assert m["mae"] >= 0 and m["rmse"] >= 0
        cv = rep["cv_metrics"][t]
        assert "r2_mean" in cv
        assert cv["n_splits"] >= 2
    assert rep["features"], "feature list must be recorded"
    assert rep["feature_importance"], "feature importance should be populated"
    assert rep["trained_at"]


def test_registry_and_prediction_with_saved_model(isolated_registry, uav_design, flight):
    from ai import dataset as ds, models as aim, registry
    from ai.predict import PredictionEngine, compare_with_solver

    bundle = ds.generate_dataset(n_designs=20, n_conditions=4, seed=5, aircraft_class="UAV")
    cfg = aim.TrainConfig(model_type="hist_gradient_boosting", test_size=0.25, cv_splits=2, random_state=3, save=True)
    trained_bundle, rep = aim.train_model(bundle, cfg)
    mid = rep["model_id"]
    assert (isolated_registry["models"] / f"{mid}.joblib").exists()
    assert (isolated_registry["models"] / f"{mid}.json").exists()
    assert registry.latest_model_id() == mid
    listed = registry.list_models()
    assert any(m.get("model_id") == mid for m in listed)
    assert registry.load_report(mid)["model_id"] == mid
    assert "estimators" in registry.load_model(mid)

    eng = PredictionEngine(mid)
    pred = eng.predict(uav_design, flight)
    pdict = pred.to_dict() if hasattr(pred, "to_dict") else pred
    assert np.isfinite(pdict["cl"]) and np.isfinite(pdict["cd"]) and np.isfinite(pdict["ld"])
    assert pdict["model_id"] == mid

    comp = compare_with_solver(uav_design, flight, model_id=mid)
    assert "prediction" in comp and "comparison" in comp
    for key in ("cl", "cd", "ld"):
        row = comp["comparison"][key]
        assert {"solver", "ai", "abs_diff", "rel_diff_pct"} <= set(row)
        # abs_diff is the signed AI - solver difference; rel_diff_pct its relative size in %
        assert row["abs_diff"] == pytest.approx(row["ai"] - row["solver"], abs=1e-6)
        expected_pct = (row["ai"] - row["solver"]) / row["solver"] * 100.0
        assert row["rel_diff_pct"] == pytest.approx(expected_pct, rel=1e-4, abs=1e-4)
    assert comp["prediction"]["dataset_source"] == "SYNTHETIC_FROM_PRELIMINARY_SOLVER"
    assert isinstance(comp["solver_warnings"], list)

    assert registry.delete_model(mid) is True
    with pytest.raises(Exception):
        registry.load_report(mid)


def test_bundled_default_model_and_extrapolation_warning():
    from ai import registry
    from ai.predict import PredictionEngine, compare_with_solver
    from core.models import FlightCondition, WingDesign

    models = registry.list_models()
    if not models:
        pytest.skip("no bundled trained model present")
    mid = registry.latest_model_id()
    assert mid
    rep = registry.load_report(mid)
    assert rep["provenance"]["source_type"] == "SYNTHETIC_FROM_PRELIMINARY_SOLVER"
    assert len(rep.get("features", [])) > 5
    assert all(np.isfinite(rep["metrics"][t]["r2"]) for t in ("cl", "cd", "ld"))

    design = WingDesign.preset("UAV")
    flight = FlightCondition(20.0, 200.0, 5.0)
    pred = PredictionEngine(mid).predict(design, flight)
    pdict = pred.to_dict()
    assert 0.1 < pdict["cl"] < 1.5
    assert 0.005 < pdict["cd"] < 0.2
    # L/D is modelled as its own target, so allow a small mismatch vs CL/CD
    assert pdict["ld"] == pytest.approx(pdict["cl"] / pdict["cd"], rel=0.05)

    comp = compare_with_solver(design, flight, model_id=mid)
    assert comp["comparison"]["cl"]["rel_diff_pct"] >= 0

    # Outside the training ranges (negative sweep, large negative twist, supersonic
    # Mach at altitude, very high AoA) must raise extrapolation warnings.
    far = design.clone(sweep_deg=-12.0, twist_deg=-9.0)
    far_pred = PredictionEngine(mid).predict(far, FlightCondition(300.0, 15000.0, 20.0))
    far_dict = far_pred.to_dict()
    warns = far_dict.get("extrapolation_warnings") or []
    assert warns, "expected extrapolation warnings for out-of-range inputs"
    assert any("outside the training range" in w for w in warns)
    assert far_dict.get("band") is not None
