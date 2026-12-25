"""SQLite project store tests."""
from __future__ import annotations

from pathlib import Path


def test_project_crud_and_persistence(tmp_path):
    from database.db import ProjectStore

    db_path = tmp_path / "store.sqlite3"
    store = ProjectStore(db_path)
    assert store.db_path == db_path or Path(store.db_path) == db_path

    pid = store.create_project("Demo Project", "unit test project", {"design": {"span_m": 2.0}})
    assert isinstance(pid, int) and pid > 0

    rec = store.get_project(pid)
    assert rec["name"] == "Demo Project"
    assert rec["description"] == "unit test project"
    assert rec["data"]["design"]["span_m"] == 2.0
    # default keys always present
    for k in ("design", "flight", "results", "cfd_case_dir", "optimization"):
        assert k in rec["data"]

    assert store.update_project(pid, name="Renamed", description="new desc", data={"x": 42}) is True
    rec2 = store.get_project(pid)
    assert rec2["name"] == "Renamed" and rec2["description"] == "new desc"
    assert rec2["data"]["x"] == 42
    assert store.update_project(99999, name="nope") is False

    names = [p["name"] for p in store.list_projects()]
    assert "Renamed" in names

    # persistence across a new instance
    store2 = ProjectStore(db_path)
    assert store2.get_project(pid)["name"] == "Renamed"
    assert store.get_project(99999) is None


def test_child_records_and_export(tmp_store):
    pid = tmp_store.create_project("Full project", "with child records")

    did = tmp_store.save_design(pid, {"span_m": 2.0, "airfoil": "NACA 2412"}, name="Baseline")
    assert tmp_store.list_designs(pid) and tmp_store.list_designs(pid)[0]["id"] == did

    tmp_store.save_optimization(pid, {"algorithm": "ga", "best_objective": 23.4})
    assert len(tmp_store.list_optimizations(pid)) == 1

    tmp_store.save_ai_model(pid, {"model_id": "rf_20260101_000000", "metrics": {"cl": {"r2": 0.9}}})
    ai_rows = tmp_store.list_ai_models(pid)
    assert ai_rows[0]["name"] == "rf_20260101_000000" or ai_rows[0]["data"].get("model_id") == "rf_20260101_000000"

    tmp_store.save_cfd_run(pid, "wing", "data/cfd/wing", "completed", {"provenance": "OPENFOAM_SOLVER_OUTPUT"}, {"case": "wing"})
    runs = tmp_store.list_cfd_runs(pid)
    assert len(runs) == 1 and runs[0]["name"] == "wing" and runs[0]["status"] == "completed"

    tmp_store.save_report(pid, "Wing report", "pdf", "outputs/reports/wing.pdf", {"fmt": "pdf"})
    reps = tmp_store.list_reports(pid)
    assert len(reps) == 1 and reps[0]["fmt"] == "pdf" and reps[0]["title"] == "Wing report"

    exported = tmp_store.export_project(pid)
    assert exported["project"]["id"] == pid
    assert len(exported["designs"]) == 1
    assert len(exported["optimizations"]) == 1
    assert len(exported["ai_models"]) == 1
    assert len(exported["cfd_runs"]) == 1
    assert len(exported["reports"]) == 1
    assert "exported_at" in exported

    stats = tmp_store.stats()
    assert stats["projects"] >= 1
    for key in ("designs", "optimizations", "ai_models", "cfd_runs", "reports"):
        assert stats[key] >= 1


def test_delete_project_cascades(tmp_store):
    pid = tmp_store.create_project("To delete")
    tmp_store.save_design(pid, {"span_m": 2.0}, name="D")
    tmp_store.save_design(pid, {"span_m": 2.1}, name="D2")
    assert tmp_store.delete_project(pid) is True
    assert tmp_store.get_project(pid) is None
    assert tmp_store.list_designs(pid) == []
    assert tmp_store.delete_project(999999) is False


def test_default_store_path_under_data(project_root, tmp_path):
    from database import db

    # Default DB lives under the project's data/ directory
    assert Path(db.DEFAULT_DB_PATH) == project_root / "data" / "wingopt.sqlite3"
    store = db.ProjectStore(tmp_path / "explicit.sqlite3")
    assert Path(store.db_path) == tmp_path / "explicit.sqlite3"
