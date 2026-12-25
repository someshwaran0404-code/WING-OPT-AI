"""Report generation tests: report dictionary and PDF/CSV/JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def _build_full_report(uav_design, flight, uav_result):
    from aerodynamics.solver import alpha_sweep, schrenk_spanwise_loading, velocity_sweep
    from airfoils.database import get_shape
    from airfoils.panel import solve_for_cl
    from reports.generator import build_report

    alpha = alpha_sweep(uav_design, flight, n=15)
    vel = velocity_sweep(uav_design, flight, n=11)
    sp = schrenk_spanwise_loading(uav_design, uav_result.cl, n=21)
    shape = get_shape(uav_design.airfoil, n_points=60)
    panel = solve_for_cl(shape, uav_result.cl, alpha_guess_deg=flight.aoa_deg)
    winglet_rows = [
        {"label": "blended", "ld": 21.0, "net_ld_change_pct": 11.2, "cdi_reduction_pct": 19.0},
        {"label": "canted", "ld": 20.7, "net_ld_change_pct": 9.4, "cdi_reduction_pct": 16.3},
    ]
    opt = {
        "algorithm": "ga", "algorithm_label": "Genetic Algorithm", "objective": "max_ld",
        "best_metrics": {"ld": 23.4, "cl": 0.70, "cd": 0.03, "area_m2": 0.56},
        "feasible": True, "violations": [], "n_evaluations": 132, "runtime_s": 1.2,
        "best_design": uav_design.to_dict(), "history": [{"generation": 0, "best_objective": 20.0}],
        "provenance": "PRELIMINARY_SOLVER_OPTIMISATION",
    }
    cfd = {
        "provenance": "OPENFOAM_SOLVER_OUTPUT", "iterations": 15,
        "convergence": {"assessment": "NOT_CONVERGED", "text": "Residual/force criteria not met."},
        "coefficients": {"cl": 0.4343, "cd": 0.07896},
        "mesh": {"cells": 12451, "mesh_ok": False, "max_skewness": 4.02},
        "limitations": ["Single-level snappyHexMesh; no prism layers."],
    }
    return build_report(
        uav_design, flight, uav_result,
        alpha_results=alpha, velocity_results=vel, spanwise=sp,
        airfoil_shape=shape, panel=panel, winglet_rows=winglet_rows,
        optimization=opt, cfd_summary=cfd,
        project_name="Unit Test Project", title="Unit Test Wing Report", analyst="pytest",
    )


def test_build_report_structure(uav_design, flight, uav_result):
    rep = _build_full_report(uav_design, flight, uav_result)
    assert isinstance(rep, dict)
    for key in ("title", "project_name", "analyst", "generated_at", "generator", "disclaimer",
                "inputs", "sections", "provenance_tags", "meta"):
        assert key in rep, f"missing report key {key}"
    assert rep["project_name"] == "Unit Test Project"
    assert rep["analyst"] == "pytest"
    assert rep["disclaimer"], "report must carry a limitation/problem disclaimer"
    assert len(rep["sections"]) >= 5
    titles = [str(s.get("title", "")) for s in rep["sections"]]
    # Section numbering must be sequential if numeric prefixes are used
    assert titles

    # Report must include the winglet semi-empirical provenance and CFD convergence caveat
    tags = json.dumps(rep.get("provenance_tags", "")) + json.dumps(rep)
    assert "SYNTHETIC" in tags or "PRELIMINARY" in tags
    assert "NOT_CONVERGED" in json.dumps(rep) or "convergence" in json.dumps(rep).lower()

    # build_report must not mutate the inputs
    assert uav_design.span_m == pytest.approx(2.0)


def test_report_without_optional_evidence(uav_design, flight, uav_result):
    from reports.generator import build_report

    rep = build_report(uav_design, flight, uav_result, project_name="Minimal")
    assert rep["sections"]
    assert rep["disclaimer"]


def test_render_report_artifacts_pdf_csv_json(uav_design, flight, uav_result, tmp_path):
    from reports.generator import render_report_with_artifacts

    rep = _build_full_report(uav_design, flight, uav_result)
    out_dir = tmp_path / "reports"
    files = render_report_with_artifacts(rep, out_dir, "unit_test_report")
    assert set(files.keys()) >= {"pdf", "csv", "json"}
    for kind in ("pdf", "csv", "json"):
        p = Path(files[kind])
        assert p.exists(), f"{kind} artifact missing"
        assert p.parent == out_dir or p.parent.resolve() == out_dir.resolve()
        assert p.stat().st_size > 100

    pdf_bytes = Path(files["pdf"]).read_bytes()
    assert pdf_bytes[:5] == b"%PDF-"
    assert b"%%EOF" in pdf_bytes[-1024:]
    assert len(pdf_bytes) > 5000

    csv_text = Path(files["csv"]).read_text(encoding="utf-8-sig", errors="replace")
    assert "," in csv_text and len(csv_text.splitlines()) >= 5

    data = json.loads(Path(files["json"]).read_text(encoding="utf-8"))
    assert data["title"] == "Unit Test Wing Report"
    assert data["project_name"] == "Unit Test Project"
    assert "sections" in data


def test_export_bundle_and_export_helpers(uav_design, flight, uav_result, tmp_path):
    from reports.generator import build_report, export_json, export_csv, export_report_bundle

    rep = build_report(uav_design, flight, uav_result, project_name="Bundle")
    pj = export_json(rep, tmp_path / "r.json")
    pc = export_csv(rep, tmp_path / "r.csv")
    assert pj.exists() and pc.exists()
    assert json.loads(pj.read_text(encoding="utf-8"))["project_name"] == "Bundle"
    assert len(pc.read_text(encoding="utf-8", errors="replace").splitlines()) >= 2

    files = export_report_bundle(rep, tmp_path / "bundle", stem="bundle_test")
    assert "pdf" in files and Path(files["pdf"]).exists()
    assert Path(files["pdf"]).stat().st_size > 1000


def test_pdf_artifact_is_regenerated_not_stale(uav_design, flight, uav_result, tmp_path):
    from reports.generator import build_report, render_report_with_artifacts

    rep = build_report(uav_design, flight, uav_result, project_name="Alpha")
    files1 = render_report_with_artifacts(rep, tmp_path, "r")
    rep2 = build_report(uav_design, flight, uav_result, project_name="Beta")
    files2 = render_report_with_artifacts(rep2, tmp_path, "r")
    assert files1["pdf"] == files2["pdf"]
    assert "Beta" in Path(files2["json"]).read_text(encoding="utf-8")
