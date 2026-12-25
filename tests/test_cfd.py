"""CFD / OpenFOAM integration tests (offline parsing, case generation, smoke fixture)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_detect_openfoam_returns_install_object():
    from cfd.openfoam import detect_openfoam, OpenFOAMInstall

    inst = detect_openfoam()
    assert isinstance(inst, OpenFOAMInstall)
    d = inst.to_dict()
    assert "available" in d and isinstance(d["available"], bool)
    assert "missing" in d
    if not inst.available:
        assert inst.message  # must explain itself when unavailable
    else:
        assert Path(inst.root).exists() or inst.root


def test_settings_validate_and_resolve():
    from cfd.openfoam import CFDSettings

    s = CFDSettings(end_time=25, write_interval=5, max_runtime_s=90)
    s.validate()
    r = s.resolved()
    assert isinstance(r, CFDSettings)
    assert r.end_time >= 1
    d = s.to_dict()
    s2 = CFDSettings.from_dict(d)
    assert s2.end_time == 25
    bad = CFDSettings(end_time=-5)
    with pytest.raises(Exception):
        bad.validate()


def test_generate_case_writes_expected_files(uav_design, flight, tmp_path):
    from cfd.openfoam import CFDSettings, generate_case, load_case_meta, summarize_case

    settings = CFDSettings(end_time=20, write_interval=10, max_runtime_s=60).resolved()
    case_dir = tmp_path / "wing_case"
    case = generate_case(case_dir, uav_design, flight, settings=settings, overwrite=True)
    assert Path(case.case_dir).exists()
    expected = [
        "cfd_case.json",
        "constant/triSurface/wing.stl",
        "constant/transportProperties",
        "constant/turbulenceProperties",
        "system/blockMeshDict",
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
        "system/snappyHexMeshDict",
        "0/U", "0/p", "0/k", "0/omega", "0/nut",
    ]
    for rel in expected:
        assert (case_dir / rel).exists(), f"missing generated file {rel}"
    assert (case_dir / "constant/triSurface/wing.stl").stat().st_size > 1000
    ctrl = (case_dir / "system/controlDict").read_text(encoding="utf-8", errors="replace")
    assert "simpleFoam" in ctrl
    assert "forceCoeffs" in ctrl

    meta = load_case_meta(case_dir)
    assert meta["design"]["span_m"] == pytest.approx(uav_design.span_m)
    assert meta["flight"]["velocity_ms"] == pytest.approx(flight.velocity_ms)
    assert "provenance" in meta
    assert meta["reference"]["area_m2"] > 0
    assert meta["flow"]["reynolds_mac"] > 0

    summary = summarize_case(case_dir)
    assert summary["has_solver_output"] is False
    assert summary["convergence"]["assessment"] == "NO_SOLVER_OUTPUT"
    assert summary["provenance"] != "OPENFOAM_SOLVER_OUTPUT"
    assert summary["mesh"]["cells"] == 0 or summary["mesh"].get("cells") is None

    # overwriting without the flag is refused, with the flag succeeds
    with pytest.raises(Exception):
        generate_case(case_dir, uav_design, flight, settings=settings, overwrite=False)
    generate_case(case_dir, uav_design, flight, settings=settings, overwrite=True)


def test_parse_force_coeffs_fixture(fixtures_dir):
    from cfd.openfoam import parse_force_coeffs

    fx = fixtures_dir / "cfd_smoke"
    assert fx.exists(), "smoke fixture directory missing"
    fc = parse_force_coeffs(fx)
    assert fc is not None
    assert fc["n_samples"] == 15
    assert fc["final"]["Cl"] == pytest.approx(0.43428916, rel=1e-5)
    assert fc["final"]["Cd"] == pytest.approx(0.07895823, rel=1e-5)
    assert len(fc["data"]["Cl"]) == 15
    # Coefficients must come from a file inside the fixture, never fabricated
    assert Path(fc["file"]).resolve().is_relative_to(fx.resolve())


def test_parse_residuals_fixture(fixtures_dir):
    from cfd.openfoam import parse_residuals

    r = parse_residuals(fixtures_dir / "cfd_smoke" / "logs" / "simpleFoam.log")
    assert r["n_iterations"] == 15
    assert r["last_time"] == 15.0
    assert r["end_reason"]
    for var in ("Ux", "Uy", "Uz", "p", "k", "omega"):
        series = r["residuals"][var]
        assert len(series) == 15
        assert all(np.isfinite(series))
    # turbulence variables decayed by the end of the short run
    assert r["residuals"]["omega"][-1] < r["residuals"]["omega"][0]


def test_parse_mesh_info_fixture(fixtures_dir):
    from cfd.openfoam import parse_mesh_info

    mi = parse_mesh_info(fixtures_dir / "cfd_smoke")
    assert mi["cells"] == 12451
    assert mi["faces"] == 40178
    assert mi["points"] == 15369
    assert mi["max_skewness"] == pytest.approx(4.019566, abs=1e-3)
    assert mi["mesh_ok"] is False  # honest: strict checkMesh quality failed


def test_summarize_smoke_case_is_not_converged(fixtures_dir):
    from cfd.openfoam import summarize_case

    s = summarize_case(fixtures_dir / "cfd_smoke")
    assert s["has_solver_output"] is True
    assert s["provenance"] == "OPENFOAM_SOLVER_OUTPUT"
    assert s["iterations"] == 15
    conv = s["convergence"]
    assert conv["assessment"] == "NOT_CONVERGED"
    assert conv["residual_control"] is False
    assert conv["force_steady"] is False
    assert "not" in conv["text"].lower()
    coeffs = s["coefficients"]
    assert coeffs["cl"] == pytest.approx(0.43428916, rel=1e-5)
    assert coeffs["cd"] == pytest.approx(0.07895823, rel=1e-5)
    assert coeffs["cl"] / coeffs["cd"] == pytest.approx(5.50, abs=0.02)
    assert s["mesh"]["cells"] == 12451
    assert s["limitations"], "summary must carry limitations"


def test_import_field_csv_and_openfoam_field(fixtures_dir, tmp_path):
    from cfd.openfoam import import_field_csv

    f_csv = tmp_path / "field.csv"
    f_csv.write_text("x,y,z,cp\n0,0,0,-1.0\n0.1,0,0,-0.5\n0.2,0,0,0.1\n", encoding="utf-8")
    field = import_field_csv(f_csv)
    assert field["n"] == 3
    assert field["x"] == [0.0, 0.1, 0.2] or list(field["x"]) == [0.0, 0.1, 0.2]
    assert field["provenance"] == "IMPORTED_EXTERNAL_OUTPUT"
    assert field["cp"][0] == pytest.approx(-1.0)
    assert field["value_key"] == "cp"

    # A file that is not a field CSV (here the forceCoeffs coefficient.dat) must be rejected
    bad = tmp_path / "not_a_field.csv"
    bad.write_text("time,cl,cd\n1,0.1,0.05\n", encoding="utf-8")
    with pytest.raises(Exception):
        import_field_csv(bad)

    with pytest.raises(Exception):
        import_field_csv(tmp_path / "missing.csv")


def test_list_cases_reads_cfd_dir(project_root):
    from cfd.openfoam import list_cases, CFD_DIR

    cases = list_cases()
    assert isinstance(cases, list)
    assert CFD_DIR.name == "cfd"
