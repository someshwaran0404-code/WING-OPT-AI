"""Airfoil tests: NACA generators, database, custom import, panel method."""
from __future__ import annotations

import numpy as np
import pytest


def test_naca_4digit_generator():
    from airfoils.naca import naca_4digit

    s = naca_4digit("2412", n_points=80)
    assert s.name
    assert s.thickness_ratio == pytest.approx(0.12, abs=1e-6)
    assert s.max_camber == pytest.approx(0.02, abs=1e-6)
    assert s.camber_position == pytest.approx(0.4, abs=1e-6)
    assert len(s.x) >= 80 and len(s.x) == len(s.y)
    assert np.all(np.isfinite(s.x)) and np.all(np.isfinite(s.y))
    # symmetric 0012 has zero camber and ~6% half-thickness
    sym = naca_4digit("0012", n_points=80)
    assert sym.max_camber == pytest.approx(0.0, abs=1e-9)
    assert 0.055 < float(np.max(sym.y)) < 0.065
    assert 0.115 < float(np.max(sym.y) - np.min(sym.y)) < 0.125


def test_naca_5digit_generator():
    from airfoils.naca import naca_5digit, build_shape

    s = naca_5digit("23012", n_points=80)
    assert s.thickness_ratio == pytest.approx(0.12, abs=1e-3)
    assert s.max_camber > 0
    assert len(s.x) == len(s.y) >= 80
    assert np.all(np.isfinite(s.y))
    # build_shape resolves 4- and 5-digit identifiers as well
    b4 = build_shape("NACA 4412", 60)
    b5 = build_shape("NACA 23012", 60)
    assert b4.max_camber > 0.03
    assert b5.thickness_ratio == pytest.approx(0.12, abs=1e-2)
    # malformed / unknown designations fail clearly
    with pytest.raises(Exception):
        build_shape("NACA 9999", 60)


def test_airfoil_database_contents():
    from airfoils import database as db

    names = db.available_airfoil_names()
    for required in ("NACA 0006", "NACA 0012", "NACA 2412", "NACA 4415", "NACA 23012",
                     "NACA 64-212", "NACA 64A-010"):
        assert required in names, f"{required} missing from {names}"
    assert len(names) >= 13

    shape = db.get_shape("NACA 2412", n_points=100)
    assert len(shape.x) >= 100 and len(shape.x) == len(shape.y)
    assert shape.thickness_ratio == pytest.approx(0.12, abs=1e-3)
    assert shape.source and shape.description

    props = db.get_properties("NACA 2412")
    assert props.thickness_ratio == pytest.approx(0.12, abs=1e-3)
    assert props.camber_ratio == pytest.approx(0.02, abs=1e-3)
    assert props.cl_alpha_2d > 5.0
    assert props.cl_max_2d > 0.8
    assert props.cd0_ref > 0.003
    p64 = db.get_properties("NACA 64-212")
    assert p64.name == "NACA 64-212"
    d = props.to_dict()
    assert d["name"] == "NACA 2412" and "source" in d

    info = db.airfoil_info("NACA 23012")
    assert info["name"] == "NACA 23012"

    with pytest.raises(Exception):
        db.get_shape("NACA 9999 Not Real")


def test_profile_drag_scales_with_cl_and_reynolds():
    from airfoils import database as db

    # Laminar 6-series airfoil: drag bucket penalty outside the low-drag CL range
    lam = db.get_properties("NACA 64-212")
    cd_inside = db.profile_drag(lam, reynolds=3e6, cl=0.2)
    cd_outside = db.profile_drag(lam, reynolds=3e6, cl=1.1)
    assert cd_outside > cd_inside

    # Higher Reynolds number reduces profile drag
    props = db.get_properties("NACA 2412")
    cd_hi_re = db.profile_drag(props, reynolds=3e6, cl=0.3)
    cd_lo_re = db.profile_drag(props, reynolds=3e5, cl=0.3)
    assert cd_hi_re < cd_lo_re


def test_custom_airfoil_import_and_payload(project_root):
    from airfoils import database as db

    csv_path = project_root / "examples" / "sample_airfoil_naca2412.csv"
    assert csv_path.exists()
    name = "Test Custom 2412"
    try:
        props = db.register_custom_from_file(csv_path, name=name)
        assert props.name == name
        assert name in db.available_airfoil_names()
        sh = db.get_shape(name, 50)
        assert len(sh.x) >= 50 and len(sh.x) == len(sh.y)
        payload = db.custom_airfoil_payload()
        assert name in str(payload)

        db.unregister_custom_airfoil(name)
        assert name not in db.available_airfoil_names()

        # Load the payload back and confirm it reappears
        db.load_custom_airfoil_payload(payload)
        assert name in db.available_airfoil_names()
        assert db.get_properties(name).name == name
    finally:
        try:
            db.unregister_custom_airfoil(name)
        except Exception:
            pass
        try:
            db.load_custom_airfoil_payload({})
        except Exception:
            pass


def test_naca_dat_files_load():
    from airfoils import database as db

    sh = db.get_shape("NACA 64A-010", n_points=80)
    assert len(sh.x) >= 60 and len(sh.x) == len(sh.y)
    assert sh.thickness_ratio == pytest.approx(0.10, abs=0.02)


def test_inviscid_panel_method():
    from airfoils import database as db
    from airfoils.panel import solve_panel, solve_for_cl, thin_airfoil_cl

    shape = db.get_shape("NACA 0012", n_points=80)
    sol0 = solve_panel(shape, alpha_deg=0.0)
    assert abs(sol0.cl) < 0.05
    sol = solve_panel(shape, alpha_deg=5.0)
    assert sol.cl > 0.3
    assert len(sol.cp) == len(sol.x_over_c)
    assert np.all(np.isfinite(sol.cp))
    # upper surface leading-edge suction peak (low Cp) present near the nose
    le_idx = int(np.argmin(sol.x_over_c))
    assert sol.cp[le_idx] < -0.5 or float(np.min(sol.cp)) < -1.0

    sol_cl = solve_for_cl(shape, cl_target=0.5, alpha_guess_deg=4.0)
    assert sol_cl.cl == pytest.approx(0.5, abs=0.03)
    assert np.all(np.isfinite(sol_cl.cp))
    assert thin_airfoil_cl(5.0) > thin_airfoil_cl(2.0)
