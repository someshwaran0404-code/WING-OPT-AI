"""Core tests: preserved constants, ISA atmosphere, units, data models, config."""
from __future__ import annotations

import math
from pathlib import Path

import pytest


def test_preserved_legacy_constants():
    from core import constants

    assert constants.RHO_SL == pytest.approx(1.225)
    assert constants.CD0_LEGACY == pytest.approx(0.02)
    assert constants.OSWALD_LEGACY == pytest.approx(0.85)
    assert constants.CL_SLOPE_LEGACY == pytest.approx(0.11)
    # Legacy aerodynamic module repeats the same preserved numbers
    from aerodynamics import legacy

    assert legacy.RHO == pytest.approx(1.225)
    assert legacy.CD0 == pytest.approx(0.02)
    assert legacy.E == pytest.approx(0.85)
    assert legacy.CL_PER_DEG == pytest.approx(0.11)


def test_aircraft_presets_available():
    from core.constants import AIRCRAFT_PRESETS

    for name in ("UAV", "Commercial", "Military"):
        assert name in AIRCRAFT_PRESETS, f"missing preset {name}"
        p = AIRCRAFT_PRESETS[name]
        assert float(p["span_m"]) > 0 and float(p["root_chord_m"]) > 0
        assert "velocity_ms" in p and "altitude_m" in p and "aoa_deg" in p


def test_isa_atmosphere_sea_level():
    from core.atmosphere import isa_atmosphere, mach_number, dynamic_pressure, reynolds_number

    a = isa_atmosphere(0.0)
    assert a.temperature_k == pytest.approx(288.15, abs=0.01)
    assert a.pressure_pa == pytest.approx(101325.0, rel=1e-3)
    assert a.density_kg_m3 == pytest.approx(1.225, abs=0.002)
    assert 340.0 < a.speed_of_sound_ms < 341.0

    assert dynamic_pressure(1.225, 20.0) == pytest.approx(245.0)
    assert mach_number(34.0, 340.0) == pytest.approx(0.1)
    re = reynolds_number(1.225, 20.0, 0.3, 1.8e-5)
    assert re == pytest.approx(1.225 * 20.0 * 0.3 / 1.8e-5, rel=1e-9)


def test_isa_atmosphere_decreases_with_altitude():
    from core.atmosphere import isa_atmosphere

    a0 = isa_atmosphere(0.0)
    a500 = isa_atmosphere(500.0)
    a5000 = isa_atmosphere(5000.0)
    a11000 = isa_atmosphere(11000.0)
    assert a500.density_kg_m3 < a0.density_kg_m3
    assert a5000.density_kg_m3 < a500.density_kg_m3
    assert a11000.temperature_k == pytest.approx(216.65, abs=0.2)
    # standard ISA density at 11 km is ~0.364 kg/m3
    assert 0.34 < a11000.density_kg_m3 < 0.39
    assert a0.density_kg_m3 == pytest.approx(1.225, abs=0.002)
    d = a5000.to_dict()
    assert isinstance(d, dict) and "density_kg_m3" in d


def test_unit_conversions():
    from core import units

    assert units.deg_to_rad(180.0) == pytest.approx(math.pi)
    assert units.rad_to_deg(math.pi) == pytest.approx(180.0)
    assert units.ft_to_m(1000.0) == pytest.approx(304.8)
    assert units.m_to_ft(304.8) == pytest.approx(1000.0, rel=1e-9)
    assert units.kmh_to_ms(36.0) == pytest.approx(10.0)
    assert units.ms_to_kmh(10.0) == pytest.approx(36.0)
    assert units.lbf_to_n(1.0) == pytest.approx(4.4482216152605)
    assert units.n_to_lbf(units.lbf_to_n(10.0)) == pytest.approx(10.0)
    assert units.ms_to_kt(units.kt_to_ms(150.0)) == pytest.approx(150.0, rel=1e-9)
    assert 0.0 <= units.smoothstep(0.0, 1.0, 0.5) <= 1.0
    with pytest.raises(Exception):
        units.convert(1.0, "m", "not_a_unit")


def test_wing_design_presets_and_roundtrip():
    from core.models import WingDesign

    for cls_name in ("UAV", "Commercial", "Military"):
        d = WingDesign.preset(cls_name)
        assert d.aircraft_class == cls_name
        d.validate()
        d2 = WingDesign.from_dict(d.to_dict())
        assert d2.to_dict() == d.to_dict()
        c = d.clone(span_m=d.span_m + 0.25)
        assert c.span_m == pytest.approx(d.span_m + 0.25)
        assert d.span_m != c.span_m

    mil = WingDesign.preset("Military")
    assert mil.airfoil == "NACA 23012"
    assert WingDesign.preset("UAV").airfoil == "NACA 2412"

    with pytest.raises(ValueError):
        WingDesign.preset("Spaceship")


def test_wing_design_validation_rejects_bad_input():
    from core.models import WingDesign

    d = WingDesign.preset("UAV").clone(span_m=-1.0, tip_chord_m=5.0)
    errs = d.validation_errors()
    assert len(errs) >= 2
    with pytest.raises(Exception):
        d.validate()


def test_flight_condition_roundtrip_and_validation():
    from core.models import FlightCondition

    f = FlightCondition(25.0, 500.0, 4.0)
    f.validate()
    assert FlightCondition.from_dict(f.to_dict()).to_dict() == f.to_dict()
    bad = FlightCondition(-5.0, -100.0, 90.0)
    assert len(bad.validation_errors()) >= 1


def test_result_to_json(uav_result):
    from core.models import result_to_json
    import json

    parsed = json.loads(result_to_json(uav_result))
    assert parsed["velocity_ms"] == pytest.approx(20.0)
    assert parsed["cl"] == pytest.approx(uav_result.cl)


def test_config_loader(project_root):
    from core.config import load_app_config, get_defaults, BUILTIN_DEFAULTS

    cfg = load_app_config()
    assert cfg["defaults"]["aircraft_class"] == "UAV"
    assert cfg["preliminary_solver"]["cd0_ref"] == pytest.approx(0.02)
    assert (project_root / "config" / "defaults.json").exists()
    assert get_defaults()["velocity_ms"] == pytest.approx(20.0)

    # missing file falls back gracefully
    cfg_missing = load_app_config(project_root / "config" / "does_not_exist.json")
    assert cfg_missing["defaults"]["aircraft_class"] == BUILTIN_DEFAULTS["defaults"]["aircraft_class"]

    # corrupt file also falls back
    bad = Path(project_root / "tests" / "_tmp_bad_config.json")
    try:
        bad.write_text("{not valid json", encoding="utf-8")
        cfg_bad = load_app_config(bad)
        assert cfg_bad["defaults"]["aircraft_class"] == "UAV"
    finally:
        bad.unlink(missing_ok=True)
