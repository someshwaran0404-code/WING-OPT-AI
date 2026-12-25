"""Preliminary aerodynamic solver tests."""
from __future__ import annotations

import math

import numpy as np
import pytest


def test_analyze_basic_sanity(uav_design, flight, uav_result):
    r = uav_result
    assert r.cl == pytest.approx(0.5705, abs=0.02)
    assert 0.02 < r.cd < 0.05
    assert r.cl_cd == pytest.approx(r.cl / r.cd, rel=1e-9)
    assert 19.0 < r.cl_cd < 23.0
    assert r.lift_n == pytest.approx(r.dynamic_pressure_pa * r.area_m2 * r.cl, rel=1e-9)
    assert r.drag_n == pytest.approx(r.dynamic_pressure_pa * r.area_m2 * r.cd, rel=1e-9)
    assert r.drag_n < r.lift_n
    assert r.area_m2 == pytest.approx(2.0 * (0.35 + 0.21) / 2.0, rel=1e-9)
    assert r.aspect_ratio == pytest.approx(2.0 ** 2 / r.area_m2, rel=1e-9)
    assert r.cd == pytest.approx(r.cd0 + r.cdi + r.cd_wave, abs=1e-6)
    assert r.rho_kg_m3 == pytest.approx(1.2017, abs=0.01)
    assert r.mach == pytest.approx(20.0 / r.speed_of_sound_ms, rel=1e-9)
    assert r.reynolds > 1e5
    assert r.cl_max_wing > r.cl
    assert r.stall_margin_deg > 0
    assert r.stalled is False
    assert not r.compressibility_applied
    assert r.cd_wave == pytest.approx(0.0)
    assert r.winglet_estimate is not None
    assert "PRELIMINARY" in str(r.provenance)


def test_drag_breakdown_dict(uav_result):
    from aerodynamics.solver import derive_force_breakdown

    b = derive_force_breakdown(uav_result)
    assert isinstance(b, dict)
    assert b, "breakdown should not be empty"


def test_alpha_sweep_monotonic_then_stalls(uav_design, flight):
    from aerodynamics.solver import alpha_sweep

    res = alpha_sweep(uav_design, flight, alpha_min=-4, alpha_max=18, n=23)
    assert len(res) == 23
    alphas = [r.aoa_deg for r in res]
    assert alphas == sorted(alphas)
    # near zero AoA lift is low; at 5 deg positive; lift increases through linear range
    r0 = min(res, key=lambda r: abs(r.aoa_deg))
    r5 = min(res, key=lambda r: abs(r.aoa_deg - 5.0))
    r10 = min(res, key=lambda r: abs(r.aoa_deg - 10.0))
    assert abs(r0.cl) < 0.15
    assert r5.cl > 0.4
    assert r10.cl > r5.cl
    # beyond stall CL should roll off compared to linear extrapolation
    r16 = min(res, key=lambda r: abs(r.aoa_deg - 16.0))
    assert r16.cl < r5.cl + (r5.cl / 5.0) * 11.0
    assert r16.cl_max_wing > 0.9
    # CD must rise at high alpha (induced drag)
    assert r16.cd > r5.cd


def test_velocity_sweep_shows_drag_rise_and_ld_peak(uav_design, flight):
    from aerodynamics.solver import velocity_sweep

    pairs = velocity_sweep(uav_design, flight, n=15)
    assert len(pairs) == 15
    vs = [p[0] for p in pairs]
    assert vs == sorted(vs) and vs[-1] > vs[0]
    assert pairs[0][1].drag_n < pairs[-1][1].drag_n
    # L/D rises with speed over this sweep range (higher Reynolds number reduces CD0)
    ld = [p[1].cl_cd for p in pairs]
    assert max(ld) > ld[0]
    assert all(np.isfinite(x) for x in ld)


def test_multi_condition_analysis(uav_design):
    from aerodynamics.solver import multi_condition_analysis
    from core.models import FlightCondition

    conds = [("cruise", FlightCondition(20, 200, 5)), ("climb", FlightCondition(15, 500, 8))]
    rows = multi_condition_analysis(uav_design, conds)
    assert len(rows) == 2
    assert rows[0][0] == "cruise"
    assert rows[0][2].lift_n > rows[1][2].lift_n  # faster -> more lift at same config


def test_schrenk_spanwise_loading(uav_design, uav_result):
    from aerodynamics.solver import schrenk_spanwise_loading

    sp = schrenk_spanwise_loading(uav_design, uav_result.cl, n=41)
    for key in ("y_m", "eta", "chord_m", "cl_section", "lift_per_span_q", "cl_wing", "provenance"):
        assert key in sp, f"missing key {key}"
    assert len(sp["y_m"]) == 41
    assert sp["cl_wing"] == pytest.approx(uav_result.cl, rel=1e-6)
    assert float(sp["lift_per_span_q"][0]) >= 0.0
    # Loading should be higher at the root than near the tip for a tapered wing
    mid = len(sp["lift_per_span_q"]) // 2
    assert max(sp["lift_per_span_q"][:mid]) > float(sp["lift_per_span_q"][-1])


def test_winglet_comparison_ordering(uav_design, flight):
    from aerodynamics.solver import analyze

    none = analyze(uav_design.clone(winglet_type="none", winglet_height_m=0.0), flight)
    blended = analyze(uav_design.clone(winglet_type="blended", winglet_height_m=0.12), flight)
    canted = analyze(uav_design.clone(winglet_type="canted", winglet_height_m=0.12), flight)
    raked = analyze(uav_design.clone(winglet_type="raked", winglet_height_m=0.12), flight)
    fence = analyze(uav_design.clone(winglet_type="fence", winglet_height_m=0.05), flight)

    assert none.winglet_estimate is None
    for r in (blended, canted, raked, fence):
        assert r.winglet_estimate is not None
        assert r.winglet_estimate["provenance"] == "SEMI_EMPIRICAL_PRELIMINARY_ESTIMATE_NOT_CFD"
        assert r.winglet_estimate["cdi_reduction_pct"] > 0
        assert r.cl_cd > none.cl_cd
    assert blended.cl_cd > canted.cl_cd > raked.cl_cd
    assert blended.cl_cd > fence.cl_cd
    assert blended.cdi < none.cdi  # induced drag reduced


def test_high_mach_wave_drag_and_compressibility():
    from aerodynamics.solver import analyze
    from core.models import FlightCondition, WingDesign

    d = WingDesign.preset("Commercial")
    low = analyze(d, FlightCondition(150.0, 10000.0, 3.0))
    high = analyze(d, FlightCondition(300.0, 10000.0, 3.0))
    assert high.mach > 0.9
    assert low.cd_wave == pytest.approx(0.0)
    assert high.cd_wave > 0.0
    assert high.cd_wave > low.cd_wave
    assert high.cd > low.cd
    assert any("transonic" in w.lower() for w in high.warning_list)


def test_stalled_flag_at_extreme_alpha(uav_design, flight):
    from aerodynamics.solver import analyze

    r = analyze(uav_design, flight.clone(aoa_deg=25.0))
    assert r.stalled is True
    assert r.stall_margin_deg < 0
    assert r.cl < r.cl_max_wing


def test_atmosphere_affects_solver(uav_design):
    from aerodynamics.solver import analyze
    from core.models import FlightCondition

    low = analyze(uav_design, FlightCondition(20.0, 0.0, 5.0))
    high = analyze(uav_design, FlightCondition(20.0, 6000.0, 5.0))
    assert high.rho_kg_m3 < low.rho_kg_m3
    assert high.lift_n < low.lift_n
    # Same true airspeed but lower density -> lower Reynolds -> more profile drag tendency
    assert high.reynolds < low.reynolds


def test_geometry_metrics_match_hand_calc(uav_design, uav_result):
    from aerodynamics.solver import wing_area, aspect_ratio, mac_spanwise_position

    s = wing_area(2.0, 0.35, 0.21)
    assert s == pytest.approx(0.56)
    assert aspect_ratio(2.0, s) == pytest.approx(4.0 / 0.56)
    # trapezoid MAC = 2/3 * c_root * (1 + lam + lam^2)/(1 + lam)
    lam = 0.21 / 0.35
    mac = (2.0 / 3.0) * 0.35 * (1 + lam + lam ** 2) / (1 + lam)
    assert uav_result.mac_m == pytest.approx(mac, rel=1e-6)
    y = mac_spanwise_position(2.0, 0.35, 0.21)
    assert 0.0 < y < 1.0
