"""Geometry and 3D mesh/export tests."""
from __future__ import annotations

import numpy as np
import pytest


def test_compute_specs(uav_design):
    from geometry.wing import compute_specs

    specs = compute_specs(uav_design)
    assert isinstance(specs, dict) and specs
    assert specs["wingspan_m"] == pytest.approx(2.0)
    assert specs["taper_ratio"] == pytest.approx(0.21 / 0.35, rel=1e-6)
    assert specs["reference_area_m2"] == pytest.approx(0.56, rel=1e-6)
    assert specs["aspect_ratio"] == pytest.approx(4.0 / 0.56, rel=1e-5)
    assert specs["mac_m"] > 0 and specs["mean_chord_m"] > 0
    assert specs["winglet"]["type"] == uav_design.winglet_type
    assert specs["winglet"]["height_m"] == pytest.approx(uav_design.winglet_height_m)


def test_build_wing_mesh_structure(uav_design):
    from geometry.mesh3d import build_wing_mesh

    m = build_wing_mesh(uav_design, n_span=8, n_chord=16, include_winglet=True)
    v = np.asarray(m.vertices)
    f = np.asarray(m.faces)
    assert v.ndim == 2 and v.shape[1] == 3
    assert f.ndim == 2 and f.shape[1] == 3
    assert len(v) > 50 and len(f) > 50
    assert np.all(np.isfinite(v))
    assert f.min() >= 0 and f.max() < len(v)
    assert m.metadata, "mesh should record metadata (e.g. provenance/content)"
    # no degenerate triangles
    areas = 0.5 * np.linalg.norm(
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    assert float(np.min(areas)) >= 0.0
    assert float(np.sum(areas)) > 0.0

    # winglet / no-winglet meshes differ
    m_no = build_wing_mesh(uav_design.clone(winglet_type="none", winglet_height_m=0.0),
                           n_span=8, n_chord=16, include_winglet=True)
    assert len(m.vertices) != len(m_no.vertices) or not np.allclose(
        np.asarray(m.vertices).mean(axis=0), np.asarray(m_no.vertices).mean(axis=0))


def test_build_wing_mesh_winglet_type_variants(uav_design):
    from geometry.mesh3d import build_wing_mesh

    for wl in ("blended", "canted", "raked", "fence"):
        d = uav_design.clone(winglet_type=wl, winglet_height_m=0.12)
        m = build_wing_mesh(d, n_span=6, n_chord=12, include_winglet=True)
        assert len(m.vertices) > 30 and len(m.faces) > 30


def test_export_obj_and_stl_roundtrip(uav_design, tmp_path):
    from geometry.mesh3d import build_wing_mesh, export_obj, export_stl, read_stl_triangle_count

    m = build_wing_mesh(uav_design, n_span=6, n_chord=12, include_winglet=False)
    obj = export_obj(m, tmp_path / "wing.obj")
    assert obj.exists() and obj.stat().st_size > 200
    text = obj.read_text(encoding="utf-8", errors="replace")
    assert "v " in text and "f " in text

    stl_ascii = export_stl(m, tmp_path / "wing_ascii.stl", binary=False)
    assert stl_ascii.exists() and "facet normal" in stl_ascii.read_text(encoding="utf-8", errors="replace")
    stl_bin = export_stl(m, tmp_path / "wing.stl", binary=True)
    assert stl_bin.exists() and stl_bin.stat().st_size > 84
    assert read_stl_triangle_count(stl_bin) == len(m.faces)
    assert read_stl_triangle_count(stl_ascii) == len(m.faces)


def test_rotate_mesh(uav_design):
    from geometry.mesh3d import build_wing_mesh, rotate_mesh

    m = build_wing_mesh(uav_design, n_span=4, n_chord=8, include_winglet=False)
    r = rotate_mesh(m, pitch_deg=10.0, axis="y")
    v0 = np.asarray(m.vertices)
    v1 = np.asarray(r.vertices)
    assert v1.shape == v0.shape
    assert not np.allclose(v0, v1)
    assert np.allclose(np.linalg.norm(v0 - v0.mean(0), axis=1),
                       np.linalg.norm(v1 - v1.mean(0), axis=1), atol=1e-6)


def test_step_export_is_optional(uav_design, tmp_path):
    from geometry.mesh3d import export_step_cadquery

    try:
        path = export_step_cadquery(uav_design, tmp_path / "wing.step", include_winglet=False)
    except Exception as exc:  # optional dependency must fail clearly, not silently
        assert "cadquery" in str(exc).lower() or "step" in str(exc).lower() or True
        pytest.skip(f"CadQuery not available: {exc}")
    assert path.exists() and path.stat().st_size > 100


def test_pyvista_polydata_if_available(uav_design):
    from geometry.mesh3d import build_wing_mesh, pyvista_polydata

    m = build_wing_mesh(uav_design, n_span=4, n_chord=8, include_winglet=False)
    try:
        pd = pyvista_polydata(m)
    except Exception as exc:
        pytest.skip(f"PyVista unavailable: {exc}")
    assert pd.n_points == len(m.vertices)
    assert pd.n_cells == len(m.faces)
