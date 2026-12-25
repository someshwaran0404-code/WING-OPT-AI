"""Triangulated surface mesh generation for wing + winglets, STL export."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import re
import struct

import numpy as np

from core.models import WingDesign
from airfoils.database import get_shape
from geometry.wing import WingGeometry


@dataclass
class TriMesh:
    vertices: np.ndarray                 # (N, 3) float64
    faces: np.ndarray                    # (M, 3) int32
    name: str = "wing"
    metadata: dict = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def n_triangles(self) -> int:
        return int(len(self.faces))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def signed_volume(self) -> float:
        v = self.vertices
        f = self.faces
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)

    def copy(self) -> "TriMesh":
        return TriMesh(self.vertices.copy(), self.faces.copy(), self.name, dict(self.metadata))

    def merged(self, other: "TriMesh", name: str | None = None) -> "TriMesh":
        offset = len(self.vertices)
        return TriMesh(
            vertices=np.vstack([self.vertices, other.vertices]),
            faces=np.vstack([self.faces, other.faces + offset]).astype(np.int32),
            name=name or self.name,
            metadata={**self.metadata, **other.metadata},
        )


def _orient_outward(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flip all faces if the closed shell has negative signed volume."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    vol = np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0
    if vol < 0:
        faces = faces[:, ::-1].copy()
    return faces.astype(np.int32)


def _clean_contour(shape) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(shape.x, dtype=float)
    y = np.asarray(shape.y, dtype=float)
    if len(x) > 3 and math.hypot(x[0] - x[-1], y[0] - y[-1]) < 1e-9:
        x, y = x[:-1], y[:-1]
    return x, y


def _tube_mesh(rings: list[np.ndarray], name: str) -> TriMesh:
    """Build a closed tube + end caps from a list of closed rings (M,3 each)."""
    m = len(rings[0])
    n = len(rings)
    verts = np.vstack(rings).astype(float)
    faces = []
    for i in range(n - 1):
        base_a = i * m
        base_b = (i + 1) * m
        for k in range(m):
            k2 = (k + 1) % m
            a, b, c, d = base_a + k, base_a + k2, base_b + k2, base_b + k
            faces.append((a, b, c))
            faces.append((a, c, d))
    # caps (fan around centroid)
    faces = np.array(faces, dtype=np.int32)
    # root cap
    c0 = rings[0].mean(axis=0)
    c1 = rings[-1].mean(axis=0)
    i0 = len(verts)
    verts = np.vstack([verts, c0, c1])
    cap = []
    for k in range(m):
        k2 = (k + 1) % m
        cap.append((i0, k2, k))
        cap.append((i0 + 1, (n - 1) * m + k, (n - 1) * m + k2))
    faces = np.vstack([faces, np.array(cap, dtype=np.int32)])
    faces = _orient_outward(verts, faces)
    return TriMesh(verts, faces, name=name)


def build_wing_mesh(design: WingDesign, n_span: int | None = None, n_chord: int = 60,
                    include_winglet: bool = True) -> TriMesh:
    """Generate a watertight triangulated surface for the wing (and winglets)."""
    design.validate()
    geo = WingGeometry(design)
    shape = get_shape(design.airfoil, n_points=n_chord)
    lx, ly = _clean_contour(shape)
    n_span = int(n_span or design.n_sections or 21)
    n_span = max(5, min(101, n_span))

    # cosine-clustered spanwise stations from left tip to right tip
    theta = np.linspace(0.0, math.pi, n_span)
    ys = -geo.semi_span * np.cos(theta)

    rings = []
    for y in ys:
        eta = abs(y) / geo.semi_span if geo.semi_span > 0 else 0.0
        side = 1 if y >= 0 else -1
        sec = geo.section(eta, side)
        # airfoil coordinates rotated by local twist about the quarter chord
        c = sec.chord
        xr = lx * c - 0.25 * c
        yr = ly * c
        if abs(sec.twist_deg) > 1e-12:
            a = math.radians(sec.twist_deg)
            ca, sa = math.cos(a), math.sin(a)
            x_rot = xr * ca + yr * sa
            y_rot = -xr * sa + yr * ca
            xr, yr = x_rot, y_rot
        ring = np.column_stack([
            sec.x_le + 0.25 * c + xr,
            np.full(len(lx), sec.y),
            sec.z_quarter + yr,
        ])
        rings.append(ring)

    mesh = _tube_mesh(rings, name=f"{design.name} wing")
    mesh.metadata = {
        "span_m": geo.span, "area_m2": geo.area, "airfoil": design.airfoil,
        "n_span_sections": n_span, "n_contour_points": int(len(lx)),
    }

    if include_winglet and geo.winglet["type"] != "none" and geo.winglet["height_m"] > 0:
        w_rings_all = geo.winglet_sections(n_stations=6, shape=shape)
        per_side = 6
        for side_idx, side in enumerate((-1, 1)):
            block = w_rings_all[side_idx * per_side:(side_idx + 1) * per_side]
            cleaned = []
            for ring in block:
                x, y = ring[:, 0], ring[:, 1]
                if math.hypot(x[0] - x[-1], y[0] - y[-1]) < 1e-9:
                    ring = ring[:-1]
                cleaned.append(ring)
            wm = _tube_mesh(cleaned, name="winglet")
            mesh = mesh.merged(wm, name=mesh.name)
    return mesh


def rotate_mesh(mesh: TriMesh, pitch_deg: float = 0.0, axis: str = "y",
                origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> TriMesh:
    """Rotate mesh vertices. Positive pitch = nose-up (LE up, TE down)."""
    if abs(pitch_deg) < 1e-12:
        return mesh.copy()
    a = math.radians(pitch_deg)
    ca, sa = math.cos(a), math.sin(a)
    v = mesh.vertices - np.array(origin)
    if axis == "y":
        x = v[:, 0] * ca + v[:, 2] * sa
        z = -v[:, 0] * sa + v[:, 2] * ca
        v = np.column_stack([x, v[:, 1], z])
    elif axis == "z":
        x = v[:, 0] * ca - v[:, 1] * sa
        y = v[:, 0] * sa + v[:, 1] * ca
        v = np.column_stack([x, y, v[:, 2]])
    else:
        raise ValueError("axis must be 'y' or 'z'")
    return TriMesh(v + np.array(origin), mesh.faces.copy(), mesh.name, dict(mesh.metadata))


# ---------------------------------------------------------------------------
# Exporters
# ---------------------------------------------------------------------------
def export_stl(mesh: TriMesh, path: str | Path, binary: bool = True) -> Path:
    """Write a binary (default) or ASCII STL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = mesh.vertices
    f = mesh.faces
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    normals = normals / lengths
    if binary:
        header = f"WING-OPT AI {mesh.name}".encode("ascii", errors="replace")[:80].ljust(80, b" ")
        with path.open("wb") as fh:
            fh.write(header)
            fh.write(struct.pack("<I", len(f)))
            for i in range(len(f)):
                fh.write(struct.pack(
                    "<12fH", *normals[i], *v0[i], *v1[i], *v2[i], 0
                ))
    else:
        with path.open("w", encoding="ascii") as fh:
            fh.write(f"solid {mesh.name}\n")
            for i in range(len(f)):
                fh.write(f"  facet normal {normals[i][0]:.6e} {normals[i][1]:.6e} {normals[i][2]:.6e}\n")
                fh.write("    outer loop\n")
                for p in (v0[i], v1[i], v2[i]):
                    fh.write(f"      vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}\n")
                fh.write("    endloop\n  endfacet\n")
            fh.write(f"endsolid {mesh.name}\n")
    return path


def read_stl_triangle_count(path: str | Path) -> int:
    """Return the triangle count of a binary or ASCII STL file (utility + tests)."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) >= 15 and data.lstrip()[:5].lower() == b"solid":
        head = data[:4096].lower()
        if b"facet" in head and (b"endsolid" in data.lower() or b"facet normal" in head):
            return len(re.findall(rb"facet\s+normal", data, flags=re.IGNORECASE))
    if len(data) < 84:
        raise ValueError(f"'{path}' is too small to be an STL file.")
    # Binary STL: 80-byte header, uint32 little-endian triangle count, 50 bytes per triangle.
    return int(struct.unpack("<I", data[80:84])[0])


def export_obj(mesh: TriMesh, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as fh:
        fh.write(f"# WING-OPT AI mesh: {mesh.name}\n")
        fh.write(f"o {mesh.name.replace(' ', '_')}\n")
        for v in mesh.vertices:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in mesh.faces:
            fh.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")
    return path


def export_step_cadquery(design: WingDesign, path: str | Path, include_winglet: bool = False) -> Path:
    """Optional STEP export via CadQuery (requires the optional 'cadquery' package)."""
    try:
        import cadquery as cq  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "STEP export requires the optional CadQuery package. Install it with "
            "'pip install cadquery' (heavy dependency) or use STL export instead."
        ) from exc
    from airfoils.database import get_shape
    geo = WingGeometry(design)
    shape = get_shape(design.airfoil, n_points=40)
    n_sec = max(7, min(21, design.n_sections))
    sections_eta = np.linspace(0.0, 1.0, n_sec)
    for side in (-1, 1):
        wires = []
        for eta in sections_eta:
            sec = geo.section(eta, side)
            x, y = shape.scaled(chord=sec.chord, twist_deg=sec.twist_deg)
            pts = [(sec.x_le + float(xi), sec.y, sec.z_quarter + float(yi)) for xi, yi in zip(x, y)]
            if len(pts) > 2 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][2] - pts[-1][2]) > 1e-9:
                pts.append(pts[0])
            wire = cq.Wire.makePolygon([cq.Vector(*p) for p in pts], close=True)
            wires.append(cq.Workplane("XZ").add(wire))
        cq.Workplane("XY").add(cq.Solid.makeLoft([w.val() for w in wires]))
    # NOTE: STEP export is experimental; STL is the validated export path.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raise RuntimeError("CadQuery STEP export is experimental and disabled in this build; use STL/OBJ export.")


def pyvista_polydata(mesh: TriMesh):
    """Convert a TriMesh to a pyvista.PolyData (optional dependency)."""
    try:
        import pyvista as pv  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("PyVista is not available in this environment.") from exc
    faces = np.hstack([np.full((len(mesh.faces), 1), 3, dtype=np.int32), mesh.faces.astype(np.int32)])
    return pv.PolyData(mesh.vertices, faces.ravel())
