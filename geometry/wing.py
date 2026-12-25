"""Parametric wing geometry: planform, sections, winglets and specifications.

Coordinate convention (used for meshing, STL and CFD):
    x : streamwise, positive aft (leading edge near x = 0)
    y : spanwise, positive toward the right wingtip
    z : vertical, positive up
All dimensions in metres, angles in degrees.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import numpy as np

from core.models import WingDesign
from core.constants import G0, WINGLET_TYPES
from airfoils.naca import AirfoilShape
from airfoils.database import get_shape, get_properties


@dataclass
class WingSection:
    eta: float            # |y| / (b/2) in [0, 1]
    side: int             # -1 left, +1 right, 0 centre
    y: float
    chord: float
    x_le: float
    x_quarter: float
    z_quarter: float
    twist_deg: float
    airfoil: str

    def to_dict(self) -> dict:
        return asdict(self)


class WingGeometry:
    """Computed geometric properties of a WingDesign."""

    def __init__(self, design: WingDesign):
        self.design = design
        b = float(design.span_m)
        cr = float(design.root_chord_m)
        ct = float(design.tip_chord_m)
        lam = ct / cr if cr > 0 else 0.0
        s = b / 2.0

        self.span = b
        self.semi_span = s
        self.root_chord = cr
        self.tip_chord = ct
        self.taper_ratio = lam
        self.area = 0.5 * (cr + ct) * b
        self.aspect_ratio = b * b / self.area if self.area > 0 else 0.0
        self.mac = (2.0 / 3.0) * cr * (1.0 + lam + lam * lam) / (1.0 + lam)
        self.y_mac = (b / 6.0) * (1.0 + 2.0 * lam) / (1.0 + lam)
        if abs(1.0 - lam) < 1e-6:
            self.y_mac = b / 4.0
        self.mean_chord = (cr + ct) / 2.0
        self.wing_loading = design.mass_kg * G0 / self.area if self.area > 0 else 0.0

        sweep = float(design.sweep_deg)
        self.sweep_quarter_deg = sweep
        self.x_qc_root = 0.25 * cr
        self.x_qc_tip = self.x_qc_root + s * math.tan(math.radians(sweep))
        self.x_le_root = self.x_qc_root - 0.25 * cr
        self.x_le_tip = self.x_qc_tip - 0.25 * ct
        # Leading-edge and half-chord sweep
        self.sweep_le_deg = math.degrees(math.atan2(self.x_le_tip - self.x_le_root, s)) if s > 0 else 0.0
        x_hc_root = self.x_qc_root + 0.25 * cr
        x_hc_tip = self.x_qc_tip + 0.25 * ct
        self.sweep_half_deg = math.degrees(math.atan2(x_hc_tip - x_hc_root, s)) if s > 0 else 0.0

        self.dihedral_deg = float(design.dihedral_deg)
        self.dihedral_tip_z = s * math.tan(math.radians(self.dihedral_deg))
        self.twist_tip_deg = float(design.twist_deg)

        # Winglet geometry summary
        self.winglet = self._winglet_summary()

        # Rough wetted-area and volume estimates for conceptual sizing.
        # Wetted area uses 2.0 x planform (typical exposed wing ratio ~2.0-2.05)
        # adjusted for thickness via an equivalent flat-plate perimeter ratio.
        try:
            shape = get_shape(design.airfoil)
            perimeter = float(np.sum(np.hypot(np.diff(shape.x), np.diff(shape.y))))
            thickness = float(get_properties(design.airfoil).thickness_ratio)
        except Exception:
            perimeter, thickness = 2.05, 0.12
        self.section_perimeter_ratio = max(2.0, perimeter)   # wetted perimeter / chord
        self.wetted_area = self.area * self.section_perimeter_ratio
        self.winglet_wetted_area = self.winglet["wetted_area_m2"]
        self.total_wetted_area = self.wetted_area + self.winglet_wetted_area
        # Internal volume estimate: integral of section area * dy (rectangular-ish)
        # section area approximate = 0.685 * t/c * c^2 (7-point integration result)
        vol = 0.685 * thickness * self.area * 0.5 * (cr + ct) * (1 + lam + lam * lam) / (3 * (cr + ct) / 2) * 2.0
        self.internal_volume_estimate = float(max(0.0, vol))
        self.mass_note = "Wing structural weight is NOT computed (requires structural analysis)."

    # ------------------------------------------------------------------ basics
    def chord_at(self, eta: float) -> float:
        return self.root_chord + (self.tip_chord - self.root_chord) * abs(float(eta))

    def x_le_at(self, eta: float) -> float:
        c = self.chord_at(eta)
        return self.x_qc_root + abs(float(eta)) * self.semi_span * math.tan(math.radians(self.sweep_quarter_deg)) - 0.25 * c

    def z_at(self, eta: float) -> float:
        return abs(float(eta)) * self.dihedral_tip_z

    def twist_at(self, eta: float) -> float:
        return self.twist_tip_deg * abs(float(eta))

    def quarter_chord_at(self, eta: float, side: int = 1) -> np.ndarray:
        eta = abs(float(eta))
        y = side * eta * self.semi_span
        x = self.x_qc_root + eta * self.semi_span * math.tan(math.radians(self.sweep_quarter_deg))
        z = eta * self.dihedral_tip_z
        return np.array([x, y, z], dtype=float)

    def section(self, eta: float, side: int = 1) -> WingSection:
        eta = abs(float(eta))
        c = self.chord_at(eta)
        qc = self.quarter_chord_at(eta, side)
        return WingSection(
            eta=eta, side=side, y=qc[1], chord=c, x_le=qc[0] - 0.25 * c,
            x_quarter=float(qc[0]), z_quarter=float(qc[2]),
            twist_deg=self.twist_at(eta), airfoil=self.design.airfoil,
        )

    # ------------------------------------------------------------- winglet
    def _winglet_summary(self) -> dict[str, Any]:
        d = self.design
        wtype = d.winglet_type if d.winglet_type in WINGLET_TYPES else "none"
        h = float(d.winglet_height_m) if wtype != "none" else 0.0
        cant = float(d.winglet_cant_deg)
        cr = self.root_chord
        if wtype == "none" or h <= 0:
            return {
                "type": "none", "label": WINGLET_TYPES["none"], "height_m": 0.0,
                "cant_deg": cant, "toe_deg": float(d.winglet_toe_deg),
                "sweep_deg": float(d.winglet_sweep_deg), "taper": float(d.winglet_taper),
                "root_chord_m": 0.0, "tip_chord_m": 0.0, "planform_area_m2": 0.0,
                "wetted_area_m2": 0.0, "height_projected_m": 0.0, "span_extension_m": 0.0,
                "tip_y_m": self.semi_span, "tip_z_m": self.dihedral_tip_z,
            }
        # Winglet root chord sized from wing tip chord (typical 60-90%)
        if wtype == "raked":
            rc = self.tip_chord * 0.9
            plan_area = 0.5 * (rc + rc * d.winglet_taper) * h * 0.5
        elif wtype == "fence":
            rc = min(h, 0.15 * cr)
            plan_area = 0.5 * rc * rc * 0.12
        else:
            rc = self.tip_chord * 0.85
            plan_area = 0.5 * (rc + rc * float(d.winglet_taper)) * h
        cant_r = math.radians(max(0.0, min(90.0, cant)))
        span_ext = h * math.sin(cant_r)
        height_proj = h * math.cos(cant_r)
        wetted = plan_area * 2.05
        return {
            "type": wtype, "label": WINGLET_TYPES.get(wtype, wtype), "height_m": h,
            "cant_deg": cant, "toe_deg": float(d.winglet_toe_deg),
            "sweep_deg": float(d.winglet_sweep_deg), "taper": float(d.winglet_taper),
            "root_chord_m": rc, "tip_chord_m": rc * float(d.winglet_taper),
            "planform_area_m2": plan_area, "wetted_area_m2": wetted,
            "height_projected_m": height_proj, "span_extension_m": span_ext,
            "tip_y_m": self.semi_span + span_ext * (1 if wtype != "fence" else 0.0),
            "tip_z_m": self.dihedral_tip_z + height_proj,
        }

    # -------------------------------------------------------- 3D coordinates
    def local_airfoil_points(self, eta: float, side: int, shape: AirfoilShape,
                             chord: float | None = None) -> np.ndarray:
        """Return 3D points of the airfoil contour at span station eta.

        Shape is returned as an (M, 3) array ordered TE-upper -> LE -> TE-lower.
        """
        c = self.chord_at(eta) if chord is None else chord
        sec = self.section(eta, side)
        x, y = shape.scaled(chord=c, twist_deg=sec.twist_deg)
        pts = np.empty((len(x), 3))
        pts[:, 0] = sec.x_le + x
        pts[:, 1] = sec.y
        pts[:, 2] = sec.z_quarter + y
        return pts

    def winglet_sections(self, n_stations: int = 6, shape: AirfoilShape | None = None) -> list[np.ndarray]:
        """Return 3D contour rings for the winglet(s) on both wingtips."""
        w = self.winglet
        if w["type"] == "none" or w["height_m"] <= 0:
            return []
        shape = shape or get_shape(self.design.airfoil)
        h = w["height_m"]
        cant_r = math.radians(w["cant_deg"])
        sweep_r = math.radians(w["sweep_deg"])
        toe_r = math.radians(w["toe_deg"])
        rings: list[np.ndarray] = []
        for side in (-1, 1):
            tip_qc = self.quarter_chord_at(1.0, side)
            # winglet axis (from the wing tip outward/upward)
            axis = np.array([0.0, side * math.sin(cant_r), math.cos(cant_r)])
            # airfoil "normal" direction (thickness/camber direction)
            e_n = np.array([0.0, -side * math.cos(cant_r), math.sin(cant_r)])
            for k in range(n_stations):
                f = k / (n_stations - 1)
                c_w = w["root_chord_m"] + (w["tip_chord_m"] - w["root_chord_m"]) * f
                if w["type"] == "fence":
                    f_eff = 0.0
                else:
                    f_eff = f
                origin = tip_qc + f_eff * h * axis + f_eff * h * math.tan(sweep_r) * np.array([1.0, 0.0, 0.0])
                origin = origin + f_eff * h * math.tan(toe_r) * np.array([0.0, -side, 0.0])
                x_af, y_af = shape.x, shape.y
                ring = np.empty((len(x_af), 3))
                xrel = (x_af - 0.25) * c_w
                yrel = y_af * c_w
                ring[:, 0] = origin[0] + 0.25 * c_w + xrel
                ring[:, 1] = origin[1] + yrel * e_n[1] + (0.0 if w["type"] != "fence" else 0.0)
                ring[:, 2] = origin[2] + yrel * e_n[2]
                rings.append(ring)
        return rings

    # ------------------------------------------------------------- planform
    def planform_polygon(self, n: int = 41) -> np.ndarray:
        """Top-view planform outline (x, y) including winglet span projection."""
        eta = np.linspace(0.0, 1.0, n)
        xs_right_le = np.array([self.x_le_at(e) for e in eta])
        xs_right_te = xs_right_le + np.array([self.chord_at(e) for e in eta])
        ys = eta * self.semi_span
        right = np.column_stack([np.r_[xs_right_le, xs_right_te[::-1]], np.r_[ys, ys[::-1]]])
        left = right.copy()
        left[:, 1] *= -1.0
        # Start at right tip LE -> root LE -> left tip LE -> left TE -> root TE -> right TE
        left_le = np.column_stack([xs_right_le[::-1][::-1], -ys])  # placeholder ordering replaced below
        pts = []
        for i in range(n - 1, -1, -1):               # right LE from tip to root
            pts.append((xs_right_le[i], ys[i]))
        for i in range(0, n):                         # left LE from root to tip
            pts.append((xs_right_le[i], -ys[i]))
        for i in range(n - 1, -1, -1):                # left TE from tip to root
            pts.append((xs_right_te[i], -ys[i]))
        for i in range(0, n):                         # right TE from root to tip
            pts.append((xs_right_te[i], ys[i]))
        return np.array(pts, dtype=float)

    def front_view_points(self, n: int = 41) -> np.ndarray:
        """Front-view outline (y, z) of the wing including dihedral and winglet."""
        pts = []
        # upper/lower surface collapsed to the chord plane (thin outline)
        for i in range(n):
            eta = i / (n - 1)
            pts.append((-self.semi_span * eta, self.dihedral_tip_z * eta))
        if self.winglet["type"] != "none" and self.winglet["height_m"] > 0:
            w = self.winglet
            pts.append((-w["tip_y_m"], w["tip_z_m"]))
            pts.append((w["tip_y_m"], w["tip_z_m"]))
        for i in range(n - 1, -1, -1):
            eta = i / (n - 1)
            pts.append((self.semi_span * eta, self.dihedral_tip_z * eta))
        return np.array(pts, dtype=float)

    def side_view_points(self, n: int = 21) -> np.ndarray:
        """Side-view outline (x, z) at the root section (airfoil thickness included)."""
        try:
            shape = get_shape(self.design.airfoil)
        except Exception:
            return np.array([[self.x_le_root, 0.0], [self.x_le_root + self.root_chord, 0.0]])
        x, y = shape.scaled(chord=self.root_chord, twist_deg=0.0)
        return np.column_stack([self.x_le_root + x, y])

    # ------------------------------------------------------------ reporting
    def specs_dict(self) -> dict[str, Any]:
        return {
            "aircraft_class": self.design.aircraft_class,
            "airfoil": self.design.airfoil,
            "wingspan_m": self.span,
            "root_chord_m": self.root_chord,
            "tip_chord_m": self.tip_chord,
            "taper_ratio": self.taper_ratio,
            "reference_area_m2": self.area,
            "aspect_ratio": self.aspect_ratio,
            "mac_m": self.mac,
            "y_mac_m": self.y_mac,
            "mean_chord_m": self.mean_chord,
            "sweep_quarter_chord_deg": self.sweep_quarter_deg,
            "sweep_le_deg": self.sweep_le_deg,
            "sweep_half_chord_deg": self.sweep_half_deg,
            "dihedral_deg": self.dihedral_deg,
            "dihedral_tip_height_m": self.dihedral_tip_z,
            "twist_tip_deg": self.twist_tip_deg,
            "x_le_root_m": self.x_le_root,
            "x_le_tip_m": self.x_le_tip,
            "mass_kg": self.design.mass_kg,
            "wing_loading_n_m2": self.wing_loading,
            "wetted_area_estimate_m2": self.wetted_area,
            "winglet_wetted_area_m2": self.winglet_wetted_area,
            "total_wetted_area_m2": self.total_wetted_area,
            "internal_volume_estimate_m3": self.internal_volume_estimate,
            "winglet": self.winglet,
        }


def compute_specs(design: WingDesign) -> dict[str, Any]:
    return WingGeometry(design).specs_dict()
