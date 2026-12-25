"""Airfoil geometry generators and coordinate-file utilities.

Implements the standard NACA 4-digit and 5-digit (e.g. 23012) thickness /
camber-line equations, loads bundled real NACA 64-series coordinates obtained
from the UIUC Airfoil Coordinates Database, and supports importing custom
coordinate files (Selig .dat and CSV).

All generated profiles are inviscid geometry definitions; aerodynamic
properties are preliminary estimates handled in ``airfoils.database``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import csv
import math
import re

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass
class AirfoilShape:
    name: str
    x: np.ndarray            # closed contour, TE -> upper -> LE -> lower -> TE
    y: np.ndarray
    upper_x: np.ndarray
    upper_y: np.ndarray
    lower_x: np.ndarray
    lower_y: np.ndarray
    thickness_ratio: float
    max_camber: float
    camber_position: float
    source: str = "generated"
    description: str = ""

    def scaled(self, chord: float = 1.0, twist_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates scaled to chord, rotated by twist about the quarter-chord."""
        x = self.x * chord - 0.25 * chord
        y = self.y * chord
        if abs(twist_deg) > 1e-12:
            a = math.radians(twist_deg)
            ca, sa = math.cos(a), math.sin(a)
            xr = x * ca - y * sa + 0.25 * chord
            yr = x * sa + y * ca
            return xr, yr
        return x + 0.25 * chord, y

    def as_array(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])


# ---------------------------------------------------------------------------
# NACA 4-digit
# ---------------------------------------------------------------------------
def _thickness(x: np.ndarray, t: float, closed_te: bool = True) -> np.ndarray:
    c4 = -0.1036 if closed_te else -0.1015
    return 5.0 * t * (
        0.2969 * np.sqrt(np.maximum(x, 0.0))
        - 0.1260 * x
        - 0.3516 * x ** 2
        + 0.2843 * x ** 3
        + c4 * x ** 4
    )


def _camber_4digit(x: np.ndarray, m: float, p: float):
    """Return camber line yc and slope dyc/dx for a 4-digit airfoil."""
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m <= 0 or p <= 0 or p >= 1:
        return yc, dyc
    front = x < p
    yc[front] = m / p ** 2 * (2.0 * p * x[front] - x[front] ** 2)
    dyc[front] = 2.0 * m / p ** 2 * (p - x[front])
    back = ~front
    yc[back] = m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x[back] - x[back] ** 2)
    dyc[back] = 2.0 * m / (1.0 - p) ** 2 * (p - x[back])
    return yc, dyc


def naca_4digit(code: str, n_points: int = 100) -> AirfoilShape:
    """Generate a NACA 4-digit airfoil (e.g. '2412', '0012').

    ``n_points`` is the number of points per surface (cosine spacing).
    """
    digits = re.sub(r"[^0-9]", "", code)
    if len(digits) != 4:
        raise ValueError(f"'{code}' is not a valid NACA 4-digit designation.")
    m = int(digits[0]) / 100.0
    p = int(digits[1]) / 10.0
    t = int(digits[2:]) / 100.0
    if t <= 0.01 or t > 0.30:
        raise ValueError("NACA 4-digit thickness must be between 1% and 30% chord.")
    if m > 0 and not (0.05 <= p <= 0.95):
        raise ValueError("NACA 4-digit camber position must be between 5% and 95% chord.")
    n = max(20, int(n_points))
    beta = np.linspace(0.0, math.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = _thickness(x, t, closed_te=True)
    yt[0] = 0.0
    yc, dyc = _camber_4digit(x, m, p)
    theta = np.arctan(dyc)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)
    # Contour: upper TE -> LE -> lower TE (cosine points reversed on lower)
    x = np.concatenate([xu[::-1], xl[1:]])
    y = np.concatenate([yu[::-1], yl[1:]])
    return AirfoilShape(
        name=f"NACA {digits}",
        x=x, y=y,
        upper_x=xu, upper_y=yu, lower_x=xl, lower_y=yl,
        thickness_ratio=t, max_camber=m, camber_position=p if m > 0 else 0.0,
        source="generated: NACA 4-digit equations",
        description=f"NACA {digits} (max camber {m*100:.1f}% at {p*100:.0f}% chord, thickness {t*100:.1f}%)",
    )


# ---------------------------------------------------------------------------
# NACA 5-digit (230xx series) - standard camber line constants
# ---------------------------------------------------------------------------
_FIVE_DIGIT_CAMBER = {
    # first two digits -> (m, k1, design_cl, reflex)
    "21": (0.1533, 4.538, 0.1),
    "23": (0.2025, 15.957, 0.3),
    "24": (0.2900, 34.162, 0.4),
    "25": (0.3900, 48.315, 0.5),
}


def naca_5digit(code: str, n_points: int = 100) -> AirfoilShape:
    """Generate a NACA 5-digit non-reflexed airfoil (e.g. '23012')."""
    digits = re.sub(r"[^0-9]", "", code)
    if len(digits) != 5:
        raise ValueError(f"'{code}' is not a valid NACA 5-digit designation.")
    key = digits[:2]
    if key not in _FIVE_DIGIT_CAMBER:
        raise ValueError(f"NACA 5-digit series '{code}' is not supported (use 23012, 23015, ...).")
    t = int(digits[2:]) / 100.0
    m, k1, design_cl = _FIVE_DIGIT_CAMBER[key]
    n = max(20, int(n_points))
    beta = np.linspace(0.0, math.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = _thickness(x, t, closed_te=True)
    yt[0] = 0.0

    # Standard 5-digit mean line: yc = k1/6 * (x^3 - 3 m x^2 + m^2 (3-m) x) for x<m
    yc = np.where(
        x < m,
        k1 / 6.0 * (x ** 3 - 3.0 * m * x ** 2 + m ** 2 * (3.0 - m) * x),
        k1 * m ** 3 / 6.0 * (1.0 - x),
    )
    dyc = np.where(
        x < m,
        k1 / 6.0 * (3.0 * x ** 2 - 6.0 * m * x + m ** 2 * (3.0 - m)),
        -k1 * m ** 3 / 6.0,
    )
    theta = np.arctan(dyc)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)
    xc = np.concatenate([xu[::-1], xl[1:]])
    yc_contour = np.concatenate([yu[::-1], yl[1:]])
    return AirfoilShape(
        name=f"NACA {digits}",
        x=xc, y=yc_contour,
        upper_x=xu, upper_y=yu, lower_x=xl, lower_y=yl,
        thickness_ratio=t,
        max_camber=float(np.max(yc)),
        camber_position=float(x[int(np.argmax(yc))]),
        source="generated: NACA 5-digit equations (Abbott & von Doenhoff)",
        description=f"NACA {digits} (design CL {design_cl:.1f}, thickness {t*100:.1f}%)",
    )


# ---------------------------------------------------------------------------
# Coordinate import / 6-series database files
# ---------------------------------------------------------------------------
def _resample_shape(name: str, x: np.ndarray, y: np.ndarray, source: str, description: str = "") -> AirfoilShape:
    """Build an AirfoilShape from a closed contour (any ordering)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 10:
        raise ValueError("An airfoil contour needs at least 10 coordinate points.")
    # Remove duplicate consecutive points
    keep = np.ones(len(x), dtype=bool)
    keep[1:] = (np.abs(np.diff(x)) + np.abs(np.diff(y))) > 1e-10
    x, y = x[keep], y[keep]
    if len(x) < 10:
        raise ValueError("Airfoil contour has too few distinct points.")
    # Close the contour if needed
    if abs(x[0] - x[-1]) + abs(y[0] - y[-1]) > 1e-6:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
    # Normalize to unit chord
    x_min, x_max = float(np.min(x)), float(np.max(x))
    chord = x_max - x_min
    if chord <= 0:
        raise ValueError("Airfoil coordinates have zero chord length.")
    x = (x - x_min) / chord
    y = y / chord
    le = int(np.argmin(x))
    # Split the closed contour at the leading edge into the two branches.
    branches = []
    for bx, by in ((x[: le + 1], y[: le + 1]), (x[le:], y[le:])):
        order = np.argsort(bx)
        sx, sy = bx[order], by[order]
        gx, inv = np.unique(np.round(sx, 8), return_inverse=True)
        gy = np.zeros_like(gx)
        for k in range(len(gx)):
            gy[k] = sy[inv == k].mean()
        branches.append((gx, gy))

    def _poly_integral(gx, gy):
        return float(np.trapezoid(gy, gx))

    # The upper surface lies above the lower surface on average.
    if _poly_integral(*branches[0]) >= _poly_integral(*branches[1]):
        (ux, uy), (lx, ly) = branches
    else:
        (lx, ly), (ux, uy) = branches
    xg = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 120)))
    yu_g = np.interp(xg, ux, uy)
    yl_g = np.interp(xg, lx, ly)
    thick = float(np.max(yu_g - yl_g))
    camber_line = 0.5 * (yu_g + yl_g)
    camber = float(np.max(camber_line))
    camber_pos = 0.0 if camber < 1e-4 else float(xg[int(np.argmax(camber_line))])
    return AirfoilShape(
        name=name, x=x, y=y,
        upper_x=ux, upper_y=uy, lower_x=lx, lower_y=ly,
        thickness_ratio=thick, max_camber=camber, camber_position=camber_pos,
        source=source, description=description,
    )


def load_coordinate_file(path: str | Path, name: str | None = None) -> AirfoilShape:
    """Import an airfoil from a Selig .dat or CSV (x,y) coordinate file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Airfoil file not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Airfoil file is empty.")
    header_name = None
    xs, ys = [], []
    header_consumed = False
    for ln in lines:
        if ln.startswith("#") or ln.startswith("//"):
            continue
        parts = re.split(r"[,\s;]+", ln)
        try:
            vals = [float(p) for p in parts[:2]]
            if len(vals) == 2 and all(math.isfinite(v) for v in vals):
                # Skip a possible plain header line "x,y"
                if not header_consumed and not xs and len(parts) > 1 and _looks_like_header(parts[0]):
                    header_consumed = True
                    continue
                xs.append(vals[0])
                ys.append(vals[1])
                header_consumed = True
                continue
        except ValueError:
            pass
        if not xs and header_name is None:
            header_name = ln
            header_consumed = True
    if len(xs) < 10:
        raise ValueError(
            "Could not read at least 10 coordinate pairs. Expected a Selig .dat "
            "(name line then 'x y' rows) or CSV with x,y columns."
        )
    final_name = name or header_name or path.stem
    return _resample_shape(
        name=final_name, x=np.array(xs), y=np.array(ys),
        source=f"imported: {path.name}",
        description=f"Custom airfoil imported from {path.name}",
    )


def _looks_like_header(token: str) -> bool:
    try:
        float(token)
        return False
    except ValueError:
        return True


def load_dat_file(path: str | Path, name: str | None = None) -> AirfoilShape:
    """Load a UIUC/Selig-format .dat airfoil file."""
    path = Path(path)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    header = None
    xs, ys = [], []
    for ln in lines:
        if ln.startswith("#"):
            continue
        parts = ln.replace(",", " ").split()
        if len(parts) >= 2:
            try:
                xv, yv = float(parts[0]), float(parts[1])
            except ValueError:
                if not xs and header is None:
                    header = ln
                continue
            xs.append(xv)
            ys.append(yv)
    if len(xs) < 10:
        raise ValueError(f"No usable coordinates found in {path.name}.")
    title = name or (header.title() if header else path.stem)
    # Normalise UIUC names like "NACA 6412" -> "NACA 64-212"
    return _resample_shape(title, np.array(xs), np.array(ys), source=f"UIUC coordinates: {path.name}",
                           description=f"Real coordinate file: {header or path.name}")


def export_coordinates_csv(shape: AirfoilShape, path: str | Path, chord: float = 1.0) -> Path:
    """Export closed contour coordinates (upper TE -> LE -> lower TE) to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["# airfoil", shape.name, "chord_m", chord])
        writer.writerow(["x_m", "y_m", "x_over_c", "y_over_c", "surface"])
        n_upper = len(shape.upper_x)
        # Closed contour: upper from TE to LE then lower from LE to TE
        for i in range(n_upper - 1, -1, -1):
            writer.writerow([shape.upper_x[i] * chord, shape.upper_y[i] * chord,
                             shape.upper_x[i], shape.upper_y[i], "upper"])
        for i in range(1, len(shape.lower_x)):
            writer.writerow([shape.lower_x[i] * chord, shape.lower_y[i] * chord,
                             shape.lower_x[i], shape.lower_y[i], "lower"])
    return path


def build_shape(identifier: str, n_points: int = 100) -> AirfoilShape:
    """Build an AirfoilShape from a designation such as 'NACA 2412'."""
    ident = identifier.strip().upper()
    if ident in ("NACA 64-212", "NACA 6412", "NACA 64(2)-212"):
        return load_dat_file(DATA_DIR / "naca6412.dat", name="NACA 64-212")
    if ident in ("NACA 64A-010", "NACA 64A010"):
        return load_dat_file(DATA_DIR / "naca64a010.dat", name="NACA 64A-010")
    digits = re.sub(r"[^0-9]", "", ident)
    if ident.startswith("NACA") and len(digits) == 4:
        return naca_4digit(digits, n_points)
    if ident.startswith("NACA") and len(digits) == 5:
        return naca_5digit(digits, n_points)
    raise ValueError(
        f"Unknown airfoil designation '{identifier}'. Built-in: NACA 4-digit, "
        "NACA 230xx, NACA 64-212, NACA 64A-010. Use the airfoil selector or import a file."
    )
