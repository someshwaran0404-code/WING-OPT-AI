"""Two-dimensional inviscid vortex-panel (Hess-Smith) solver for airfoils.

Used to obtain a genuine potential-flow chordwise pressure distribution
Cp(x/c) at a requested section lift coefficient. The method is inviscid:
it does not predict viscous drag, separation or stall. It is therefore
only displayed as an *inviscid preliminary* pressure distribution, and
must not be confused with viscous CFD.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from airfoils.naca import AirfoilShape


@dataclass
class PanelSolution:
    x_over_c: np.ndarray       # panel mid-point x/c
    y_over_c: np.ndarray
    cp: np.ndarray
    cl: float
    cd_inviscid: float
    cm_quarter: float
    alpha_deg: float
    n_panels: int

    @property
    def cp_min(self) -> float:
        return float(np.min(self.cp))


def _panel_geometry(shape: AirfoilShape):
    pts = np.column_stack([shape.x, shape.y]).astype(float)
    # Remove consecutive duplicate points
    keep = [0]
    for i in range(1, len(pts)):
        if np.hypot(pts[i, 0] - pts[keep[-1], 0], pts[i, 1] - pts[keep[-1], 1]) > 1e-9:
            keep.append(i)
    pts = pts[keep]
    closed = np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < 1e-7
    if closed:
        pts = pts[:-1]
    else:
        pts = np.vstack([pts, pts[0]])
    a = pts[:-1]
    b = pts[1:]
    d = b - a
    s = np.hypot(d[:, 0], d[:, 1])
    tx, ty = d[:, 0] / s, d[:, 1] / s
    # Outward normal for a counter-clockwise contour (interior on the left)
    nx, ny = ty, -tx
    mid = 0.5 * (a + b)
    return a, s, tx, ty, nx, ny, mid


def _influence(shape: AirfoilShape):
    a, s, tx, ty, nx, ny, mid = _panel_geometry(shape)
    n = len(s)
    vs_x = np.zeros((n, n))
    vs_y = np.zeros((n, n))
    vv_x = np.zeros((n, n))
    vv_y = np.zeros((n, n))
    for i in range(n):
        rx = mid[i, 0] - a[:, 0]
        ry = mid[i, 1] - a[:, 1]
        xl = rx * tx + ry * ty
        yl = rx * nx + ry * ny
        r2 = xl * xl + yl * yl
        r1_sq = (xl - s) ** 2 + yl * yl
        us = np.log(np.maximum(r2, 1e-24) / np.maximum(r1_sq, 1e-24)) / (4.0 * math.pi)
        vs = (np.arctan2(yl, xl - s) - np.arctan2(yl, xl)) / (2.0 * math.pi)
        # Self-influence: source normal velocity = +1/2, tangential = 0
        us[i] = 0.0
        vs[i] = 0.5
        vs_x[i, :] = us * tx + vs * nx
        vs_y[i, :] = us * ty + vs * ny
        # Vortex (positive circulation) velocity = source velocity rotated +90 deg
        vv_x[i, :] = -vs * tx + us * nx
        vv_y[i, :] = -vs * ty + us * ny
    return a, s, tx, ty, nx, ny, mid, vs_x, vs_y, vv_x, vv_y


_CACHE: dict = {"shape": None, "data": None}


def _cached_influence(shape: AirfoilShape):
    if _CACHE["shape"] is not shape:
        _CACHE["shape"] = shape
        _CACHE["data"] = _influence(shape)
    return _CACHE["data"]


def solve_panel(shape: AirfoilShape, alpha_deg: float, v_inf: float = 1.0) -> PanelSolution:
    """Solve the Hess-Smith panel system at angle of attack alpha_deg."""
    a, s, tx, ty, nx, ny, mid, vs_x, vs_y, vv_x, vv_y = _cached_influence(shape)
    n = len(s)
    al = math.radians(alpha_deg)
    ux, uy = v_inf * math.cos(al), v_inf * math.sin(al)

    # Normal velocity at panel mid-points
    vn_s = vs_x * nx[:, None] + vs_y * ny[:, None]
    vn_v = vv_x * nx[:, None] + vv_y * ny[:, None]
    vt_s = vs_x * tx[:, None] + vs_y * ty[:, None]
    vt_v = vv_x * tx[:, None] + vv_y * ty[:, None]

    mat = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    mat[:n, :n] = vn_s
    mat[:n, n] = vn_v.sum(axis=1)
    rhs[:n] = -(ux * nx + uy * ny)

    # Kutta condition: equal tangential speed leaving the trailing edge
    # Vt(first panel) + Vt(last panel) = 0
    mat[n, :n] = vt_s[0, :] + vt_s[-1, :]
    mat[n, n] = vt_v[0, :].sum() + vt_v[-1, :].sum()
    rhs[n] = -(ux * (tx[0] + tx[-1]) + uy * (ty[0] + ty[-1]))

    sol = np.linalg.solve(mat, rhs)
    sigma = sol[:n]
    gamma = sol[n]
    vt = (ux * tx + uy * ty) + vt_s @ sigma + gamma * vt_v.sum(axis=1)
    q = vt / v_inf
    cp = 1.0 - q * q
    # Force coefficient vector: -(1/c) * sum Cp * n * S
    fx = -float(np.sum(cp * nx * s))
    fy = -float(np.sum(cp * ny * s))
    # Rotate to wind axes
    cd = fx * math.cos(al) + fy * math.sin(al)
    cl = -fx * math.sin(al) + fy * math.cos(al)
    # Pitching moment about the quarter chord (positive nose-up)
    # Pitching moment about the quarter chord. In the (x right, y up) frame
    # a nose-up (positive) moment corresponds to a clockwise moment:
    #   Cm(qc, nose-up positive) = +sum Cp * (rx*ny - ry*nx) * ds
    mx = mid[:, 0] - 0.25
    my = mid[:, 1]
    cm_qc = float(np.sum(cp * (mx * ny - my * nx) * s))
    return PanelSolution(
        x_over_c=mid[:, 0].copy(), y_over_c=mid[:, 1].copy(), cp=cp,
        cl=float(cl), cd_inviscid=float(cd), cm_quarter=float(cm_qc),
        alpha_deg=float(alpha_deg), n_panels=n,
    )


def solve_for_cl(shape: AirfoilShape, cl_target: float, alpha_guess_deg: float = 0.0,
                 cl_alpha_per_rad: float = 2.0 * math.pi, max_iter: int = 12) -> PanelSolution:
    """Find the angle of attack at which the panel method gives CL = cl_target."""
    alpha = float(alpha_guess_deg)
    sol = solve_panel(shape, alpha)
    for _ in range(max_iter):
        err = cl_target - sol.cl
        if abs(err) < 2e-4:
            break
        # dCL/dalpha [per deg]
        slope = max(0.03, cl_alpha_per_rad * math.pi / 180.0)
        alpha += err / slope
        alpha = max(-20.0, min(25.0, alpha))
        sol = solve_panel(shape, alpha)
    return sol


def pressure_distribution(shape: AirfoilShape, cl_target: float,
                          alpha_guess_deg: float = 0.0) -> PanelSolution:
    """Convenience wrapper used by the GUI."""
    return solve_for_cl(shape, cl_target, alpha_guess_deg=alpha_guess_deg)


def thin_airfoil_cl(alpha_deg: float, alpha0_deg: float = 0.0) -> float:
    """Thin-airfoil-theory reference lift coefficient (for validation)."""
    return 2.0 * math.pi * math.radians(alpha_deg - alpha0_deg)
