"""Optional PyVista interactive viewer for the triangulated wing mesh."""
from __future__ import annotations

from typing import Any

import numpy as np


def pyvista_available() -> tuple[bool, str]:
    try:
        import pyvista as pv  # noqa: F401
        import vtk  # noqa: F401
        return True, "PyVista / VTK available"
    except Exception as exc:  # noqa: BLE001
        return False, f"PyVista not available: {exc.__class__.__name__}"


def show_pyvista_mesh(mesh: Any, off_screen: bool = False, screenshot: str | None = None) -> None:
    """Open a PyVista window with the wing mesh (requires pyvista + VTK)."""
    ok, reason = pyvista_available()
    if not ok:
        raise RuntimeError(reason + ". Use the built-in interactive 3D viewer instead.")
    import pyvista as pv

    faces = np.hstack([np.full((len(mesh.faces), 1), 3, dtype=np.int64), mesh.faces.astype(np.int64)]).ravel()
    poly = pv.PolyData(np.asarray(mesh.vertices, dtype=float), faces)
    plotter = pv.Plotter(off_screen=off_screen, window_size=(1100, 720))
    plotter.set_background("#0d1322")
    plotter.add_mesh(poly, color="#4cc9f0", smooth_shading=False, show_edges=False, specular=0.35,
                     ambient=0.25, diffuse=0.75)
    plotter.add_axes(color="#dbe4f3")
    plotter.show_grid(color="#33445f")
    if screenshot:
        plotter.show(screenshot=screenshot, auto_close=True)
    else:
        plotter.show()
