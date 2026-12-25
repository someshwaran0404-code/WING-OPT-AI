"""Matplotlib figure builders for WING-OPT AI (consistent dark engineering theme).

Every function returns a ``matplotlib.figure.Figure`` built with the OOP API so
the figures can be embedded in PySide6 canvases or saved to PNG/PDF directly.
No pyplot global state is used.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG = "#0d1322"
AX_BG = "#111a2c"
PANEL = "#0f1729"
TEXT = "#dbe4f3"
MUTED = "#8ea0bd"
GRID = "#25324a"
SPINE = "#33445f"
C_CYAN = "#4cc9f0"
C_AMBER = "#f4a261"
C_GREEN = "#2ec4b6"
C_RED = "#ef476f"
C_PURPLE = "#9b7bf7"
C_BLUE = "#4895ef"
C_GOLD = "#ffd166"
SERIES = [C_CYAN, C_AMBER, C_GREEN, C_RED, C_PURPLE, C_BLUE, C_GOLD]
BASE_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.labelsize": 9.5,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": SPINE,
    "axes.facecolor": AX_BG,
    "axes.linewidth": 0.9,
    "figure.facecolor": BG,
    "figure.edgecolor": BG,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.75,
    "legend.facecolor": PANEL,
    "legend.edgecolor": SPINE,
    "legend.fontsize": 8.5,
    "legend.framealpha": 0.95,
    "axes.prop_cycle": None,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
    "figure.autolayout": False,
}
BASE_RC.pop("axes.prop_cycle")


def new_figure(figsize: tuple[float, float] = (7.2, 4.2), nrows: int = 1, ncols: int = 1,
               **subplot_kw) -> tuple[Figure, Any]:
    """Create a styled Figure and a single Axes (or array of Axes)."""
    import matplotlib as _mpl

    # Apply the shared dark-chart rc settings globally for this process so titles,
    # labels and legends created after the axes inherit readable colours.
    _mpl.rcParams.update(BASE_RC)
    fig = Figure(figsize=figsize, dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.88, bottom=0.16, wspace=0.32, hspace=0.42)
    ax = fig.subplots(nrows, ncols, **subplot_kw)
    for a in np.atleast_1d(ax).ravel():
        style_axes(a)
    return fig, ax


def style_axes(ax, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None,
               grid: bool = True, legend: bool = False) -> None:
    ax.set_facecolor(AX_BG)
    for spine in ax.spines.values():
        spine.set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    if grid:
        ax.grid(True, which="major", color=GRID, linewidth=0.7, alpha=0.75)
        ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10.5, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT)
    if legend:
        leg = ax.legend(loc="best")
        if leg is not None:
            leg.get_frame().set_facecolor(PANEL)
            leg.get_frame().set_edgecolor(SPINE)
            for t in leg.get_texts():
                t.set_color(TEXT)


def empty_figure(message: str, figsize: tuple[float, float] = (7.2, 4.2)) -> Figure:
    fig = Figure(figsize=figsize, dpi=100, facecolor=BG)
    fig.text(0.5, 0.5, message, ha="center", va="center", color=MUTED, fontsize=10.5, wrap=True)
    return fig


def _display_axes(ax, legend: bool = True) -> None:
    leg = ax.legend(loc="best")
    if leg is not None:
        leg.get_frame().set_facecolor(PANEL)
        leg.get_frame().set_edgecolor(SPINE)
        for t in leg.get_texts():
            t.set_color(TEXT)


# ---------------------------------------------------------------------------
# Aerodynamic performance plots
# ---------------------------------------------------------------------------
def plot_alpha_sweep(results: Sequence[Any], title: str | None = None) -> Figure:
    """CL, CD and L/D versus angle of attack."""
    if not results:
        return empty_figure("No angle-of-attack sweep data.")
    a = np.array([r.aoa_deg for r in results], dtype=float)
    cl = np.array([r.cl for r in results], dtype=float)
    cd = np.array([r.cd for r in results], dtype=float)
    ld = np.array([r.cl_cd for r in results], dtype=float)
    stall_mask = np.array([bool(r.stalled) for r in results])
    fig, axes = new_figure((8.4, 6.2), 2, 2)
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.plot(a, cl, color=C_CYAN, lw=2.2, label="CL (preliminary)")
    if stall_mask.any():
        ax1.scatter(a[stall_mask], cl[stall_mask], s=18, color=C_RED, zorder=5, label="stalled (heuristic)")
    ax1.set_title("Lift coefficient vs AoA")
    ax1.set_xlabel("Angle of attack [deg]")
    ax1.set_ylabel("CL")
    _display_axes(ax1)

    ax2.plot(a, ld, color=C_AMBER, lw=2.2, label="L/D")
    if stall_mask.any():
        ax2.scatter(a[stall_mask], ld[stall_mask], s=18, color=C_RED, zorder=5, label="stalled")
    ax2.set_title("Efficiency vs AoA")
    ax2.set_xlabel("Angle of attack [deg]")
    ax2.set_ylabel("L/D")
    _display_axes(ax2)

    ax3.plot(a, cd, color=C_GREEN, lw=2.2, label="Total CD")
    ax3.plot(a, [r.cd0 for r in results], color=C_PURPLE, lw=1.3, ls="--", label="CD0")
    ax3.plot(a, [r.cdi for r in results], color=C_BLUE, lw=1.3, ls=":", label="CDi")
    if any(r.cd_wave > 0 for r in results):
        ax3.plot(a, [r.cd_wave for r in results], color=C_RED, lw=1.3, ls="-.", label="CDwave")
    ax3.set_title("Drag coefficient breakdown")
    ax3.set_xlabel("Angle of attack [deg]")
    ax3.set_ylabel("CD")
    _display_axes(ax3)

    ax4.plot(a, [r.cd0 / max(r.cd, 1e-9) * 100.0 for r in results], color=C_PURPLE, lw=2, label="Profile")
    ax4.plot(a, [r.cdi / max(r.cd, 1e-9) * 100.0 for r in results], color=C_BLUE, lw=2, label="Induced")
    if any(r.cd_wave > 0 for r in results):
        ax4.plot(a, [r.cd_wave / max(r.cd, 1e-9) * 100.0 for r in results], color=C_RED, lw=2, label="Wave")
    ax4.set_title("Drag fraction of total")
    ax4.set_xlabel("Angle of attack [deg]")
    ax4.set_ylabel("Share of CD [%]")
    ax4.set_ylim(bottom=0)
    _display_axes(ax4)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=12, fontweight="bold", y=0.985)
        fig.subplots_adjust(top=0.90)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.89, bottom=0.075, wspace=0.26, hspace=0.42)
    return fig


def plot_drag_breakdown(result: Any) -> Figure:
    """Horizontal bar chart of drag components (N) with percentages."""
    fig, ax = new_figure((6.6, 2.9))
    qs = result.dynamic_pressure_pa * result.area_m2
    parts = [
        ("Profile (CD0)", qs * result.cd0, C_PURPLE),
        ("Induced (CDi)", qs * result.cdi, C_BLUE),
        ("Wave (CDwave)", qs * result.cd_wave, C_RED),
    ]
    labels = [p[0] for p in parts]
    vals = [p[1] for p in parts]
    total = max(sum(vals), 1e-12)
    y = np.arange(len(parts))
    ax.barh(y, vals, color=[p[2] for p in parts], height=0.55)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Drag force [N]")
    ax.set_title("Drag breakdown (preliminary estimate)")
    xmax = max(vals) if max(vals) > 0 else 1.0
    for i, v in enumerate(vals):
        ax.text(v + xmax * 0.015, i, f"{v:.2f} N  ({v / total * 100:.1f}%)", va="center", color=TEXT, fontsize=8.5)
    ax.set_xlim(0, xmax * 1.45)
    fig.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.20)
    return fig


def plot_velocity_sweep(pairs: Sequence[tuple[float, Any]]) -> Figure:
    """L/D, drag and Mach versus flight velocity."""
    if not pairs:
        return empty_figure("No velocity sweep data.")
    v = np.array([p[0] for p in pairs], dtype=float)
    ld = np.array([p[1].cl_cd for p in pairs], dtype=float)
    drag = np.array([p[1].drag_n for p in pairs], dtype=float)
    mach = np.array([p[1].mach for p in pairs], dtype=float)
    fig, axes = new_figure((8.4, 3.4), 1, 3)
    axes = np.atleast_1d(axes).ravel()
    axes[0].plot(v, ld, color=C_AMBER, lw=2.2)
    axes[0].set_title("L/D vs velocity")
    axes[0].set_xlabel("Velocity [m/s]")
    axes[0].set_ylabel("L/D")
    axes[1].plot(v, drag, color=C_GREEN, lw=2.2)
    axes[1].set_title("Drag vs velocity")
    axes[1].set_xlabel("Velocity [m/s]")
    axes[1].set_ylabel("Drag [N]")
    axes[2].plot(v, mach, color=C_CYAN, lw=2.2)
    axes[2].axhline(0.85, color=C_RED, ls="--", lw=1.0)
    axes[2].set_title("Mach number")
    axes[2].set_xlabel("Velocity [m/s]")
    axes[2].set_ylabel("Mach")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.19, wspace=0.33)
    return fig


def plot_spanwise_loading(loading: dict[str, Any]) -> Figure:
    y = np.asarray(loading["y_m"], dtype=float)
    chord = np.asarray(loading["chord_m"], dtype=float)
    cl_sec = np.asarray(loading["cl_section"], dtype=float)
    fig, axes = new_figure((8.4, 3.3), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    ax1.plot(y, chord, color=C_AMBER, lw=2.2)
    ax1.fill_between(y, 0, chord, color=C_AMBER, alpha=0.12)
    ax1.set_title("Chord distribution (half wing)")
    ax1.set_xlabel("Span station y [m]")
    ax1.set_ylabel("Chord [m]")
    ax1.set_ylim(bottom=0)
    ax2.plot(y, cl_sec, color=C_CYAN, lw=2.2)
    ax2.fill_between(y, 0, cl_sec, color=C_CYAN, alpha=0.12)
    ax2.set_title("Spanwise section CL (Schrenk approximation)")
    ax2.set_xlabel("Span station y [m]")
    ax2.set_ylabel("Section CL")
    ax2.set_ylim(bottom=0)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.86, bottom=0.20, wspace=0.28)
    return fig


def plot_wing_planform(geo: Any) -> Figure:
    """Top-view planform including winglet span projection and MAC."""
    fig, ax = new_figure((7.6, 4.2))
    poly = geo.planform_polygon(31)
    ax.fill(poly[:, 0], poly[:, 1], facecolor=C_CYAN, alpha=0.16, edgecolor=C_CYAN, lw=1.6)
    # winglet projection lines
    w = geo.winglet
    if w.get("type", "none") != "none" and w.get("height_m", 0.0) > 0:
        rc, tc = w["root_chord_m"], w["tip_chord_m"]
        if w["type"] == "fence":
            y0 = geo.semi_span
            x0 = geo.x_le_at(1.0)
            ax.plot([x0, x0 + 0.1 * rc], [y0, y0], color=C_AMBER, lw=2.0)
            ax.plot([x0, x0 + 0.1 * rc], [-y0, -y0], color=C_AMBER, lw=2.0)
        else:
            tip_y = abs(w["tip_y_m"]) if w["type"] != "fence" else geo.semi_span
            x_tip_le = geo.x_le_tip + math.tan(math.radians(w["sweep_deg"])) * w["height_m"] * math.cos(
                math.radians(w["cant_deg"]))
            for sign in (1, -1):
                ax.plot([geo.x_le_tip, x_tip_le], [sign * geo.semi_span, sign * tip_y], color=C_AMBER, lw=1.8)
                ax.plot([geo.x_le_tip + geo.tip_chord, x_tip_le + tc], [sign * geo.semi_span, sign * tip_y],
                        color=C_AMBER, lw=1.8)
    # MAC line
    x_mac_le = geo.x_le_root + 0.25 * geo.root_chord - 0.25 * geo.mac
    ax.plot([x_mac_le, x_mac_le + geo.mac], [geo.y_mac, geo.y_mac], color=C_GREEN, lw=2.4, label="MAC")
    ax.plot([x_mac_le, x_mac_le + geo.mac], [-geo.y_mac, -geo.y_mac], color=C_GREEN, lw=2.4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Planform: {geo.design.name}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    _display_axes(ax)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.17)
    return fig


def plot_airfoil(shape: Any, panel: Any | None = None, title: str | None = None) -> Figure:
    """Airfoil contour and optional inviscid panel-method Cp distribution."""
    if panel is None:
        fig, ax = new_figure((6.4, 2.9))
        ax.plot(np.r_[shape.upper_x, shape.upper_x[::-1]], np.r_[shape.upper_y, shape.upper_y[::-1]],
                color=C_CYAN, lw=1.6)
        ax.plot(np.r_[shape.lower_x, shape.lower_x[::-1]], np.r_[shape.lower_y, shape.lower_y[::-1]],
                color=C_AMBER, lw=1.6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title or f"{shape.name}: thickness {shape.thickness_ratio * 100:.1f}%, camber {shape.max_camber * 100:.1f}%")
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.20)
        return fig
    fig, axes = new_figure((8.6, 3.4), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    ax1.plot(np.r_[shape.upper_x, shape.upper_x[::-1]], np.r_[shape.upper_y, shape.upper_y[::-1]],
             color=C_CYAN, lw=1.6)
    ax1.plot(np.r_[shape.lower_x, shape.lower_x[::-1]], np.r_[shape.lower_y, shape.lower_y[::-1]],
             color=C_AMBER, lw=1.6)
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title(title or f"{shape.name}")
    ax1.set_xlabel("x/c")
    ax1.set_ylabel("y/c")
    x = np.asarray(panel.x_over_c, dtype=float)
    y = np.asarray(panel.y_over_c, dtype=float)
    cp = np.asarray(panel.cp, dtype=float)
    upper = y >= 0
    ax2.plot(x[upper], cp[upper], color=C_CYAN, lw=1.8, label="upper")
    ax2.plot(x[~upper], cp[~upper], color=C_AMBER, lw=1.8, label="lower")
    ax2.axhline(0, color=SPINE, lw=0.8)
    ax2.invert_yaxis()
    ax2.set_title(f"Inviscid Cp at CL = {panel.cl:.3f} (alpha = {panel.alpha_deg:.2f} deg)")
    ax2.set_xlabel("x/c")
    ax2.set_ylabel("Cp  (suction up)")
    _display_axes(ax2)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.86, bottom=0.20, wspace=0.24)
    return fig


def plot_winglet_comparison(rows: Sequence[dict[str, Any]]) -> Figure:
    """Compare tip devices: net L/D change and induced drag reduction (%)."""
    if not rows:
        return empty_figure("No winglet comparison data.")
    labels = [r["label"] for r in rows]
    ld = [float(r.get("net_ld_change_pct", 0.0)) for r in rows]
    cdi = [float(r.get("cdi_reduction_pct", 0.0)) for r in rows]
    x = np.arange(len(rows))
    fig, axes = new_figure((8.4, 3.5), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    colors = [C_GREEN if v >= 0 else C_RED for v in ld]
    bars = ax1.bar(x, ld, color=colors, width=0.62)
    ax1.axhline(0, color=SPINE, lw=0.9)
    ax1.set_xticks(x, labels, rotation=20, ha="right")
    ax1.set_ylabel("Net L/D change [%]")
    ax1.set_title("Net efficiency change vs clean wing")
    for b, v in zip(bars, ld):
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.15 if v >= 0 else -0.45), f"{v:+.2f}%",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=TEXT)
    bars2 = ax2.bar(x, cdi, color=C_BLUE, width=0.62)
    ax2.set_xticks(x, labels, rotation=20, ha="right")
    ax2.set_ylabel("Induced drag reduction [%]")
    ax2.set_title("Tip-device induced drag reduction")
    for b, v in zip(bars2, cdi):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.27, wspace=0.26)
    return fig


# ---------------------------------------------------------------------------
# AI plots
# ---------------------------------------------------------------------------
def plot_ai_metrics(report: dict[str, Any]) -> Figure:
    """Held-out and cross-validated R^2 per target."""
    metrics = report.get("metrics", {})
    cv = report.get("cv_metrics", {})
    targets = list(metrics.keys())
    if not targets:
        return empty_figure("No metrics in this model report.")
    x = np.arange(len(targets))
    test_r2 = [float(metrics[t]["r2"]) for t in targets]
    cv_r2 = [float(cv[t]["r2_mean"]) if t in cv else float("nan") for t in targets]
    fig, axes = new_figure((7.6, 3.3), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    w = 0.36
    b1 = ax1.bar(x - w / 2, test_r2, width=w, color=C_CYAN, label="Held-out test R\u00b2")
    b2 = ax1.bar(x + w / 2, cv_r2, width=w, color=C_AMBER, label="Grouped CV R\u00b2 (train only)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                ax1.text(b.get_x() + b.get_width() / 2, h + (0.015 if h >= 0 else -0.05), f"{h:.2f}",
                         ha="center", va="bottom" if h >= 0 else "top", fontsize=8, color=TEXT)
    ax1.set_xticks(x, [f"{t.upper()}" for t in targets])
    ax1.set_ylim(min(0.0, min(min(test_r2), np.nanmin(cv_r2) if np.any(np.isfinite(cv_r2)) else 0.0)) - 0.1, 1.08)
    ax1.axhline(0, color=SPINE, lw=0.8)
    ax1.set_ylabel("R\u00b2")
    ax1.set_title("Model accuracy by target")
    _display_axes(ax1)
    # MAE relative to target range
    ranges = report.get("feature_ranges", {})
    del ranges
    tp = report.get("test_predictions", {})
    for i, t in enumerate(targets):
        if t in tp and tp[t].get("actual"):
            ax2.scatter(tp[t]["actual"], tp[t]["predicted"], s=14, color=SERIES[i % len(SERIES)], alpha=0.75, label=t.upper())
    if tp and any(tp[t].get("actual") for t in targets if t in tp):
        vals = np.concatenate([np.asarray(tp[t]["actual"] + tp[t]["predicted"], dtype=float)
                               for t in targets if t in tp and tp[t].get("actual")])
        lo, hi = float(np.min(vals)), float(np.max(vals))
        pad = (hi - lo) * 0.05 + 1e-9
        ax2.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=1.0, ls="--", label="perfect")
        ax2.set_xlabel("Actual (preliminary solver)")
        ax2.set_ylabel("Predicted (surrogate)")
        ax2.set_title("Held-out parity (all targets)")
        _display_axes(ax2)
    else:
        ax2.text(0.5, 0.5, "No held-out predictions stored", ha="center", va="center", color=MUTED)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.86, bottom=0.20, wspace=0.27)
    return fig


def plot_ai_importance(report: dict[str, Any], target: str = "cl") -> Figure:
    imp = report.get("feature_importance", {}).get(target, {})
    if not imp:
        return empty_figure(f"No feature importance available for '{target}'.")
    items = sorted(imp.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = new_figure((7.2, 3.8))
    y = np.arange(len(names))
    ax.barh(y, vals, color=C_CYAN, height=0.62)
    ax.set_yticks(y, names)
    ax.set_xlabel("Relative importance")
    ax.set_title(f"Feature importance for {target.upper()}")
    ax.set_xlim(0, max(vals) * 1.18 if vals else 1.0)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.88, bottom=0.17)
    return fig


# ---------------------------------------------------------------------------
# Optimization plots
# ---------------------------------------------------------------------------
def plot_convergence(history: Sequence[dict[str, Any]], best_key: str = "best_fitness",
                     mean_key: str = "mean_fitness", ylabel: str = "Fitness (normalised)",
                     title: str = "Convergence") -> Figure:
    if not history:
        return empty_figure("No convergence history.")
    gen = np.array([h.get("generation", i) for i, h in enumerate(history)], dtype=float)
    fig, ax = new_figure((7.4, 3.5))
    best = np.array([np.nan if h.get(best_key) is None else float(h.get(best_key)) for h in history], dtype=float)
    ax.plot(gen, best, color=C_CYAN, lw=2.2, marker="o", ms=3.5, label="best so far")
    if mean_key and all(mean_key in h and h.get(mean_key) is not None for h in history):
        mean = np.array([float(h[mean_key]) for h in history], dtype=float)
        ax.plot(gen, mean, color=C_AMBER, lw=1.3, ls="--", label="population mean")
    ax.set_xlabel("Generation")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _display_axes(ax)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.19)
    return fig


def plot_optimization_history(output: dict[str, Any]) -> Figure:
    """Two-panel plot: normalised fitness and physical objective vs generation."""
    history = output.get("history", [])
    if not history:
        return empty_figure("No optimisation history.")
    gen = np.array([h.get("generation", i) for i, h in enumerate(history)], dtype=float)
    fig, axes = new_figure((8.2, 3.4), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    fit = np.array([np.nan if h.get("best_fitness") is None else float(h["best_fitness"]) for h in history], dtype=float)
    ax1.plot(gen, fit, color=C_CYAN, lw=2.2, marker="o", ms=3.5)
    ax1.set_xlabel("Generation / iteration")
    ax1.set_ylabel("Best fitness (normalised)")
    ax1.set_title("Optimiser convergence")
    obj = np.array([np.nan if h.get("best_objective") is None else float(h["best_objective"]) for h in history], dtype=float)
    feas_obj = np.array([np.nan if h.get("best_feasible_objective") is None else float(h["best_feasible_objective"])
                         for h in history], dtype=float)
    if np.isfinite(obj).any():
        ax2.plot(gen, obj, color=C_AMBER, lw=1.8, marker="o", ms=3.5, label="best candidate")
    if np.isfinite(feas_obj).any():
        ax2.plot(gen, feas_obj, color=C_GREEN, lw=2.0, ls="--", marker="s", ms=3.5, label="best feasible")
    label = output.get("objective_label", "Objective")
    ax2.set_xlabel("Generation / iteration")
    ax2.set_ylabel(label + (" (negative = minimised)" if output.get("objective") in ("min_drag", "min_area") else ""))
    ax2.set_title("Objective value")
    if np.isfinite(obj).any() or np.isfinite(feas_obj).any():
        _display_axes(ax2)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.86, bottom=0.20, wspace=0.30)
    return fig


def plot_multiobjective(output: dict[str, Any]) -> Figure:
    """Pareto front scatter + convergence of best L/D / minimum area."""
    front = output.get("front", [])
    history = output.get("history", [])
    fig, axes = new_figure((8.4, 3.6), 1, 2)
    ax1, ax2 = np.atleast_1d(axes).ravel()
    pts = [p for p in front if p.get("ld") is not None and p.get("area_m2") is not None]
    if pts:
        pts_sorted = sorted(pts, key=lambda p: p["area_m2"])
        ax1.plot([p["area_m2"] for p in pts_sorted], [p["ld"] for p in pts_sorted], color=C_CYAN, lw=1.6,
                 marker="o", ms=5, label="Pareto-optimal designs")
        for i, p in enumerate(pts_sorted):
            if i in (0, len(pts_sorted) - 1) or len(pts_sorted) <= 6:
                ax1.annotate(f"P{p['index']}", (p["area_m2"], p["ld"]), textcoords="offset points",
                             xytext=(4, 5), fontsize=7.5, color=MUTED)
        ax1.set_xlabel("Wing area [m\u00b2]")
        ax1.set_ylabel("L/D")
        ax1.set_title("Pareto front: L/D vs area")
        _display_axes(ax1)
    else:
        ax1.text(0.5, 0.5, "No Pareto points", ha="center", va="center", color=MUTED)
    if history:
        gen = [h.get("generation", i) for i, h in enumerate(history)]
        ld = [np.nan if h.get("best_ld") is None else float(h["best_ld"]) for h in history]
        ar = [np.nan if h.get("min_area_m2") is None else float(h["min_area_m2"]) for h in history]
        ax2.plot(gen, ld, color=C_AMBER, lw=2.0, marker="o", ms=3.5, label="best feasible L/D")
        ax2.set_xlabel("Generation")
        ax2.set_ylabel("Best feasible L/D", color=C_AMBER)
        ax2b = ax2.twinx()
        ax2b.plot(gen, ar, color=C_GREEN, lw=1.8, ls="--", marker="s", ms=3.5, label="min feasible area")
        ax2b.set_ylabel("Min feasible area [m\u00b2]", color=C_GREEN)
        ax2b.tick_params(colors=MUTED, labelsize=8.5)
        for sp in ax2b.spines.values():
            sp.set_color(SPINE)
        ax2.set_title("Front convergence")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        leg = ax2.legend(lines1 + lines2, labels1 + labels2, loc="best")
        leg.get_frame().set_facecolor(PANEL)
        leg.get_frame().set_edgecolor(SPINE)
        for t in leg.get_texts():
            t.set_color(TEXT)
    fig.subplots_adjust(left=0.08, right=0.94, top=0.86, bottom=0.20, wspace=0.36)
    return fig


# ---------------------------------------------------------------------------
# CFD plots (only from real imported solver data)
# ---------------------------------------------------------------------------
def plot_cfd_residuals(iterations: Sequence[float], residuals: dict[str, Sequence[float]]) -> Figure:
    fig, ax = new_figure((7.4, 3.6))
    for i, (name, vals) in enumerate(residuals.items()):
        if len(vals) == 0:
            continue
        ax.semilogy(iterations[: len(vals)], vals, color=SERIES[i % len(SERIES)], lw=1.7, label=str(name))
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Residual (log scale)")
    ax.set_title("Solver residuals (from OpenFOAM log)")
    if residuals:
        _display_axes(ax)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.19)
    return fig


def plot_cfd_field(field: dict[str, Any], value_key: str = "cp") -> Figure:
    """Scatter plot of an imported field (cell centres x,y,z + value)."""
    x = np.asarray(field.get("x", []), dtype=float)
    y = np.asarray(field.get("y", []), dtype=float)
    z = np.asarray(field.get("z", []), dtype=float)
    vals = np.asarray(field.get(value_key, []), dtype=float)
    if len(x) == 0 or len(vals) != len(x):
        return empty_figure(f"No field data for '{value_key}'.")
    fig, ax = new_figure((7.6, 3.8))
    # Side projection (x-z); for wing surface fields this shows the chordwise loading.
    sc = ax.scatter(x, z, c=vals, cmap="turbo", s=7, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(f"{value_key}  [n={len(vals)} cells]")
    cb.ax.yaxis.label.set_color(TEXT)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(f"Imported field: {field.get('name', 'CFD')} — {value_key} (x-z projection)")
    fig.subplots_adjust(left=0.09, right=0.95, top=0.86, bottom=0.19)
    return fig
