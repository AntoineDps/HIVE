import numpy as np
from matplotlib import colors as mcolors
from scipy.optimize import brentq

from source.function.sea_state_utils import steepness as _steepness

"""
# -------------------------------------------------------------------------
# Name:            sea_state_plot.py
# Description:     Sea state plots shared by run_handle_data (DataHandle.
#                  plot_grid_ss) and the metric report (MetricReport):
#                    draw_ss_grid   Te x Hs plane, colored by the wave
#                                   steepness eps = Hs / (g Te^2), with lines
#                                   of constant steepness and the deep-water
#                                   breaking limit
#                    draw_mehaute   wave theory validity diagram after
#                                   Le Mehaute (1976): H/(g T^2) vs h/(g T^2)
#                                   (Python port of visualize_ss.m)
#                  Groups: list of dicts {"label", "Te", "Hs", "depth"}
#                  (depth [m], or "deep" / None for deep water).
#                  Irregular seas: Hs and Te stand for H and T.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# -------------------------------------------------------------------------
"""

G = 9.81
EPS_BREAK = 0.142 / (2 * np.pi)  # Miche deep-water breaking: H/L = 1/7 -> H/(gT^2)
X_SHALLOW = 0.00155  # h/(gT^2): shallow / intermediate (h/L ~ 1/20)
X_DEEP = 0.0796  # h/(gT^2): intermediate / deep (h/L0 = 1/2)
X_DEEP_PLOT = 0.25  # where deep-water sea states (no depth) are drawn
URSELL = 26.0  # Stokes / cnoidal boundary, Ur = H L^2 / h^3
# Stokes order limits, deep-water H/(gT^2), as fractions of the Miche breaking
# curve over the whole depth range (read from Le Mehaute 1976)
STOKES_LIMITS = [("linear", 0.001), ("2nd", 0.0055), ("3rd", 0.016)]
MARKERS = ["D", "o", "s", "^", "v", "P"]
CMAP = "viridis"


def steepness(Te, Hs):
    """Hs / (g Te^2), for arrays."""
    return _steepness(np.asarray(Te, dtype=float), np.asarray(Hs, dtype=float))


def _kh(x):
    """kh from h/(gT^2) (dispersion relation: (2 pi)^2 x = kh tanh kh)."""
    a = (2 * np.pi) ** 2 * x
    return brentq(lambda kh: kh * np.tanh(kh) - a, 1e-9, max(10.0, 2 * a))


def _curves(x):
    """Breaking (Miche), Stokes limits and Ursell line, as H/(gT^2) over x = h/(gT^2)."""
    kh = np.array([_kh(v) for v in x])
    lam = 2 * np.pi * x / kh  # L / (g T^2)
    brk = 0.142 * np.tanh(kh) * lam
    stokes = {name: brk * (y / EPS_BREAK) for name, y in STOKES_LIMITS}
    urs = URSELL * x**3 / lam**2
    return brk, stokes, urs


def _is_deep(depth) -> bool:
    """No usable depth: None, "deep" (or any text), NaN."""
    if depth is None or isinstance(depth, str):
        return True
    try:
        return not np.isfinite(float(depth))
    except (TypeError, ValueError):
        return True


def _depth_x(Te, depth):
    """h/(gT^2) of the sea states; depth: one value or one per sea state
    [m]; deep water (no depth) -> X_DEEP_PLOT."""
    Te = np.atleast_1d(np.asarray(Te, dtype=float))
    depths = list(depth) if isinstance(depth, (list, tuple, np.ndarray)) else [depth] * Te.size
    return np.array([X_DEEP_PLOT if _is_deep(d) else float(d) / (G * t**2)
                     for t, d in zip(Te, depths)])


def eps_norm(groups):
    """Common color scale of the steepness (0 to the largest value, at least a
    quarter of the breaking limit)."""
    eps = np.concatenate([steepness(g["Te"], g["Hs"]) for g in groups]) if groups else [0.0]
    return mcolors.Normalize(0.0, max(float(np.nanmax(eps)) * 1.15, EPS_BREAK / 4))


def _scatter(ax, x, y, groups, norm, fontsize):
    sc = None
    for i, g in enumerate(groups):
        sc = ax.scatter(x[i], y[i], c=steepness(g["Te"], g["Hs"]), cmap=CMAP, norm=norm,
                        marker=MARKERS[i % len(MARKERS)], s=36, edgecolors="k",
                        linewidths=0.5, zorder=5, label=g["label"])
    if len(groups) > 1:
        ax.legend(fontsize=fontsize, loc="upper left")
    return sc


def draw_ss_grid(ax, groups, norm=None, fontsize=7):
    """Te x Hs plane: steepness as a color gradient (background and points),
    lines of constant steepness, deep-water breaking limit. Returns the
    scatter (for a colorbar)."""
    norm = norm or eps_norm(groups)
    Te_all = np.concatenate([np.asarray(g["Te"], float) for g in groups])
    Hs_all = np.concatenate([np.asarray(g["Hs"], float) for g in groups])
    t_max = max(1.25 * np.nanmax(Te_all), 1.0)
    h_max = max(1.3 * np.nanmax(Hs_all), 0.5)
    T, H = np.meshgrid(np.linspace(0.05 * t_max, t_max, 200), np.linspace(0, h_max, 200))
    eps = steepness(T, H)
    ax.contourf(T, H, np.where(eps <= EPS_BREAK, eps, np.nan), levels=40, cmap=CMAP,
                norm=norm, alpha=0.35, zorder=0)
    ax.contourf(T, H, np.where(eps > EPS_BREAK, 1.0, np.nan), levels=[0.5, 1.5],
                colors=["0.6"], alpha=0.5, zorder=0)
    levels = [e for e in (0.002, 0.004, 0.006, 0.01, 0.015) if e < EPS_BREAK]
    cs = ax.contour(T, H, eps, levels=levels, colors="0.45", linewidths=0.5, zorder=1)
    ax.clabel(cs, fmt=lambda v: f"ε={v:g}", fontsize=fontsize - 1.5)
    t = np.linspace(0.05 * t_max, t_max, 200)
    ax.plot(t, EPS_BREAK * G * t**2, color="k", lw=1.0, zorder=2)
    ax.text(0.07 * t_max, 0.93 * h_max, "breaking\n(deep water)", fontsize=fontsize - 0.5,
            ha="left", va="top")
    x = [np.asarray(g["Te"], float) for g in groups]
    y = [np.asarray(g["Hs"], float) for g in groups]
    sc = _scatter(ax, x, y, groups, norm, fontsize)
    ax.set_xlim(0, t_max)
    ax.set_ylim(0, h_max)
    ax.set_xlabel("Te [s]", fontsize=fontsize + 1)
    ax.set_ylabel("Hs [m]", fontsize=fontsize + 1)
    ax.tick_params(labelsize=fontsize)
    return sc


def draw_mehaute(ax, groups, norm=None, fontsize=7):
    """Le Mehaute (1976) diagram: regions of validity of the wave theories in
    the plane h/(gT^2) x H/(gT^2), log-log, with the sea states."""
    norm = norm or eps_norm(groups)
    x = np.logspace(-4, np.log10(0.4), 300)
    brk, stokes, urs = _curves(x)
    y_lo, y_hi = 4e-5, 0.04
    # regions: breaking above the Miche curve, cnoidal left of the Ursell line
    ax.fill_between(x, brk, y_hi, color="0.55", alpha=0.45, lw=0)
    cn = urs < brk
    ax.fill_between(x[cn], np.maximum(urs[cn], y_lo), brk[cn], color="#b9cbe0", alpha=0.6, lw=0)
    ax.plot(x, brk, color="k", lw=1.1)
    for name, y in stokes.items():
        ax.plot(x, y, color="k", lw=0.7)
    ax.plot(x[cn], urs[cn], color="k", lw=0.9, ls="--")
    for xv in (X_SHALLOW, X_DEEP):
        ax.axvline(xv, color="0.4", lw=0.7, ls=(0, (6, 4)))
    # labels (deep-water side for the Stokes bands)
    xl = 0.2
    ylab = {"linear wave theory": 3e-4, "Stokes 2nd order": 2.3e-3,
            "Stokes 3rd order": 9e-3, "Stokes 4th order": 0.0195}
    for txt, yv in ylab.items():
        ax.text(xl, yv, txt, fontsize=fontsize - 1.5, ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.6))
    ax.text(0.0009, 0.006, "breaking", fontsize=fontsize - 1, rotation=38, ha="center")
    ax.text(0.0022, 0.0006, "cnoidal waves", fontsize=fontsize - 1, rotation=38, ha="center")
    for xv, txt in ((3.5e-4, "shallow water"), (0.011, "intermediate depth"), (0.17, "deep water")):
        ax.text(xv, 5.5e-5, txt, fontsize=fontsize - 1.5, ha="center", style="italic")
    xs = [_depth_x(g["Te"], g.get("depth")) for g in groups]
    ys = [steepness(g["Te"], g["Hs"]) for g in groups]
    sc = _scatter(ax, xs, ys, groups, norm, fontsize)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("h / (g Te²)", fontsize=fontsize + 1)
    ax.set_ylabel("Hs / (g Te²)", fontsize=fontsize + 1)
    ax.tick_params(labelsize=fontsize)
    ax.grid(True, which="both", alpha=0.2)
    return sc
