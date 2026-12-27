# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch07_hertz.py -- figures, table and number macros for the line-contact section of Chapter 6.

A plane-strain block is indented by a rigid cylinder and by a rigid blunt wedge.
The indent is prescribed. The line load is read from the contact reactions, and
the half-width and the pressure are compared with the closed form at that load.

The geometry is not the gallery default: radius 20 mm, indent 0.012 mm, wedge
face 3.5 degrees and indent 0.040 mm, E = 2.00e5 N/mm^2, nu = 0.29.

Writes:
  figures/ch07_hertz_block.pdf
  figures/ch07_hertz_pressure.pdf
  tables/ch07_hertz.tex
  tables/ch07_hertz_out.txt
  tables/numbers_ch07_hertz.tex

Run from the repository root:
  python packages_book/book_v3/scripts/ch07_hertz.py
"""
from __future__ import annotations

import os
import platform
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(BOOK, "..", ".."))
SRC = os.path.join(ROOT, "fea_engine", "src")
if os.path.isdir(SRC) and SRC not in sys.path:
    sys.path.insert(0, SRC)

FIG = os.path.join(BOOK, "figures")
TAB = os.path.join(BOOK, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
BLUE, ORANGE, RED, GREY = "#2b6cb0", "#dd8a2f", "#c0392b", "0.45"
NUM: dict[str, str] = {}

from fea_engine.contact_hertz import (  # noqa: E402
    e_star,
    hertz_line_half_width,
    hertz_line_peak,
    hertz_line_pressure,
    indent_hertz_cylinder,
    indent_wedge,
    wedge_half_width,
    wedge_load_from_a,
    wedge_pressure,
)

# Book example. Units: mm, N, N/mm^2.
E = 2.00e5
NU = 0.29
R = 20.0
DELTA = 0.012
W = 10.0
H = 7.0
NX = 64
NY = 32
NX_COARSE = 32
NY_COARSE = 16
THETA_DEG = 3.5
THETA = np.deg2rad(THETA_DEG)
WDELTA = 0.040
WW = 7.0
WH = 6.0
WNX = 64
WNY = 32
MAG = 40.0


def num(key, value):
    NUM[key] = value


def fmt(x, n=4):
    return f"{x:.{n}g}"


def pct(err):
    return f"{100.0 * err:.2f}"


def sci(x):
    if x == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / 10 ** exp
    return f"${mant:.2f}\\times10^{{{exp}}}$"


def band_error(x, p_fe, p_th, a, p_scale, lo, hi):
    mask = (x > lo * a) & (x < hi * a) & (p_fe > 0.0)
    if not np.any(mask):
        return float("nan"), 0
    rel = np.abs(p_fe[mask] - p_th[mask]) / p_scale
    return float(np.mean(rel)), int(mask.sum())


def contact_checks(res):
    gap = np.asarray(res.gap, float)
    lam = np.asarray(res.lam, float)
    thresh = 1e-8 * max(float(lam.max()), 1.0)
    active = lam > thresh
    opened = ~active
    return {
        "gap_min": float(gap.min()) if gap.size else float("nan"),
        "lam_min": float(lam.min()) if lam.size else float("nan"),
        "comp": float(np.max(np.abs(lam * gap))) if gap.size else float("nan"),
        "open_gap": float(gap[opened].min()) if np.any(opened) else float("nan"),
        "last_active": float(res.x[active].max()) if np.any(active) else float("nan"),
        "first_open": float(res.x[opened].min()) if np.any(opened) else float("nan"),
    }


def run_cylinder(nx, ny):
    t0 = time.perf_counter()
    res = indent_hertz_cylinder(R, DELTA, W=W, H=H, E=E, nu=NU, nx=nx, ny=ny)
    dt = time.perf_counter() - t0
    estar = e_star(E, NU)
    a = hertz_line_half_width(res.P, R, estar)
    p0 = hertz_line_peak(res.P, a)
    p_th = hertz_line_pressure(res.x, res.P, R, estar)
    p_fe = np.asarray(res.pressure, float)
    inner, n_inner = band_error(res.x, p_fe, p_th, a, p0, 0.10, 0.85)
    chk = contact_checks(res)
    return {
        "res": res,
        "time": dt,
        "a": a,
        "p0": p0,
        "p_th": p_th,
        "p0_fe": float(p_fe.max()),
        "a_err": abs(res.a_fe - a) / a,
        "p0_err": abs(float(p_fe.max()) - p0) / p0,
        "inner": inner,
        "n_inner": n_inner,
        "chk": chk,
        "nx": nx,
        "ny": ny,
        "nodes": int(res.mesh.nodes.shape[0]),
    }


def run_wedge(nx, ny, method="active_set"):
    t0 = time.perf_counter()
    res = indent_wedge(THETA, WDELTA, W=WW, H=WH, E=E, nu=NU, nx=nx, ny=ny, method=method)
    dt = time.perf_counter() - t0
    estar = e_star(E, NU)
    a = wedge_half_width(res.P, THETA, estar)
    p_th = wedge_pressure(res.x, a, THETA, estar)
    p_fe = np.asarray(res.pressure, float)
    # Scale the band error by the theoretical pressure at x = 0.2 a, not by the
    # apex, which the closed form sends to infinity.
    p_scale = float(wedge_pressure(np.array([0.2 * a]), a, THETA, estar)[0])
    inner, n_inner = band_error(res.x, p_fe, p_th, a, p_scale, 0.15, 0.85)
    chk = contact_checks(res)
    off = res.x > 0.0
    x1 = float(res.x[off][0]) if np.any(off) else float("nan")
    return {
        "res": res,
        "time": dt,
        "a": a,
        "p_th": p_th,
        "p_scale": p_scale,
        "a_err": abs(res.a_fe - a) / a,
        "inner": inner,
        "n_inner": n_inner,
        "chk": chk,
        "nx": nx,
        "ny": ny,
        "nodes": int(res.mesh.nodes.shape[0]),
        "x1": x1,
        "p_apex": float(p_fe[0]),
        "p_x1": float(p_fe[off][0]) if np.any(off) else float("nan"),
        "p_th_x1": float(wedge_pressure(np.array([x1]), a, THETA, estar)[0]),
    }


def _draw_block(ax, res, xlim, ylim, title, show_legend, show_open=True):
    mesh, U = res.mesh, np.asarray(res.U, float).reshape(-1, 2)
    undeformed = mesh.nodes[mesh.elements]
    ax.add_collection(
        LineCollection(
            [np.vstack([q, q[0]]) for q in undeformed],
            colors="0.78",
            linewidths=0.25,
            linestyles="dashed",
        )
    )
    quads = (mesh.nodes + MAG * U)[mesh.elements]
    ax.add_collection(
        PolyCollection(quads, facecolor="#d6e4f0", edgecolors="0.40", linewidths=0.2)
    )
    top_y = float(np.max(mesh.nodes[:, 1]))
    xs = np.linspace(xlim[0], xlim[1], 400)
    xs = xs[xs >= 0.0]
    punch = top_y - res.delta + xs ** 2 / (2.0 * R)
    ax.plot(xs, top_y + MAG * (punch - top_y), color="k", lw=1.15, label="rigid cylinder")
    active = res.lam > 1e-8 * max(float(res.lam.max()), 1.0)
    top = np.asarray(mesh.nodes_on_line(1, top_y))
    node_of = {round(float(mesh.nodes[n, 0]), 12): int(n) for n in top}
    marks = [(active, RED, "closed nodes", "o")]
    if show_open:
        marks.append((~active, GREY, "open nodes", "s"))
    for flag, color, label, marker in marks:
        xs_n = res.x[flag]
        ys_n = []
        keep_x = []
        for x in xs_n:
            if not (xlim[0] <= x <= xlim[1]):
                continue
            n = node_of[round(float(x), 12)]
            keep_x.append(x)
            ys_n.append(mesh.nodes[n, 1] + MAG * U[n, 1])
        if keep_x:
            ax.plot(keep_x, ys_n, marker, ms=3.0, color=color, label=label, linestyle="none")
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    if show_legend:
        ax.legend(fontsize=6.5, loc="upper left", frameon=False)


def plot_block(cyl):
    res = cyl["res"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.15))
    _draw_block(
        axes[0],
        res,
        (-0.25, W + 0.25),
        (-0.35, H + 0.85),
        f"half-block, displacement $\\times${MAG:.0f}",
        False,
        show_open=False,
    )
    _draw_block(
        axes[1],
        res,
        (-0.04, 1.15),
        (H - 0.85, H + 0.55),
        "contact patch, same magnification",
        True,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ch07_hertz_block.pdf"))
    plt.close(fig)


def plot_pressure(cyl, wed):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    res = cyl["res"]
    a = cyl["a"]
    xx = np.linspace(0.0, 1.35 * a, 400)
    axes[0].plot(xx, hertz_line_pressure(xx, res.P, R, e_star(E, NU)), color="k", lw=1.1, label="Hertz")
    axes[0].plot(res.x, res.pressure, "o", ms=2.6, color=BLUE, label="nodes")
    axes[0].axvline(a, color=GREY, lw=0.7, ls=":")
    axes[0].set_xlim(0.0, 1.35 * a)
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("pressure (N/mm$^2$)")
    axes[0].set_title("cylinder")
    axes[0].legend(fontsize=7, frameon=False)

    wres = wed["res"]
    aw = wed["a"]
    xw = np.linspace(max(wed["x1"], 1e-4), 1.35 * aw, 400)
    off = wres.x > 0.0
    axes[1].plot(xw, wedge_pressure(xw, aw, THETA, e_star(E, NU)), color="k", lw=1.1, label="wedge")
    axes[1].plot(wres.x[off], wres.pressure[off], "o", ms=2.6, color=ORANGE, label="nodes, $x>0$")
    axes[1].axvline(aw, color=GREY, lw=0.7, ls=":")
    axes[1].set_xlim(0.0, 1.35 * aw)
    ymax = max(float(np.max(wres.pressure[off])), float(wed["p_th_x1"]))
    axes[1].set_ylim(0.0, 1.18 * ymax)
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("pressure (N/mm$^2$)")
    axes[1].set_title("wedge, apex omitted")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ch07_hertz_pressure.pdf"))
    plt.close(fig)


def main():
    estar = e_star(E, NU)
    u = np.linspace(1e-10, 1.0, 20001)
    wedge_I = float(np.trapz(np.arccosh(1.0 / u), u))

    coarse = run_cylinder(NX_COARSE, NY_COARSE)
    fine = run_cylinder(NX, NY)
    wed = run_wedge(WNX, WNY)
    sparse = indent_hertz_cylinder(R, DELTA, W=W, H=H, E=E, nu=NU, nx=NX, ny=NY, method="pdas")
    p_diff = float(np.max(np.abs(sparse.pressure - fine["res"].pressure)))
    p_scale = max(float(fine["res"].pressure.max()), 1.0)

    # Closed-form checks that do not use the finite-element solve.
    P_check = 1200.0
    a_check = hertz_line_half_width(P_check, R, estar)
    x_check = np.linspace(-a_check, a_check, 4001)
    p_check = hertz_line_pressure(x_check, P_check, R, estar)
    int_err = abs(float(np.trapz(p_check, x_check)) - P_check) / P_check
    a_w = 0.55
    P_w = wedge_load_from_a(a_w, THETA, estar)
    P_exact = a_w * estar * np.tan(THETA)
    load_err = abs(P_w - P_exact) / P_exact

    plot_block(fine)
    plot_pressure(fine, wed)

    res = fine["res"]
    with open(os.path.join(TAB, "ch07_hertz.tex"), "w", encoding="utf-8") as fh:
        fh.write(
            "\\begin{tabular}{lrrrrr}\n\\toprule\n"
            "case & nodes & $a$ (mm) & last closed (mm) & first open (mm) & "
            "pressure error \\\\\n\\midrule\n"
        )
        fh.write(
            f"cylinder, coarse & {coarse['nodes']} & {coarse['a']:.4f} & "
            f"{coarse['chk']['last_active']:.4f} & {coarse['chk']['first_open']:.4f} & "
            f"{pct(coarse['inner'])}\\,\\% \\\\\n"
        )
        fh.write(
            f"cylinder & {fine['nodes']} & {fine['a']:.4f} & "
            f"{fine['chk']['last_active']:.4f} & {fine['chk']['first_open']:.4f} & "
            f"{pct(fine['inner'])}\\,\\% \\\\\n"
        )
        fh.write(
            f"wedge & {wed['nodes']} & {wed['a']:.4f} & "
            f"{wed['chk']['last_active']:.4f} & {wed['chk']['first_open']:.4f} & "
            f"{pct(wed['inner'])}\\,\\% \\\\\n"
        )
        fh.write("\\bottomrule\n\\end{tabular}\n")

    lines = [
        f"E* = {estar:.6g}",
        f"cylinder P = {res.P:.6g}",
        f"cylinder a = {fine['a']:.6g}",
        f"cylinder last closed = {fine['chk']['last_active']:.6g}",
        f"cylinder first open = {fine['chk']['first_open']:.6g}",
        f"cylinder p0 = {fine['p0']:.6g}",
        f"cylinder p0_FE = {fine['p0_fe']:.6g}",
        f"cylinder active = {res.n_active}",
        f"wedge P = {wed['res'].P:.6g}",
        f"wedge a = {wed['a']:.6g}",
        f"wedge last closed = {wed['chk']['last_active']:.6g}",
        f"wedge first open = {wed['chk']['first_open']:.6g}",
        f"wedge active = {wed['res'].n_active}",
    ]
    with open(os.path.join(TAB, "ch07_hertz_out.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    num("ctcHzE", "2.00\\times10^{5}")
    num("ctcHzNu", "0.29")
    num("ctcHzEstar", f"{estar:.0f}")
    num("ctcHzR", "20")
    num("ctcHzDelta", "0.012")
    num("ctcHzW", "10")
    num("ctcHzH", "7")
    num("ctcHzNx", str(NX))
    num("ctcHzNy", str(NY))
    num("ctcHzNodes", str(fine["nodes"]))
    num("ctcHzMag", f"{MAG:.0f}")
    num("ctcHzP", f"{res.P:.1f}")
    num("ctcHzA", f"{fine['a']:.3f}")
    num("ctcHzAfe", f"{fine['chk']['last_active']:.3f}")
    num("ctcHzAopen", f"{fine['chk']['first_open']:.3f}")
    num("ctcHzAerr", pct(fine["a_err"]))
    num("ctcHzBracket", "yes" if fine["chk"]["last_active"] <= fine["a"] <= fine["chk"]["first_open"] else "no")
    num("ctcHzP0", f"{fine['p0']:.1f}")
    num("ctcHzP0fe", f"{fine['p0_fe']:.1f}")
    num("ctcHzP0err", pct(fine["p0_err"]))
    num("ctcHzInner", pct(fine["inner"]))
    num("ctcHzInnerN", str(fine["n_inner"]))
    num("ctcHzActive", str(res.n_active))
    num("ctcHzAoverR", f"{fine['a'] / R:.3f}")
    num("ctcHzAoverW", f"{fine['a'] / W:.3f}")
    num("ctcHzAoverH", f"{fine['a'] / H:.3f}")
    num("ctcHzGap", sci(fine["chk"]["gap_min"]))
    num("ctcHzLam", sci(fine["chk"]["lam_min"]) if fine["chk"]["lam_min"] != 0 else "0")
    num("ctcHzComp", sci(fine["chk"]["comp"]))
    num("ctcHzOpen", f"{fine['chk']['open_gap']:.4f}")
    num("ctcHzTime", f"{fine['time']:.2f}")
    num("ctcHzCoarseAerr", pct(coarse["a_err"]))
    num("ctcHzCoarseP0err", pct(coarse["p0_err"]))
    num("ctcHzCoarseInner", pct(coarse["inner"]))
    num("ctcHzCoarseA", f"{coarse['a']:.3f}")
    num("ctcHzCoarseAfe", f"{coarse['chk']['last_active']:.3f}")
    num("ctcHzCoarseOpen", f"{coarse['chk']['first_open']:.3f}")
    num("ctcHzCoarseNodes", str(coarse["nodes"]))
    num("ctcHzCoarseNx", str(NX_COARSE))
    num("ctcHzCoarseNy", str(NY_COARSE))
    num("ctcHzSparseDiff", sci(p_diff / p_scale))
    num("ctcHzSparseP", f"{sparse.P:.1f}")
    num("ctcHzIntErr", sci(int_err))
    num("ctcHzWedgeI", f"{wedge_I:.5f}")
    num("ctcHzWedgeIerr", sci(abs(wedge_I - np.pi / 2) / (np.pi / 2)))
    num("ctcHzLoadErr", sci(load_err))
    num("ctcHzTheta", f"{THETA_DEG}")
    num("ctcHzWdelta", f"{WDELTA}")
    num("ctcHzWw", f"{WW:.0f}")
    num("ctcHzWh", f"{WH:.0f}")
    num("ctcHzWnx", str(WNX))
    num("ctcHzWny", str(WNY))
    num("ctcHzWnodes", str(wed["nodes"]))
    num("ctcHzWp", f"{wed['res'].P:.1f}")
    num("ctcHzWa", f"{wed['a']:.3f}")
    num("ctcHzWafe", f"{wed['chk']['last_active']:.3f}")
    num("ctcHzWaopen", f"{wed['chk']['first_open']:.3f}")
    num("ctcHzWaerr", pct(wed["a_err"]))
    num("ctcHzWbracket", "yes" if wed["chk"]["last_active"] <= wed["a"] <= wed["chk"]["first_open"] else "no")
    num("ctcHzWinner", pct(wed["inner"]))
    num("ctcHzWinnerN", str(wed["n_inner"]))
    num("ctcHzWactive", str(wed["res"].n_active))
    num("ctcHzWapex", f"{wed['p_apex']:.1f}")
    num("ctcHzWx1", f"{wed['x1']:.3f}")
    num("ctcHzWpx1", f"{wed['p_x1']:.1f}")
    num("ctcHzWpth", f"{wed['p_th_x1']:.1f}")
    num("ctcHzWgap", sci(wed["chk"]["gap_min"]))
    num("ctcHzWcomp", sci(wed["chk"]["comp"]))
    num(
        "ctcHzMachine",
        f"{platform.system()} {platform.release()}, {os.cpu_count()} CPUs, "
        f"Python {platform.python_version()}, NumPy {np.__version__}",
    )

    with open(os.path.join(TAB, "numbers_ch07_hertz.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by scripts/ch07_hertz.py -- do not edit\n")
        for key, value in NUM.items():
            fh.write(f"\\newcommand{{\\{key}}}{{{value}\\xspace}}\n")

    print("E*", estar)
    print("cylinder", res.P, fine["a"], fine["chk"]["last_active"], fine["chk"]["first_open"], fine["p0"], fine["p0_fe"], fine["p0_err"], fine["inner"], fine["time"], fine["n_inner"])
    print("coarse", coarse["a"], coarse["chk"]["last_active"], coarse["chk"]["first_open"], coarse["p0_err"], coarse["inner"], coarse["nodes"])
    print("wedge", wed["res"].P, wed["a"], wed["chk"]["last_active"], wed["chk"]["first_open"], wed["inner"], wed["n_inner"], wed["p_apex"], wed["p_x1"], wed["p_th_x1"], wed["time"], wed["nodes"])
    print("sparse", sparse.P, p_diff / p_scale)
    print("checks", fine["chk"], wed["chk"])
    print("integrals", int_err, wedge_I, load_err)
    print("a/R", fine["a"] / R, "a/W", fine["a"] / W, "a/H", fine["a"] / H)
    print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
