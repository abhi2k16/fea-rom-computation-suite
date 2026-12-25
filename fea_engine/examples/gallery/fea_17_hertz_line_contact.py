# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_17_hertz_line_contact.py -- Example Gallery: quantitative 2-D Hertz
and wedge contact.

A plane-strain Quad4 block is indented by a rigid profile (parabola =
Hertz cylinder, or a wedge). Contact is the package's exact Signorini
LCP (solve_contact_static), not penalty. The punch indent is prescribed;
the line-load P is read from the reactions; a and p(x) are compared with
Johnson's closed forms at that P (not by fitting a from the FE patch).

Panel 1: deformed half-block and the parabolic punch.
Panel 2: Hertz pressure vs theory.
Panel 3: wedge pressure vs theory.

fea_03 remains the qualitative wrapping-a-circle demo (penalty, friction).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection

from fea_engine.contact_hertz import (
    e_star,
    hertz_line_half_width,
    hertz_line_peak,
    hertz_line_pressure,
    wedge_half_width,
    wedge_pressure,
    indent_hertz_cylinder,
    indent_wedge,
)

OUT = Path(__file__).resolve().parent
E, NU = 2.1e5, 0.3
R = 10.0
DELTA = 0.04
THETA = np.deg2rad(6.0)


def plot_block(ax, res, title, profile_fn):
    mesh, U = res.mesh, res.U
    undeformed = mesh.nodes[mesh.elements]
    ax.add_collection(LineCollection(
        [np.vstack([q, q[0]]) for q in undeformed],
        colors="0.8", linewidths=0.4, linestyles="dashed",
    ))
    disp = U.reshape(-1, 2)
    mag = 8.0
    quads = (mesh.nodes + mag * disp)[mesh.elements]
    ax.add_collection(PolyCollection(
        quads, facecolor="steelblue", alpha=0.65, edgecolors="0.25", linewidths=0.25,
    ))
    top_y = float(np.max(mesh.nodes[:, 1]))
    xs = np.linspace(0.0, float(np.max(mesh.nodes[:, 0])), 200)
    punch = top_y - res.delta + np.array([profile_fn(x) for x in xs])
    ax.plot(xs, punch, "k-", lw=1.4, label="rigid profile")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="lower right")


def main():
    Estar = e_star(E, NU)
    cyl = indent_hertz_cylinder(R, DELTA, E=E, nu=NU, nx=36, ny=18, W=8.0, H=8.0)
    wed = indent_wedge(THETA, 0.05, E=E, nu=NU, nx=36, ny=18, W=6.0, H=6.0)

    a = hertz_line_half_width(cyl.P, R, Estar)
    p0 = hertz_line_peak(cyl.P, a)
    a_w = wedge_half_width(wed.P, THETA, Estar)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0), constrained_layout=True)
    plot_block(
        axes[0], cyl,
        f"Hertz indent (disp. x{8:.0f})",
        lambda xi: xi ** 2 / (2.0 * R),
    )

    xt = np.linspace(0.0, 1.15 * max(a, cyl.a_fe), 300)
    axes[1].plot(xt, hertz_line_pressure(xt, cyl.P, R, Estar), "k-", label="Hertz")
    axes[1].plot(cyl.x, cyl.pressure, "o", ms=4, color="C3", label="FE (exact LCP)")
    axes[1].axvline(a, color="0.5", ls="--", lw=0.8, label=f"a theory={a:.3f}")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("pressure")
    axes[1].set_title("Cylinder: p(x)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 1.2 * max(a, cyl.a_fe, 1e-6))

    xw = np.linspace(1e-4, 1.15 * max(a_w, wed.a_fe), 400)
    axes[2].plot(xw, wedge_pressure(xw, a_w, THETA, Estar), "k-", label="Johnson wedge")
    axes[2].plot(wed.x, wed.pressure, "o", ms=4, color="C0", label="FE (exact LCP)")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("pressure")
    axes[2].set_title("Wedge: p(x)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim(0, 1.2 * max(a_w, wed.a_fe, 1e-6))

    fig.suptitle("Line contact — exact Signorini vs Johnson (fea_engine)", fontsize=12)
    out = OUT / "fea_17_hertz_line_contact.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.name}")

    band = (cyl.x > 0.15 * a) & (cyl.x < 0.85 * a) & (cyl.pressure > 0)
    p_th = hertz_line_pressure(cyl.x, cyl.P, R, Estar)
    rel = np.abs(cyl.pressure[band] - p_th[band]) / p0 if band.any() else np.array([np.nan])
    print(
        f"CHECK  Hertz  P={cyl.P:.3f}  a_fe={cyl.a_fe:.4f} vs a={a:.4f}  "
        f"({100 * abs(cyl.a_fe - a) / a:.1f}%);  "
        f"p0_fe={cyl.pressure.max():.1f} vs p0={p0:.1f}  "
        f"({100 * abs(cyl.pressure.max() - p0) / p0:.1f}%);  "
        f"inner-patch mean rel {100 * float(rel.mean()):.1f}%;  "
        f"active {cyl.n_active}"
    )
    print(
        f"CHECK  wedge  P={wed.P:.3f}  a_fe={wed.a_fe:.4f} vs a={a_w:.4f}  "
        f"({100 * abs(wed.a_fe - a_w) / max(a_w, 1e-12):.1f}%);  "
        f"active {wed.n_active}"
    )


if __name__ == "__main__":
    main()
