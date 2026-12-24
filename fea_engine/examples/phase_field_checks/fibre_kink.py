# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fibre_kink.py -- does a phase-field crack turn towards the fibres by the amount Griffith's criterion predicts?

A square with an edge crack is loaded by the mode I displacement field of a semi-infinite crack.  The elasticity is isotropic;
only the toughness depends on direction: ``Gc`` along the fibres and ``ratio * Gc`` across them (``fibre_tensor``).  The kink
angle and the load at the kink are compared with ``kink_angle`` (largest G / Gc), which uses no phase field.

  python fibre_kink.py [--n 80] [--workers 4]                                                    (~10 min) writes fibre_kink.png

References (methods in this module are adopted from)
----------------------------------------------------
- Teichtmeister et al. (2017) Int. J. Non-Linear Mech. 97:1; Cotterell & Rice (1980) Int. J. Fract. 16:155.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fea_engine.fracture import slit_rectangle_mesh
from fea_engine.phase_field import PhaseFieldFE
from fea_engine.phase_field_anisotropic import fibre_tensor, kink_angle

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
E, NU, GC = 210.0, 0.3, 2.7e-3
CASES = [(0, 1.0), (30, 1.5), (30, 2.0), (30, 3.0), (45, 2.0), (60, 2.0), (60, 3.0)]


def run(job):
    angle, ratio, n, cells = job
    nodes, el, _ = slit_rectangle_mesh(-0.5, 0.5, -0.5, 0.5, n, n, (-0.5, 0.0))
    ell = cells / n
    m = PhaseFieldFE(nodes, el, E, NU, GC, ell, model="AT2", split="spectral", irreversibility="bound",
                     A=None if ratio == 1.0 else fibre_tensor(angle, ratio))
    x, y = nodes.T
    r, th = np.hypot(x, y), np.arctan2(y, x)
    low = np.ones(len(nodes), bool)                                     # nodes of the lower crack face: theta = -pi
    low[el[nodes[el].mean(axis=1)[:, 1] > 0].ravel()] = False
    th[(abs(y) < 1e-9) & (x < -1e-9) & low] = -np.pi
    f = np.sqrt(r / (2 * np.pi)) * (1 + NU) / E * (3 - 4 * NU - np.cos(th))
    u = np.c_[f * np.cos(th / 2), f * np.sin(th / 2)]                      # K_I = 1
    edge = np.flatnonzero(np.abs(nodes).max(axis=1) > 0.5 - 1e-9)
    dofs, unit = np.r_[2 * edge, 2 * edge + 1], np.r_[u[edge, 0], u[edge, 1]]
    K0 = np.sqrt(GC * E / (1 - NU ** 2))
    onset = np.nan
    for k in np.arange(0.8, 2.6, 0.03):
        info = m.step(dofs, k * K0 * unit, solver="staggered", tol_energy=1e-6, tol_d=2e-3, max_iter=1500)
        if not info["converged"]:
            return angle, ratio, np.nan, np.nan, m.d, "no convergence"
        grown = r[(m.d > 0.95) & (x > 0)].max(initial=0.0)
        if np.isnan(onset) and grown > 2 * ell:                            # later loads are higher: K falls as the crack grows
            onset = k
        if grown > 0.16:
            break
    # crack line: damage-weighted centre of each ring around the tip
    rings = np.arange(2.5 * ell, 0.16, ell / 2)
    pts = []
    for a in rings:
        q = (abs(r - a) < 0.6 * ell) & (m.d > 0.8) & (x > 0)
        if q.any():
            pts.append((np.average(x[q], weights=m.d[q] ** 8), np.average(y[q], weights=m.d[q] ** 8)))
    pts = np.array(pts)
    slope = np.degrees(np.arctan2(pts[:, 0] @ pts[:, 1], pts[:, 0] @ pts[:, 0]))    # straight line through the tip
    return angle, ratio, slope, onset, m.d, pts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=80)
    p.add_argument("--cells", type=float, default=3.0, help="elements per ell")
    p.add_argument("--workers", type=int, default=4)
    o = p.parse_args()
    with ProcessPoolExecutor(o.workers) as pool:
        res = list(pool.map(run, [(a, q, o.n, o.cells) for a, q in CASES], chunksize=1))
    base = res[0][3]
    for angle, ratio, slope, k, _d, _p in res:
        t, f = kink_angle(0.0, fibre_tensor(angle, ratio))
        print("fibres %2d deg, ratio %.1f: kink %5.1f deg (theory %5.1f)   load / isotropic %.2f (theory %.2f)" % (angle, ratio, slope, t, k / base, f))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4), layout="constrained")
    nodes, el, _ = slit_rectangle_mesh(-0.5, 0.5, -0.5, 0.5, o.n, o.n, (-0.5, 0.0))
    tri = np.vstack([el[:, [0, 1, 2]], el[:, [0, 2, 3]]])
    for x, (angle, ratio, slope, k, d, _p) in zip(ax.ravel(), res):
        x.tripcolor(nodes[:, 0], nodes[:, 1], tri, d, cmap="magma_r", vmin=0, vmax=1, shading="gouraud")
        x.plot([-0.5, 0], [0, 0], color="k", lw=2)
        t = np.radians(kink_angle(0.0, fibre_tensor(angle, ratio))[0])
        x.plot([0, 0.3 * np.cos(t)], [0, 0.3 * np.sin(t)], "--", color="#2a788e", lw=2, label="theory")
        a = np.radians(angle)
        for c in np.arange(-1.5, 1.6, 0.25) if ratio > 1 else ():
            x.plot([-2 * np.cos(a) - c * np.sin(a), 2 * np.cos(a) - c * np.sin(a)], [-2 * np.sin(a) + c * np.cos(a), 2 * np.sin(a) + c * np.cos(a)], color="0.85", lw=0.6, zorder=0.5)
        x.set(xlim=(-0.2, 0.4), ylim=(-0.25, 0.35), aspect="equal", title="isotropic" if ratio == 1 else "fibres %d deg, %g times tougher across" % (angle, ratio))
        x.legend(loc="lower right", fontsize=9)
    x = ax[1, 3]
    q = np.array([(kink_angle(0.0, fibre_tensor(a, r_))[0], s) for a, r_, s, *_ in res])
    x.plot([0, 60], [0, 60], color="0.7")
    x.plot(q[:, 0], q[:, 1], "o", color="#d1495b")
    x.set(xlabel="kink angle, Griffith theory (deg)", ylabel="kink angle, phase field (deg)", aspect="equal")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
