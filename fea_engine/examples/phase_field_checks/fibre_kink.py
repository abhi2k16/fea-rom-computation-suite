# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fibre_kink.py -- does a phase-field crack turn towards the fibres by the amount Griffith's criterion predicts?

A square with an edge crack is loaded by the mode I displacement field of a semi-infinite crack.  The elasticity is isotropic;
only the toughness depends on direction: ``Gc`` along the fibres and ``ratio * Gc`` across them (``fibre_tensor``).  The kink
angle and the load at the kink are compared with ``kink_angle`` (largest G / Gc), which uses no phase field.

  python fibre_kink.py [--h 0.005] [--workers 4]                                                    (~45 min) writes fibre_kink.png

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


def mesh(h, fine=(-0.05, 0.3), half=1.0, growth=1.25):
    """Square of side ``2 half`` with a slit up to the origin; square cells of size ``h`` in ``fine`` x ``fine``, coarser outside."""
    def fill(length):
        d, step = [], h
        while sum(d) < length:
            step *= growth
            d.append(step)
        return np.cumsum(np.array(d) * length / sum(d))
    core = h * np.arange(round(fine[0] / h), round(fine[1] / h) + 1)
    g = np.r_[core[0] - fill(half + core[0])[::-1], core, core[-1] + fill(half - core[-1])]
    n, k = len(g) - 1, int(np.argmin(abs(g)))
    nodes, el, _ = slit_rectangle_mesh(0, n, 0, n, n, n, (0, k), k)        # grid indices, then moved to the graded positions
    return g[np.rint(nodes).astype(int)], el


def run(job):
    angle, ratio, h, cells = job
    nodes, el = mesh(h)
    ell = cells * h
    m = PhaseFieldFE(nodes, el, E, NU, GC, ell, model="AT2", split="spectral", irreversibility="bound",
                     A=None if ratio == 1.0 else fibre_tensor(angle, ratio))
    x, y = nodes.T
    r, th = np.hypot(x, y), np.arctan2(y, x)
    upper = np.zeros(len(nodes), bool)
    upper[el[nodes[el].mean(axis=1)[:, 1] > 0].ravel()] = True
    th[(abs(y) < 1e-9) & (x < -1e-9) & ~upper] = -np.pi                    # lower crack face
    f = np.sqrt(r / (2 * np.pi)) * (1 + NU) / E * (3 - 4 * NU - np.cos(th))
    u = np.c_[f * np.cos(th / 2), f * np.sin(th / 2)]                      # K_I = 1
    edge = np.flatnonzero(np.abs(nodes).max(axis=1) > 1.0 - 1e-9)
    dofs, unit = np.r_[2 * edge, 2 * edge + 1], np.r_[u[edge, 0], u[edge, 1]]
    K0, onset = np.sqrt(GC * E / (1 - NU ** 2)), np.nan
    for k in np.arange(0.9, 2.6, 0.03):
        info = m.step(dofs, k * K0 * unit, solver="staggered", tol_energy=1e-6, tol_d=2e-3, max_iter=1500)
        if not info["converged"]:
            raise RuntimeError("no convergence")
        grown = r[(m.d > 0.95) & (x > 0)].max(initial=0.0)
        if np.isnan(onset) and grown > 2 * ell:                            # later loads are higher: K falls as the crack grows
            onset = k
        if grown > 0.22:
            break
    # crack line: principal axis of the strongly damaged nodes
    w = np.where((r > 3 * ell) & (r < 0.19) & (x > 0) & (m.d > 0.8), m.d ** 8, 0.0)
    v = np.linalg.eigh(np.cov(nodes.T, aweights=w))[1][:, -1]
    return angle, ratio, float(np.degrees(np.arctan(v[1] / v[0]))), onset, m.d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h", type=float, default=0.005, help="element size near the crack")
    p.add_argument("--cells", type=float, default=4.0, help="elements per ell")
    p.add_argument("--workers", type=int, default=4)
    o = p.parse_args()
    with ProcessPoolExecutor(o.workers) as pool:
        res = list(pool.map(run, [(a, q, o.h, o.cells) for a, q in CASES], chunksize=1))
    base = res[0][3]
    for angle, ratio, slope, k, _d in res:
        t, f = kink_angle(0.0, fibre_tensor(angle, ratio))
        print("fibres %2d deg, ratio %.1f: kink %5.1f deg (theory %5.1f)   load / isotropic %.2f (theory %.2f)" % (angle, ratio, slope, t, k / base, f))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4), layout="constrained")
    nodes, el = mesh(o.h)
    tri = np.vstack([el[:, [0, 1, 2]], el[:, [0, 2, 3]]])
    for x, (angle, ratio, slope, k, d) in zip(ax.ravel(), res):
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
