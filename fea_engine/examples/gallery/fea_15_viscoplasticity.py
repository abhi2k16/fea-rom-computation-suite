# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_15_viscoplasticity.py -- Example Gallery: deformation that is permanent and depends on the loading speed.

Panel 1: metal in cyclic tension-compression, slow and fast (Lemaitre-Chaboche model), with the known stable amplitude of the slow case.
Panel 2: stress around the bore of a thick cylinder under pressure: elastic at first, redistributed by creep, exact steady state.
Panel 3: carbon/epoxy ply pulled across the fibres at three speeds, from a unit cell with viscoplastic epoxy.
All material data are made up for illustration; do not use them for design.  About 15 seconds.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.elements.base import gauss_product
from fea_engine.elements.solids import Quad8PlaneStress
from fea_engine.homogenization import fibre_cell_mesh, orthotropic_solid
from fea_engine.mesh import rectangle_mesh
from fea_engine.viscoplasticity import ViscoplasticCell, ViscoplasticMaterial, ViscoplasticStructure

HERE = os.path.dirname(os.path.abspath(__file__))
FREE = [np.nan] * 5


def cycles(ax):
    E, sy, C, g, a = 200.0, 0.2, 40.0, 200.0, 0.01                                 # GPa
    for rate, col in ((1e-7, "#2a788e"), (1e-2, "#d1495b")):
        m = ViscoplasticMaterial(E, 0.3, sy, K=0.4, n=6, kinematic=((C, g),))
        T = 4 * a / rate                                                          # one cycle
        cell = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), m)
        e, s = cell.run(np.linspace(0, 3 * T, 601), strain=lambda t: np.r_[a * (1 - 4 * abs((t / T + 0.75) % 1 - 0.5)), FREE])
        ax.plot(100 * e[:, 0], 1000 * s[:, 0], color=col, label="strain rate %.0e per s" % rate)
        top = s[-201:, 0].max()
        ap = a - top / E
        exact = sy + C / g * np.tanh(g * ap) + 0.4 * rate ** (1 / 6)
        print("cycle at %.0e/s: amplitude %.0f MPa, formula %.0f MPa" % (rate, 1000 * top, 1000 * exact))
    ax.set(xlabel="strain (%)", ylabel="stress (MPa)", title="Metal, cyclic loading at two speeds")
    ax.legend(loc="lower right")


def ring(a, b, nr, nt):
    """Quarter ring of Quad8 elements, nodal forces of a unit inner pressure, symmetry supports."""
    r, th = a * (b / a) ** np.linspace(0, 1, 2 * nr + 1), np.linspace(0, np.pi / 2, 2 * nt + 1)
    idx, x = {}, []
    for i in range(2 * nr + 1):
        for j in range(2 * nt + 1):
            if not (i % 2 and j % 2):
                idx[i, j] = len(x)
                x.append([r[i] * np.cos(th[j]), r[i] * np.sin(th[j])])
    x = np.array(x)
    el = np.array([[idx[i + p, j + q] for p, q in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))]
                   for i in range(0, 2 * nr, 2) for j in range(0, 2 * nt, 2)])
    f = np.zeros(x.size)
    for j in range(0, 2 * nt, 2):                                                 # edge integrals of pressure times normal
        k = np.array([idx[0, j + q] for q in range(3)])
        for g, w in zip((-np.sqrt(0.6), 0, np.sqrt(0.6)), (5 / 9, 8 / 9, 5 / 9)):
            t = np.array([g - 0.5, -2 * g, g + 0.5]) @ x[k]
            f[np.c_[2 * k, 2 * k + 1]] += w * np.outer([g * (g - 1) / 2, 1 - g * g, g * (g + 1) / 2], [t[1], -t[0]])
    return (x, el), f * np.sign(f.sum()), np.r_[2 * np.flatnonzero(x[:, 0] < 1e-9), 2 * np.flatnonzero(x[:, 1] < 1e-9) + 1]


def cylinder(ax):
    a, b, n, p = 1.0, 2.0, 5.0, 0.1
    mesh, f, fixed = ring(a, b, 8, 5)
    s = ViscoplasticStructure(mesh, ViscoplasticMaterial.norton(150.0, 0.3, 1.0, n), fixed, quad_order=2)
    N = np.array([Quad8PlaneStress().shape_and_derivs(q)[0] for q in gauss_product(2, 2)[0]])
    x = np.einsum("qn,end->eqd", N, mesh[0][mesh[1]]).reshape(-1, 2)
    r = np.hypot(*x.T)
    c, z = x[:, 0] / r, x[:, 1] / r

    def hoop():
        return s.sig[:, 0] * z * z + s.sig[:, 1] * c * c - 2 * s.sig[:, 3] * c * z
    times = np.r_[0, np.geomspace(1e-3, 1e3, 60)]
    for i, t in enumerate(times):
        s.step(t - s.time, force=p * f)
        if i in (0, 30, 60):
            o = np.argsort(r)
            ax.plot(r[o], hoop()[o] / p, "o", ms=3.5, mfc="none", color=plt.cm.viridis(i / 75), label="t = %.3g s" % t)
    q = np.linspace(a, b, 100)
    D = (b / a) ** (2 / n) - 1
    ax.plot(q, (1 + (b / q) ** 2) / ((b / a) ** 2 - 1), "--", color="0.5", lw=1, label="exact, elastic")
    ax.plot(q, (1 + (2 / n - 1) * (b / q) ** (2 / n)) / D, color="0.2", lw=1, label="exact, steady creep")
    print("cylinder: steady hoop stress within %.3f%% of the pressure" % (100 * np.abs(hoop() / p - (1 + (2 / n - 1) * (b / r) ** (2 / n)) / D).max()))
    ax.set(xlabel="radius / inner radius", ylabel="hoop stress / pressure", title="Thick cylinder under constant pressure")
    ax.legend(fontsize=8.5)


def ply(ax):
    fibre = orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, 0.239, 0.239, 0.311, "z")
    epoxy = ViscoplasticMaterial(3.35, 0.35, 0.03, Q=0.03, b=80.0, K=0.08, n=8)
    mesh, phase = fibre_cell_mesh(0.59, "hexagonal", h=0.25)
    for rate, col in ((1e-6, "#440154"), (1e-3, "#2a788e"), (1.0, "#d1495b")):
        t = 0.02 / rate * np.r_[np.linspace(0, 1, 26), np.linspace(1.08, 1.4, 5)]
        e, s = ViscoplasticCell(mesh, [epoxy, fibre], phase).run(t, strain=lambda v: np.r_[rate * min(v, 2 * 0.02 / rate - v), FREE])
        ax.plot(100 * e[:, 0], 1000 * s[:, 0], color=col, label="%.0e per s" % rate)
        print("ply at %.0e/s: stress at 2%% strain %.0f MPa" % (rate, 1000 * s[25, 0]))
    ax.set(xlabel="strain across the fibres (%)", ylabel="stress (MPa)", title="Carbon/epoxy ply at three speeds, then unloaded")
    ax.legend(title="strain rate")


def main():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.7), layout="constrained")
    cycles(ax[0])
    cylinder(ax[1])
    ply(ax[2])
    fig.savefig(os.path.join(HERE, "fea_15_viscoplasticity.png"), dpi=110)


if __name__ == "__main__":
    main()
