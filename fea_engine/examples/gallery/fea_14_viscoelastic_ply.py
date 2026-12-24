# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_14_viscoelastic_ply.py -- Example Gallery: creep of an epoxy bar and of a carbon/epoxy ply (generalised Maxwell material).

Panel 1: epoxy bar loaded for a day and unloaded: creep and recovery against the closed form.
Panel 2: ply under constant stress for 10 years, from a unit cell of elastic fibres in viscoelastic epoxy: strain relative to the
         sudden strain, for loading along and across the fibres and in shear.
Panel 3: stiffness across the fibres in the transformed domain, time stepping against the correspondence principle (elastic solves).
The epoxy relaxation data are made up for illustration (shear modulus falls by 60% over seven decades of time); do not use them
for design.  About 20 seconds.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.homogenization import fibre_cell_mesh, orthotropic_solid
from fea_engine.mesh import rectangle_mesh
from fea_engine.viscoelasticity import MaxwellMaterial, ViscoelasticCell, ViscoelasticStructure

HERE = os.path.dirname(os.path.abspath(__file__))
DAY, YEAR = 86400.0, 365.25 * 86400.0
CARBON = orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, 0.239, 0.239, 0.311, "z")                     # GPa, fibres along z
EPOXY = MaxwellMaterial.isotropic(3.35, 0.35, [(0.6 / 7, 0.0, 10.0 ** k) for k in range(2, 9)])


def bar(ax):
    g, tau, E, nu = 0.4, 0.5 * DAY, 3.35, 0.35                                    # one time constant: closed form exists
    G, K, Gi = E / (2 * (1 + nu)), E / (3 * (1 - 2 * nu)), (1 - g) * E / (2 * (1 + nu))

    def J(t):
        return np.where(t >= 0, (1 / Gi - (1 / Gi - 1 / G) * np.exp(-np.maximum(t, 0) * Gi / (G * tau))) / 3 + 1 / (9 * K), 0.0)
    mesh = rectangle_mesh(4, 1, 4, 1)
    x = mesh.nodes
    end = np.flatnonzero(x[:, 0] > 4 - 1e-9)
    s = ViscoelasticStructure(mesh, MaxwellMaterial.isotropic(E, nu, [(g, 0, tau)]), np.r_[2 * np.flatnonzero(x[:, 0] < 1e-9),
                              2 * np.flatnonzero(x[:, 1] < 1e-9) + 1], kind="plane stress")
    f = np.zeros(x.size)
    f[2 * end] = 0.5 * 0.01                                                      # 10 MPa
    t = np.linspace(0, DAY, 25)
    u = np.r_[s.run(t, force=f)[:, 2 * end[0]], s.run(DAY + t)[:, 2 * end[0]]] / 4
    T = np.r_[t, DAY + t]
    ref = 0.01 * (J(T) - np.where(np.arange(len(T)) >= len(t), J(T - DAY), 0.0))
    print("bar: largest difference to the closed form %.4f%% of the peak strain" % (100 * np.abs(u - ref).max() / ref.max()))
    ax.plot(T / DAY, 100 * u, "o", ms=4, mfc="none", color="#d1495b", label="finite elements")
    ax.plot(T / DAY, 100 * ref, color="#2a788e", label="closed form")
    ax.set(xlabel="time (days)", ylabel="strain (%)", title="Epoxy bar: 10 MPa for a day, then unloaded")
    ax.legend()


def ply(ax, ax2):
    mesh, phase = fibre_cell_mesh(0.59, "hexagonal", h=0.2)
    cell = ViscoelasticCell(mesh, [EPOXY, CARBON], phase)
    t = np.r_[0, np.geomspace(1, 10 * YEAR, 90)]
    S = cell.creep(t)
    for i, name, col in ((2, "along the fibres", "0.4"), (0, "across the fibres", "#2a788e"), (4, "shear along the fibres", "#d1495b")):
        ax.semilogx(t[1:] / DAY, S[1:, i, i] / S[0, i, i], color=col, label=name)
        print("ply, %s: sudden modulus %.2f GPa, strain after 10 years %.2f times the sudden strain" % (name, 1 / S[0, i, i], S[-1, i, i] / S[0, i, i]))
    G = 1 / np.array([np.linalg.inv(EPOXY.carson(1 / v))[3, 3] for v in t[1:]])
    ax.semilogx(t[1:] / DAY, G[0] / G, ":", color="k", label="epoxy alone, shear (approximate)")
    ax.set(xlabel="time under load (days)", ylabel="strain / sudden strain", title="Carbon/epoxy ply, 59% fibres: creep")
    ax.legend()
    s = np.geomspace(1e-7, 1e-2, 11)                                               # transform of the time-stepped relaxation
    tt = np.r_[0, np.geomspace(1, 1e10, 160)]
    C = cell.relaxation(tt)
    e = np.exp(-np.outer(s, tt))
    num = C[0, 0, 0] + ((np.diff(C[:, 0, 0]) / np.diff(tt)) * (e[:, :-1] - e[:, 1:])).sum(axis=1) / s
    ref = np.array([cell.carson(v)[0, 0] for v in s])
    print("ply: time stepping against the correspondence principle, largest difference %.4f%%" % (100 * np.abs(num / ref - 1).max()))
    ax2.semilogx(s, ref, color="#2a788e", label="correspondence principle (elastic solves)")
    ax2.semilogx(s, num, "o", mfc="none", color="#d1495b", label="from time stepping")
    ax2.set(xlabel="transform variable s (1/s)", ylabel="stiffness across the fibres (GPa)", title="Check of the unit cell")
    ax2.legend()


def main():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.7), layout="constrained")
    bar(ax[0])
    ply(ax[1], ax[2])
    fig.savefig(os.path.join(HERE, "fea_14_viscoelastic_ply.png"), dpi=110)


if __name__ == "__main__":
    main()
