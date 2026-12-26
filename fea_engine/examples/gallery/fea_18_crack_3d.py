# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_18_crack_3d.py -- Example Gallery: a corner crack grows through a square bar (3-D phase field).

A quarter-circular crack at one edge of a bar, bar pulled lengthwise.  The front is curved, so there is no 2-D version of this problem.
Half of the bar (symmetry at the crack plane).  Writes the figure and a .vtu file for ParaView.  About 2 minutes.
The material data are those of the usual phase-field benchmarks (kN, mm).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine import PhaseFieldFE3D
from fea_engine.export import write_vtu
from fea_engine.mesh import box_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
N, ELL, RADIUS = 22, 0.1, 0.35


def main():
    m = box_mesh(1.0, 1.0, 1.0, N, N, 11)
    m.nodes[:, 2] **= 1.7                                                          # shorter elements at the crack plane z = 0
    x = m.nodes
    h = x[x[:, 2] > 0, 2].min()
    bar = PhaseFieldFE3D(x, m.elements, 210.0, 0.3, Gc=2.7e-3 / (1 + 0.75 * h / ELL), ell=ELL, model="AT1", irreversibility="bound")
    plane, r = x[:, 2] < 1e-9, np.hypot(x[:, 0], x[:, 1])
    bar.initialize_crack(plane & (r < RADIUS))
    top = np.flatnonzero(x[:, 2] > 1 - 1e-9)
    corner = np.flatnonzero((x > 1 - 1e-9).all(axis=1))[0]
    held = np.unique(np.r_[3 * np.flatnonzero(plane & (r >= RADIUS)) + 2, 3 * top, 3 * top + 1, 3 * top + 2])
    grid = x[plane][:, 0], x[plane][:, 1]
    fronts, curve = [(0.0, bar.d[plane].copy())], [(0.0, 0.0)]
    for v in np.linspace(1e-3, 6e-3, 11):
        target = np.where(np.isin(held, 3 * top + 2), v, 0.0)
        while True:                                                             # in pieces of 6 iterations, to see the running crack
            info = bar.step(held, target, max_iter=6)
            if info["converged"]:
                break
            bar.U, bar.d = info["U"], info["d"]
            if abs(bar.d[plane] - fronts[-1][1]).mean() > 0.07:
                fronts.append((v, bar.d[plane].copy()))
        curve.append((v, float(info["reaction"][3 * top + 2].sum())))
        print("displacement %.2f um: force %.3f kN, cracked area %.2f mm2" % (1e3 * v, curve[-1][1], 2 * (bar.d[plane] > 0.95).mean() / 2))
    write_vtu(os.path.join(HERE, "fea_18_crack_3d.vtu"), mesh=m, point_data={"damage": bar.d, "displacement": bar.U.reshape(-1, 3)})

    fig = plt.figure(figsize=(15, 4.8), layout="constrained")
    ax = [fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3, projection="3d")]
    c = np.array(curve)
    ax[0].plot(1e3 * c[:, 0], c[:, 1], "o-", ms=4, color="#2a788e")
    ax[0].set(title="Force on the bar", xlabel="displacement (um)", ylabel="force (kN)", xlim=(0, None), ylim=(0, None))
    for i, (v, d) in enumerate(fronts):
        ax[1].tricontour(*grid, d, [0.95], colors=[plt.cm.viridis(i / max(len(fronts) - 1, 1))])
    ax[1].set(title="Crack front while the crack runs", aspect="equal", xlabel="mm", ylabel="mm", xlim=(0, 1), ylim=(0, 1))
    U = x + 25 * bar.U.reshape(-1, 3)
    n = [N + 1, N + 1, 12]
    G, D = U.reshape(n[2], n[1], n[0], 3), bar.d.reshape(n[2], n[1], n[0])
    for s in (np.s_[:, 0, :], np.s_[:, :, 0], np.s_[:, -1, :], np.s_[:, :, -1], np.s_[-1, :, :]):
        P, q = G[s], D[s]
        for sign in (1, -1):
            ax[2].plot_surface(P[..., 0], P[..., 1], sign * P[..., 2], facecolors=plt.cm.magma_r(np.clip(q, 0, 1)), rstride=1, cstride=1, shade=False, lw=0)
    ax[2].set(title="Broken bar (displacements x 25)", box_aspect=(1, 1, 2))
    ax[2].view_init(18, -140)
    ax[2].set_axis_off()
    fig.savefig(os.path.join(HERE, "fea_18_crack_3d.png"), dpi=110)
    return corner


if __name__ == "__main__":
    main()
