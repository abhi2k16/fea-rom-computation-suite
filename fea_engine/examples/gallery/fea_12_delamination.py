# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_12_delamination.py -- Example Gallery: delamination of a composite with the sharp-interface phase-field model.

Panel 1: a mixed-mode bending (MMB) test on AS4/PEEK, `DelaminationSpecimen`, loaded through its lever: deformed shape (scale 1),
         bending stress and the crack front.
Panel 2: stiffness left around a grown DCB crack.  The classical AT2 model (weak band) softens the arms next to the crack; the
         sharp-interface model softens one element layer only.
Panel 3: DCB load curves of both models against linear elastic fracture mechanics (LEFM).  This is why the sharp-interface model
         gives the right load at a much larger phase-field length.
Printed: MMB peak against the measured 275.35 N (NASA/TM-2002-211737) and DCB toughness from the load curves.  About 3 minutes.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine import DelaminationSpecimen
from fea_engine.phase_field_delamination import apparent_toughness, run_delamination
from fea_engine.phase_field_sharp_interface import run_sharp_delamination

HERE = os.path.dirname(os.path.abspath(__file__))
MAT = dict(E11=122700.0, E33=10100.0, G13=5500.0, nu12=0.25, nu13=0.25, nu23=0.45, G_Ic=0.969, G_IIc=1.719, sigma_c=80.0, tau_c=100.0,
           width=25.4, arm_thickness=1.56, length=102.0, half_span=51.0)
ELL = 0.33


def triangles(q):
    return np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def mmb(ax):
    s = DelaminationSpecimen("mmb", MAT, 34.1, c=42.2)
    r = s.run(np.r_[2.0, 4.0, np.arange(4.6, 6.2, 0.15)], stop_drop=0.9)
    m = s.m
    print("MMB 50%% mode II: peak %.1f N, measured 275.35 N; crack front at %.1f mm (start 34.1 mm)" % (r["P"].max(), s.front()))
    U = m.U.reshape(-1, 2)
    X = m.nodes + U
    arms = ~m.layer
    sig = ((m.fe._opB @ m.U).reshape(-1, 3) @ m.fe.C.T)[:, 0].reshape(m.fe.ne, -1).mean(axis=1)[arms]
    q = m.elems[arms]
    im = ax.tripcolor(X[:, 0], X[:, 1], triangles(q), facecolors=np.r_[sig, sig], cmap="RdBu_r", vmin=-700, vmax=700)
    f = s.front()
    k = np.argmin(abs(m.nodes[:, 0] - f) + 10 * abs(m.nodes[:, 1]))
    ax.annotate("crack front", X[k], (X[k][0] + 6, X[k][1] + 7), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)", title="MMB test, deformed shape: bending stress (MPa)")
    plt.colorbar(im, ax=ax, orientation="horizontal", shrink=0.45, pad=0.02, aspect=50)


def dcb(ax_field, ax_curve):
    amps = np.r_[0.5, 0.7, np.arange(0.8, 1.41, 0.05)]
    base = dict(L=30.0, a0=15.0, window=(1.5, 6.0), ell=ELL)
    c, m, tab = run_sharp_delamination("dcb", amps, sigma_c=0.1, **base)
    kw = dict(base, ell_over_dy=5, band=1, split="amor", model="AT2", effective_gc="williams", gc_strip=True, row_bias=0.01,
              irreversibility="bound")
    rec, a, at2 = run_delamination("dcb", schedule=amps * tab["amp_c"], solver="monolithic", tol_res=1e-6, **kw)
    lef = rec.results["lefm"]
    x_at2, F_at2 = a["amp"] / lef["amp_c"], a["force"] / lef["force_c"]
    G = apparent_toughness(a, "dcb", a_span=5.5, a_step=0.5, **kw)["G_ratio"]
    print("DCB toughness from the load curve / G during growth: sharp interface %.2f, AT2 %.2f" % (
        np.nanmean(c["G_ratio"][-4:]), np.nanmean(G[-4:])))
    # LEFM: same amplitude, crack length at which G = Gc on the elastic K(a) curve
    amp_eq = np.sqrt(-2 * tab["Gc"] / tab["dK"]) / tab["amp_c"]
    k = tab["a"] >= 15.0 - 1e-9
    ax_curve.plot(np.r_[0, amp_eq[k]], np.r_[0, amp_eq[k] * tab["amp_c"] * tab["K"][k] / tab["force_c"]], "k--", lw=1.3, label="LEFM")
    ax_curve.plot(np.r_[0, c["amp"]], np.r_[0, c["force"]], color="#2a788e", lw=2, label="sharp interface")
    ax_curve.plot(np.r_[0, x_at2], np.r_[0, F_at2], color="#d1495b", lw=2, label="AT2, corrected band")
    ax_curve.set(xlabel="displacement / LEFM onset", ylabel="load / LEFM onset", title="DCB load curve, same length scale", xlim=(0, 1.42),
                 ylim=(0, 1.1))
    ax_curve.legend(fontsize=9, loc="lower right")
    # stiffness left: AT2 in the lower half of the picture, sharp interface in the upper half
    g_at2 = ((1 - at2._dgp(at2.d)) ** 2).mean(axis=1)
    g_sh = np.ones(m.fe.ne)
    g_sh[m.layer] = (1 / (1 + m.c1 * m.w)).reshape(-1, 4).mean(axis=1)
    for mod, g, off in ((m, g_sh, 1.35), (at2, g_at2, -1.35)):
        nodes = (mod.nodes if mod is at2 else m.nodes)
        im = ax_field.tripcolor(nodes[:, 0], nodes[:, 1] + off, triangles(mod.elems), facecolors=np.r_[g, g], cmap="viridis", vmin=0, vmax=1)
    ax_field.axhline(0, color="white", lw=6)
    ax_field.text(18.6, 1.75, "sharp interface:\none layer softened", fontsize=10)
    ax_field.text(18.6, -0.75, "AT2:\narms softened too", fontsize=10)
    ax_field.set(xlim=(14.2, 21), ylim=(-2.6, 2.6), xlabel="x (mm)", title="Stiffness left around the DCB crack")
    ax_field.set_yticks([])
    plt.colorbar(im, ax=ax_field, orientation="horizontal", shrink=0.7, pad=0.02, aspect=40, label="1 = intact, 0 = broken")


def main():
    fig = plt.figure(figsize=(14, 8.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 1.9))
    mmb(fig.add_subplot(gs[0, :]))
    dcb(fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    fig.savefig(os.path.join(HERE, "fea_12_delamination.png"), dpi=130)


if __name__ == "__main__":
    main()
