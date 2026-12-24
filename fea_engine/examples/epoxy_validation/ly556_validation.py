# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ly556_validation.py -- from epoxy tests to ply behaviour: LY556 epoxy and a T700/LY556 ply (2019 study, see References).

  python ly556_validation.py        writes ly556_validation.png     (~1 min)

Both models are fitted to two pulls of the pure epoxy (1200 and 12000 % per hour).  Predicted: the slowest pull, creep at 50 deg C
(with the temperature shift of the paper), the stiffness of the ply and its loop in cyclic shear.  The time-dependent
predictions FAIL; see README.md.

The data below were read from the figures embedded in the paper (about +-1 MPa in stress).

References (methods in this module are adopted from)
----------------------------------------------------
- I. Koch et al., "Evaluation and Modeling of the Fatigue Damage Behavior of Polymer Composites at Reversed Cyclic Loading" (2019) Materials 12:1727,
  doi 10.3390/ma12111727, open access: Table 1 (ply), Table 2 and eq. 3 (temperature shift), Fig. 8 (curves).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from pathlib import Path

import numpy as np

from fea_engine import (Material, MaxwellMaterial, UnitCell, ViscoelasticCell, ViscoplasticCell, ViscoplasticMaterial, engineering_constants,
                        fibre_cell_mesh, orthotropic_solid)
from fea_engine.mesh import rectangle_mesh

# pure epoxy at 23 deg C: strain (%), stress (MPa); key = strain rate in % per hour
PULL = {120: ([1.1, 1.6, 1.8, 2.1, 2.4, 2.8, 3.1, 3.4, 3.6, 3.8, 3.95], [31.7, 44.4, 49.3, 56.2, 62.2, 69.2, 73.6, 77.2, 79.4, 81.3, 82.4]),
        1200: ([0.5, 0.75, 1.0, 1.6, 1.8, 2.1, 2.4, 2.8, 3.1, 3.4, 3.6, 3.8, 3.95], [14.3, 21.8, 29.1, 46.0, 51.0, 58.2, 64.6, 72.3, 77.5, 81.8, 84.0, 86.3, 87.6]),
        12000: ([0.5, 0.75, 1.0, 1.6, 1.8, 2.1, 2.4, 2.8, 3.1, 3.4, 3.6, 3.8, 3.95], [15.3, 23.1, 30.0, 46.5, 51.6, 59.1, 65.1, 73.1, 78.8, 83.3, 84.7, 88.2, 89.8])}
# creep of the epoxy at 43 MPa and 50 deg C: time (s), lowest and highest strain (%) of the measured curves
CREEP = np.array([[500, 2.02, 2.47], [1000, 2.14, 2.64], [1900, 2.24, 2.76], [3500, 2.30, 2.80]])
# ply in cyclic shear at 25 deg C: strain (%), stress (MPa) loading, unloading; the test frequency is not given
LOOP = np.array([[0.407, 6.4, 4.8], [0.487, 9.4, 7.1], [0.568, 12.2, 9.6], [0.648, 15.1, 12.2], [0.729, 17.8, 14.8], [0.809, 20.6, 17.5], [0.89, 23.2, 20.3],
                 [0.97, 26.0, 22.8], [1.051, 28.6, 25.7], [1.131, 31.1, 28.4], [1.211, 33.5, 31.3], [1.292, 35.9, 34.2]])
LOOP_ENDS = np.array([[0.352, 3.8], [1.344, 36.8]])
PLY = dict(E1=(129.4, 5.4), E2=(8.05, 0.44), G12=(3.91, 0.19), nu12=(0.317, 0.0076))                    # tension, mean and spread, GPa

NU, FIBRES = 0.35, 0.61
SHIFT_50 = np.exp(-0.16667 / np.sqrt(0.0001188) * np.arctan(np.sqrt(0.0001188) * (50 - 23)))              # eq. 3
T700 = 1e3 * orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, 0.239, 0.239, 0.311, "z")                 # nominal carbon fibre, MPa
POINT = rectangle_mesh(1, 1, 1, 1)


def viscoplastic(a_T=1.0):
    """Fitted to the two faster pulls: rms error 1.4%."""
    E, K, n, C1, g1, C2, g2 = 2973.6, 35.309, 24.919, 10204.6, 227.15, 64432.0, 3153.1
    return ViscoplasticMaterial(E, NU, K=K * a_T ** (1 / n), n=n, kinematic=((C1, g1), (C2, g2)))


def viscoelastic(a_T=1.0):
    """Fitted to the two faster pulls up to 1.6% strain: rms error 1.4%.  Same loss in every decade from 1e-3 to 1e8 s."""
    return MaxwellMaterial.isotropic(3352.0, NU, [(0.03716, 0.03716, 10.0 ** k) for k in range(-3, 9)]).shifted(a_T)


MODELS = {"viscoplastic": (ViscoplasticCell, viscoplastic, "#2a788e", "-"), "linear viscoelastic": (ViscoelasticCell, viscoelastic, "#d1495b", "--")}


def history(cell, times, component, stress=None, strain=None):
    out = []
    for t in times:
        v = np.zeros(6) if stress else np.full(6, np.nan)
        v[component] = (stress or strain)(t)
        E, S = cell.step(max(t - cell.time, 0.0), **{"stress" if stress else "strain": v})
        out.append((np.ravel(E)[component] if np.ndim(E) == 1 else E[component, 0], np.ravel(S)[component] if np.ndim(S) == 1 else S[component, 0]))
    return np.array(out).T


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    mesh, phase = fibre_cell_mesh(FIBRES, "hexagonal", h=0.25)
    c = engineering_constants(UnitCell(mesh, [Material(2973.6, NU), T700], phase).solve())
    for k, (v, s) in PLY.items():
        x = c[k] / (1 if k == "nu12" else 1e3)
        print("ply %-4s predicted %.3g, measured %.3g +- %.2g  (%+.0f%%)" % (k, x, v, s, 100 * (x / v - 1)))
    for (rate, (e, s)), col in zip(PULL.items(), plt.cm.viridis((0.0, 0.4, 0.8))):
        ax[0].plot(e, s, "o", ms=4, mfc="none", color=col, label="%d %%/h%s" % (rate, "" if rate == 120 else " (fitted)"))
    ax[1].fill_between(CREEP[:, 0], CREEP[:, 1], CREEP[:, 2], color="0.8", label="range of the tests")
    ax[2].plot(np.r_[LOOP_ENDS[0, 0], LOOP[:, 0], LOOP_ENDS[1, 0]] - LOOP_ENDS[0, 0], np.r_[LOOP_ENDS[0, 1], LOOP[:, 1], LOOP_ENDS[1, 1]], color="0.3", label="test")
    ax[2].plot(np.r_[LOOP_ENDS[0, 0], LOOP[:, 0], LOOP_ENDS[1, 0]] - LOOP_ENDS[0, 0], np.r_[LOOP_ENDS[0, 1], LOOP[:, 2], LOOP_ENDS[1, 1]], color="0.3")
    print("test: shear loop %.2f GPa from end to end, area %.2f MPa%%" % (np.diff(LOOP_ENDS[:, 1])[0] / np.diff(LOOP_ENDS[:, 0])[0] / 10, np.trapezoid(LOOP[:, 1] - LOOP[:, 2], LOOP[:, 0])))
    for name, (Cell, material, col, ls) in MODELS.items():
        for (rate, (e, s)), c2 in zip(PULL.items(), plt.cm.viridis((0.0, 0.4, 0.8))):
            r = rate / 3.6e5
            x = np.unique(np.r_[0, np.linspace(0, 0.0395, 21), np.array(e) / 100])
            y = history(Cell(POINT, material()), x / r, 0, strain=lambda t: r * t)[1]
            q = np.interp(np.array(e) / 100, x, y) / s - 1
            print("%s, pull at %d %%/h: rms error %.1f%%, at the end %+.0f%%" % (name, rate, 100 * np.sqrt(np.mean(q ** 2)), 100 * q[-1]))
            ax[0].plot(100 * x, y, ls, color=c2, lw=1.2)
        t = np.unique(np.r_[np.linspace(0, 200, 9), np.geomspace(210, 6000, 25)])                            # loading time estimated from the figure
        y = 100 * history(Cell(POINT, material(SHIFT_50)), t, 0, stress=lambda t: 43 * min(t / 200, 1))[0]
        print("%s, creep at 50 deg C: strain at 1000 / 3500 s %.2f / %.2f%% (tests 2.14-2.64 / 2.30-2.80%%)" % ((name,) + tuple(np.interp([1000, 3500], t, y))))
        ax[1].plot(t, y, ls, color=col, label=name)
        f, n = 6.0, 10                                                          # frequency of the fatigue tests in the paper, assumed here
        t = np.r_[0, np.linspace(0, n / f, 24 * n + 1) + 1 / f]
        g, s = history(Cell(mesh, [material(), T700], phase), t, 4, stress=lambda t: 20.3 - 16.55 * np.cos(2 * np.pi * f * t))
        g, s = 100 * g[-25:], s[-25:]
        print("%s, shear loop: %.2f GPa from end to end, area %.2f MPa%%" % (name, np.ptp(s) / np.ptp(g) / 10, abs(np.trapezoid(s, g))))
        ax[2].plot(g - g.min(), s, ls, color=col, label=name)
    ax[0].set(xlabel="strain (%)", ylabel="stress (MPa)", title="LY556 epoxy, 23 °C (solid: viscoplastic, dashed: viscoelastic)", ylim=(0, 110))
    ax[1].set(xlabel="time (s)", ylabel="strain (%)", title="LY556 epoxy, creep at 43 MPa and 50 °C", ylim=(0, 3))
    ax[2].set(xlabel="shear strain from the lower turning point (%)", ylabel="shear stress (MPa)", title="T700/LY556 ply, cyclic shear, from epoxy data")
    for a in ax:
        a.legend(fontsize=9)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
