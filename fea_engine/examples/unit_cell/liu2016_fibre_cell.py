# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Fibre composite with a plastic matrix: the test case of Liu, Bessa & Liu (2016), CMAME 306:319, Section 3.

60 fibres (30 %, E = 500 MPa, nu = 0.19) in an elasto-plastic matrix (E = 100 MPa, nu = 0.3), plane strain.  The article gives no
fibre coordinates: ``data/liu2016_fibre_centres.csv`` holds the centres read from its Fig. 3.  The curves of its full solution,
read from Figs. 5 and 7, are in ``data/liu2016_dns_curves.csv``.

Run: ``python liu2016_fibre_cell.py`` (element size 0.3 fibre radii, four load cases in parallel, about 7 minutes on 4 cores) or
``python liu2016_fibre_cell.py 0.45`` for a coarser and faster mesh.
"""
from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fea_engine import UnitCell, ViscoplasticCell, ViscoplasticMaterial, fibre_cell_mesh
from fea_engine.material import Material

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIBRE = Material(E=500.0, nu=0.19)
MATRIX = Material(E=100.0, nu=0.3)
STRAINS = np.array([.001, .002, .003, .004, .005, .0075, .01, .015, .02, .025, .03, .035, .04, .045, .048, .05])
CASES = [("linear", "tension"), ("linear", "shear"), ("power", "tension"), ("power", "shear")]


def power_law(p):
    """Eq. 48: yield stress ``0.1 + 0.3 p^0.4`` MPa and its slope."""
    p = np.maximum(p, 1e-12)
    return 0.1 + 0.3 * p ** 0.4, 0.12 * p ** -0.6


LAWS = {"linear": [(0.0, 0.5), (0.04, 0.7), (1.0, 2.62)], "power": power_law}          # Eqs. 47 and 48


def mesh(h):
    centres = np.loadtxt(os.path.join(DATA, "liu2016_fibre_centres.csv"), delimiter=",", skiprows=3)
    return fibre_cell_mesh(0.30, "random", h=h, centres=centres)


def elastic(h):
    """``(E, nu)`` as the article gives them: stress over strain and lateral over axial strain in plane-strain tension."""
    m, phase = mesh(h)
    C = UnitCell(m, [MATRIX, FIBRE], phase).solve()
    S = np.linalg.inv(C[np.ix_([0, 1, 3], [0, 1, 3])])
    return 1 / S[0, 0], -S[1, 0] / S[0, 0]


def curve(h, law, case, strains=STRAINS):
    """Stress over strain: tension ``eps11`` with ``sigma22 = sigma12 = 0``, or shear ``gamma12`` with ``sigma11 = sigma22 = 0``."""
    m, phase = mesh(h)
    matrix = ViscoplasticMaterial(E=MATRIX.E, nu=MATRIX.nu, curve=LAWS[law])
    cell = ViscoplasticCell(m, [matrix, FIBRE], phase)
    cell.max_strain = 5.0             # local shear strains pass the default limit of 0.5; the article's solution is small-strain too
    i = 0 if case == "tension" else 3

    def load(t):
        return [t, np.nan, 0, np.nan, 0, 0] if i == 0 else [np.nan, np.nan, 0, t, 0, 0]
    return cell.run(strains, strain=load)[1][:, i]


def article():
    with open(os.path.join(DATA, "liu2016_dns_curves.csv")) as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))][1:]
    return {key: np.array([[float(r[2]), float(r[3])] for r in rows if (r[0], r[1]) == key]) for key in CASES}


def main(h=0.3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E, nu = elastic(h)
    print("elastic: E = %.1f MPa (article 156.4), nu = %.3f (article 0.39)" % (E, nu))
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        stress = dict(zip(CASES, pool.map(curve, [h] * 4, [c[0] for c in CASES], [c[1] for c in CASES])))
    ref = article()
    for key in CASES:
        if len(ref[key]):
            ratio = np.interp(ref[key][:, 0], STRAINS, stress[key]) / ref[key][:, 1]
            print("%-6s %-7s computed / article: %.3f to %.3f" % (key + (ratio.min(), ratio.max())))

    m, phase = mesh(h)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].tripcolor(m.nodes[:, 0], m.nodes[:, 1], m.elements[:, :3], facecolors=phase, cmap="Blues", vmin=-0.3, vmax=1.5)
    ax[0].set_aspect("equal")
    ax[0].axis("off")
    ax[0].set_title("60 fibres, %d elements" % len(phase))
    for a, law, title in ((ax[1], "linear", "Piecewise linear hardening"), (ax[2], "power", "Power-law hardening")):
        for case, colour in (("tension", "C3"), ("shear", "C0")):
            a.plot(np.r_[0, STRAINS], np.r_[0, stress[law, case]], color=colour, label=case)
            if len(ref[law, case]):
                a.plot(*ref[law, case].T, "o", mfc="none", color=colour, label=case + ", article")
        a.set(xlabel=r"strain $\varepsilon_{11}$ or $\gamma_{12}$", ylabel="stress (MPa)", title=title)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.splitext(os.path.abspath(__file__))[0] + ".png", dpi=130)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.3)
