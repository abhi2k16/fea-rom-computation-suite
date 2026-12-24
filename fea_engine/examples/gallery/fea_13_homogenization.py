# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_13_homogenization.py -- Example Gallery: ply stiffness from fibre and epoxy with a periodic unit cell.

Panel 1: hexagonal cell of a carbon/epoxy ply pulled across the fibres: stress in the pull direction.
Panel 2: transverse and shear stiffness against fibre fraction for both packings, with the simple bounds.
Panel 3: square array of holes against published values (Qin 2018, Table 1, boundary elements).
Printed: predicted against measured ply stiffness.  The constituents are nominal handbook values, not the fibres and epoxy of the
test plates.  About 10 seconds.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.homogenization import UnitCell, engineering_constants, fibre_cell_mesh, orthotropic_solid, voigt_reuss
from fea_engine.material import Material

HERE = os.path.dirname(os.path.abspath(__file__))


def carbon(E1):
    """Nominal standard-modulus carbon fibre (GPa) with the given E1, transversely isotropic, along z."""
    E2, G12, nu12, nu23 = 18.4, 16.6, 0.239, 0.311
    return orthotropic_solid(E1, E2, E2, G12, G12, E2 / (2 * (1 + nu23)), nu12, nu12, nu23)


#                        fibre fraction, fibre, matrix, measured E1, E2, G12, nu12
PLIES = {"HTS45/LY556": (0.59, carbon(229.0), Material(3.35, 0.35), (136.0, 7.7, 3.75, 0.28)),
         "AS4/3501-6": (0.60, carbon(225.0), Material(4.2, 0.35), (126.0, 11.0, 6.6, 0.28))}
HOLES = {0.1: 0.9770, 0.2: 0.9139, 0.3: 0.8244, 0.4: 0.7244, 0.5: 0.6168, 0.6: 0.5117, 0.7: 0.4069, 0.8: 0.3000}


def ply(f, fibre, matrix, packing="hexagonal"):
    mesh, phase = fibre_cell_mesh(f, packing)
    cell = UnitCell(mesh, [matrix, fibre], phase)
    return cell, engineering_constants(cell.solve())


def main():
    for name, (f, fibre, matrix, test) in PLIES.items():
        for packing in ("hexagonal", "square"):
            c = ply(f, fibre, matrix, packing)[1]
            print("%-12s %-10s " % (name, packing) + "  ".join("%s %.3g (measured %.3g, %+.0f%%)" % (k, c[k], t, 100 * (c[k] / t - 1))
                                                                for k, t in zip(("E1", "E2", "G12", "nu12"), test)))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    f, fibre, matrix, _ = PLIES["HTS45/LY556"]
    cell, _c = ply(f, fibre, matrix)
    r = cell.fields(stress=[1, 0, 0, 0, 0, 0])
    for i in range(2):                                                     # the cell and its neighbour
        im = ax[0].tripcolor(cell.nodes[:, 0] + i * cell.size[0], cell.nodes[:, 1], cell.elements[:, :3], facecolors=r["stress"][:, 0],
                             cmap="viridis")
    ax[0].set(aspect="equal", title="Pull across the fibres: local stress / applied stress", xlabel="x (fibre radii)")
    plt.colorbar(im, ax=ax[0], shrink=0.85)
    fr = np.linspace(0.1, 0.7, 7)
    for packing, ls in (("hexagonal", "-"), ("square", "--")):
        c = [ply(v, fibre, matrix, packing)[1] for v in fr]
        ax[1].plot(fr, [k["E2"] for k in c], ls, color="#2a788e", label="E2, %s" % packing)
        ax[1].plot(fr, [k["G12"] for k in c], ls, color="#d1495b", label="G12, %s" % packing)
    low = [engineering_constants(voigt_reuss([1 - v, v], [matrix, fibre])[1]) for v in fr]
    ax[1].plot(fr, [k["E2"] for k in low], ":", color="0.5", label="uniform-stress bounds")
    ax[1].plot(fr, [k["G12"] for k in low], ":", color="0.5")
    ax[1].plot([f, f], PLIES["HTS45/LY556"][3][1:3], "ko", label="measured, HTS45/LY556")
    ax[1].set(xlabel="fibre volume fraction", ylabel="stiffness (GPa)", title="Carbon/epoxy ply")
    ax[1].legend(fontsize=8.5)
    a = np.linspace(0.05, 0.85, 17)
    E = []
    for v in a:
        mesh, _ = fibre_cell_mesh(np.pi * v * v / 4, "square", h=0.08 / v, hole=True)
        E.append(1 / np.linalg.inv(UnitCell(mesh, Material(1.0, 0.3), kind="plane stress").solve())[0, 0])
    ax[2].plot(a, E, color="#2a788e", label="this package")
    ax[2].plot(list(HOLES), list(HOLES.values()), "o", mfc="none", color="#d1495b", label="published (boundary elements)")
    ax[2].set(xlabel="hole radius / half cell size", ylabel="effective E / E", title="Sheet with a square array of holes")
    ax[2].legend()
    fig.savefig(os.path.join(HERE, "fea_13_homogenization.png"), dpi=110)


if __name__ == "__main__":
    main()
